#!/usr/bin/env python3
import argparse
import csv
import json
import os

import numpy as np
import torch
import torch.nn as nn

from eval_task63_policy import evaluate_induced_seld_from_rollout_dir
from eval_task640 import (
    build_gaps,
    compare_refs,
    parse_float_sweep,
    pick_device,
    switch_cost_suffix,
)
from task63_policy import ensure_dir
from task640_model import (
    RolloutResult,
    Task640Model,
    action_meta_from_dataset,
    apply_absolute_action,
    export_rollouts,
    save_markdown_summary,
    summarize_rollouts,
)
from task642_pipeline import (
    Task642Gate,
    alignment_summary,
    audit_summary,
    base_feature_vector,
    default_paths,
    standardize,
    subset_lists,
    task642_step_records,
)


EPS = 1e-8


class WrappedCorrection(nn.Module):
    def __init__(self, model, mean, std):
        super().__init__()
        self.model = model
        self.register_buffer('mean', torch.from_numpy(np.asarray(mean, dtype=np.float32)))
        self.register_buffer('std', torch.from_numpy(np.asarray(std, dtype=np.float32)))

    def forward(self, x):
        x = (x - self.mean.unsqueeze(0)) / self.std.unsqueeze(0)
        return self.model(x)


def build_soft_labels(records):
    gains = np.asarray([float(row['delta_hold_gain']) for row in records], dtype=np.float32)
    pos = np.maximum(gains, 0.0)
    if pos.size == 0:
        return np.zeros((0,), dtype=np.float32), 0.0
    p90 = float(np.percentile(pos, 90))
    scale = max(p90, 1e-4)
    labels = np.clip(pos / scale, 0.0, 1.0).astype(np.float32)
    return labels, scale


def train_correction_model(
    train_records,
    val_records,
    device,
    hidden_dim=64,
    dropout=0.1,
    lr=1e-3,
    weight_decay=1e-4,
    batch_size=128,
    max_epochs=20,
):
    train_x = np.asarray([row['feature_vector'] for row in train_records], dtype=np.float32)
    val_x = np.asarray([row['feature_vector'] for row in val_records], dtype=np.float32)
    train_y, train_scale = build_soft_labels(train_records)
    val_y, _ = build_soft_labels(val_records)
    train_x_std, val_x_std, mean, std = standardize(train_x, val_x)

    train_ds = torch.utils.data.TensorDataset(
        torch.from_numpy(train_x_std),
        torch.from_numpy(train_y).unsqueeze(-1),
    )
    val_ds = torch.utils.data.TensorDataset(
        torch.from_numpy(val_x_std),
        torch.from_numpy(val_y).unsqueeze(-1),
    )
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=min(batch_size, len(train_ds)), shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=min(batch_size, len(val_ds)), shuffle=False)

    model = Task642Gate(input_dim=int(train_x.shape[1]), hidden_dim=hidden_dim, dropout=dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()

    best = None
    best_state = None
    for epoch in range(1, int(max_epochs) + 1):
        model.train()
        train_losses = []
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = loss_fn(logits, batch_y)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.item()))

        model.eval()
        val_losses = []
        all_probs = []
        all_targets = []
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)
                logits = model(batch_x)
                loss = loss_fn(logits, batch_y)
                val_losses.append(float(loss.item()))
                all_probs.append(torch.sigmoid(logits).cpu())
                all_targets.append(batch_y.cpu())
        probs = torch.cat(all_probs, dim=0).numpy().reshape(-1)
        targets = torch.cat(all_targets, dim=0).numpy().reshape(-1)
        summary = {
            'epoch': int(epoch),
            'train_loss': float(np.mean(train_losses)) if train_losses else 0.0,
            'val_loss': float(np.mean(val_losses)) if val_losses else 0.0,
            'pred_mean': float(np.mean(probs)) if probs.size else 0.0,
            'target_mean': float(np.mean(targets)) if targets.size else 0.0,
            'corrcoef': float(np.corrcoef(probs, targets)[0, 1]) if probs.size > 1 and float(np.std(probs)) > 0 and float(np.std(targets)) > 0 else 0.0,
        }
        if best is None or summary['val_loss'] < best['val_loss']:
            best = summary
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}

    model.load_state_dict(best_state)
    return model, mean, std, best, train_scale


def task643_step_records(
    model,
    correction_model,
    correction_prior,
    correction_scale,
    dataset_payload,
    file_ids,
    device,
    switch_cost=0.001,
):
    meta = dataset_payload['meta']
    action_meta = action_meta_from_dataset(meta)
    prev_meta = {'yaw_rad': np.asarray(meta['task640_prev_yaw_rad'], dtype=np.float32)}
    rollout_results = []
    audit_records = []
    correction_values = []
    correction_positive = []

    for file_id in file_ids:
        file_entry = dataset_payload['files'][file_id]
        prev_action_id = 0
        prev_yaw_rad = 0.0
        rows = []
        pred_action_ids = []
        target_action_ids = []
        pred_yaw_rad = []
        target_yaw_rad = []
        pred_yaw_bins = []
        target_yaw_bins = []
        pred_entropy = []
        pred_scores = []
        teacher_utility_raw = []
        teacher_margin = []
        teacher_hold_margin = []
        teacher_hold_near_best = []
        teacher_hold_activation = []
        teacher_top2_action_ids = []
        teacher_best_gain = []
        teacher_ambiguity = []
        teacher_prev_yaw_distance_bins = []

        for seg_idx in range(int(file_entry['task640_patch'].shape[0])):
            prev_idx = int(np.argmin(np.abs(prev_meta['yaw_rad'] - prev_yaw_rad)))
            patch = torch.from_numpy(np.asarray(file_entry['task640_patch'][seg_idx], dtype=np.float32)).unsqueeze(0).to(device)
            from task640_model import build_context_vector, previous_yaw_index, angle_from_sincos_pair, weighted_hist_support, yaw_bin_center_rad, wrap_angle_rad
            prev_idx = previous_yaw_index(prev_yaw_rad, prev_meta['yaw_rad'])
            context_np = build_context_vector(file_entry, seg_idx, prev_idx, meta, state_variant='task640_base', state_config=None)
            context = torch.from_numpy(context_np).unsqueeze(0).to(device)
            with torch.no_grad():
                score = model(patch, context)[0].detach().cpu().numpy().astype(np.float32)
            base_penalized = np.array(score, copy=True)
            for action_id in range(len(action_meta['names'])):
                if action_id != prev_action_id:
                    base_penalized[action_id] -= float(switch_cost)
            base_action = int(np.argmax(base_penalized))

            feature_vec = base_feature_vector(context_np, score, base_action)
            with torch.no_grad():
                x = torch.from_numpy(feature_vec).unsqueeze(0).to(device)
                prob = float(torch.sigmoid(correction_model(x)[0, 0]).item())
            correction = float(correction_scale) * (prob - float(correction_prior))
            corrected_score = np.array(score, copy=True)
            corrected_score[0] += correction
            penalized = np.array(corrected_score, copy=True)
            for action_id in range(len(action_meta['names'])):
                if action_id != prev_action_id:
                    penalized[action_id] -= float(switch_cost)
            final_action = int(np.argmax(penalized))
            yaw_rad, yaw_deg, yaw_bin = apply_absolute_action(final_action, prev_yaw_rad, action_meta, meta['bin_step_deg'], meta['nb_bins'])

            utility_raw = np.asarray(file_entry['task640_action_utilities_raw'][seg_idx, prev_idx], dtype=np.float32)
            delta_hold_gain = float(utility_raw[0] - utility_raw[base_action])
            hold_benefit_flag = int(delta_hold_gain > 0.0)
            target_action = int(file_entry['task640_teacher_top1_action'][seg_idx, prev_idx])
            top1_margin = float(file_entry['task640_teacher_top1_margin'][seg_idx, prev_idx])
            top1_hold_margin = float(file_entry['task640_teacher_top1_hold_margin'][seg_idx, prev_idx])
            hold_near_best = int(file_entry['task640_hold_near_best'][seg_idx, prev_idx])
            teacher_top2 = int(file_entry['task640_teacher_top2_action'][seg_idx, prev_idx])
            best_gain = float(file_entry['task640_best_gain'][seg_idx, prev_idx])
            ambiguity = float(file_entry['ambiguity'][seg_idx])
            prev_yaw_distance_bins = float(np.minimum(
                abs(int(file_entry['task640_prev_yaw_bin'][prev_idx]) - int(file_entry['teacher_yaw_bin'][seg_idx])),
                int(meta['nb_bins']) - abs(int(file_entry['task640_prev_yaw_bin'][prev_idx]) - int(file_entry['teacher_yaw_bin'][seg_idx])),
            ))
            align = alignment_summary(file_entry, seg_idx, prev_idx, meta)
            entropy = float(-(np.exp(corrected_score - np.max(corrected_score)) / max(float(np.sum(np.exp(corrected_score - np.max(corrected_score)))), EPS) * np.log2(np.exp(corrected_score - np.max(corrected_score)) / max(float(np.sum(np.exp(corrected_score - np.max(corrected_score)))), EPS) + EPS)).sum())
            correction_values.append(correction)
            correction_positive.append(int(correction > 0.0))

            record = {
                'file_id': file_id,
                'split': file_entry['split'],
                'segment_idx': int(file_entry['segment_idx'][seg_idx]),
                'local_seg_idx': int(seg_idx),
                'prev_idx': int(prev_idx),
                'prev_yaw_deg': float(np.rad2deg(prev_yaw_rad)),
                'prev_yaw_bin': int(file_entry['task640_prev_yaw_bin'][prev_idx]),
                'base_action_id': int(base_action),
                'base_action': action_meta['names'][base_action],
                'final_action_id': int(final_action),
                'final_action': action_meta['names'][final_action],
                'hold_benefit_prob': float(prob),
                'hold_score_correction': float(correction),
                'base_hold_score': float(score[0]),
                'corrected_hold_score': float(corrected_score[0]),
                'hold_score_delta': float(corrected_score[0] - score[0]),
                'teacher_top1_action_id': int(target_action),
                'teacher_top2_action_id': int(teacher_top2),
                'top1_top2_margin': top1_margin,
                'top1_hold_margin': top1_hold_margin,
                'hold_near_best': hold_near_best,
                'ambiguity': ambiguity,
                'best_gain': best_gain,
                'previous_yaw_teacher_distance_bins': prev_yaw_distance_bins,
                'dominant_prev_yaw_abs': align['dominant_prev_yaw_abs'],
                'hist_peak_prev_yaw_abs': align['hist_peak_prev_yaw_abs'],
                'prev_yaw_support': align['prev_yaw_support'],
                'delta_hold_gain': delta_hold_gain,
                'hold_benefit_flag': hold_benefit_flag,
                'feature_vector': feature_vec.tolist(),
                'score_vector': corrected_score.tolist(),
            }
            audit_records.append(record)

            row = {
                'file_id': file_id,
                'segment_idx': int(file_entry['segment_idx'][seg_idx]),
                'start_label_frame': int(file_entry['start_label_frame'][seg_idx]),
                'start_time_s': float(file_entry['start_time_s'][seg_idx]),
                'duration_frames': int(file_entry['duration_frames'][seg_idx]),
                'prev_yaw_deg': float(np.rad2deg(prev_yaw_rad)),
                'prev_yaw_bin': int(file_entry['task640_prev_yaw_bin'][prev_idx]),
                'chosen_action_id': int(final_action),
                'chosen_action': action_meta['names'][final_action],
                'base_action_id': int(base_action),
                'base_action': action_meta['names'][base_action],
                'target_action_id': int(target_action),
                'target_action': action_meta['names'][target_action],
                'hold_benefit_prob': float(prob),
                'hold_score_correction': float(correction),
                'yaw_rad': float(yaw_rad),
                'yaw_deg': float(yaw_deg),
                'yaw_bin': int(yaw_bin),
                'target_yaw_rad': float(file_entry['teacher_yaw_rad'][seg_idx]),
                'target_yaw_deg': float(np.rad2deg(float(file_entry['teacher_yaw_rad'][seg_idx]))),
                'target_yaw_bin': int(file_entry['teacher_yaw_bin'][seg_idx]),
                'top1_top2_margin': top1_margin,
                'top1_hold_margin': top1_hold_margin,
                'hold_near_best': hold_near_best,
                'delta_hold_gain': delta_hold_gain,
                'hold_benefit_flag': hold_benefit_flag,
                'pred_entropy': entropy,
            }
            for action_name, action_score in zip(action_meta['names'], corrected_score.tolist()):
                row[f'score_{action_name}'] = float(action_score)
            rows.append(row)

            pred_action_ids.append(final_action)
            target_action_ids.append(target_action)
            pred_yaw_rad.append(float(yaw_rad))
            target_yaw_rad.append(float(file_entry['teacher_yaw_rad'][seg_idx]))
            pred_yaw_bins.append(int(yaw_bin))
            target_yaw_bins.append(int(file_entry['teacher_yaw_bin'][seg_idx]))
            pred_entropy.append(entropy)
            pred_scores.append(np.asarray(corrected_score, dtype=np.float32))
            teacher_utility_raw.append(utility_raw.astype(np.float32))
            teacher_margin.append(top1_margin)
            teacher_hold_margin.append(top1_hold_margin)
            teacher_hold_near_best.append(hold_near_best)
            teacher_hold_activation.append(hold_benefit_flag)
            teacher_top2_action_ids.append(teacher_top2)
            teacher_best_gain.append(best_gain)
            teacher_ambiguity.append(ambiguity)
            teacher_prev_yaw_distance_bins.append(prev_yaw_distance_bins)

            prev_action_id = int(final_action)
            prev_yaw_rad = float(yaw_rad)

        rollout_results.append(RolloutResult(
            file_id=file_id,
            rows=rows,
            pred_action_ids=pred_action_ids,
            target_action_ids=target_action_ids,
            pred_yaw_rad=pred_yaw_rad,
            target_yaw_rad=target_yaw_rad,
            pred_yaw_bins=pred_yaw_bins,
            target_yaw_bins=target_yaw_bins,
            pred_score_entropy=pred_entropy,
            pred_scores=pred_scores,
            teacher_utility_raw=teacher_utility_raw,
            teacher_top1_margin=teacher_margin,
            teacher_top1_hold_margin=teacher_hold_margin,
            teacher_hold_near_best=teacher_hold_near_best,
            teacher_hold_activation=teacher_hold_activation,
            teacher_top2_action_ids=teacher_top2_action_ids,
            teacher_best_gain=teacher_best_gain,
            teacher_ambiguity=teacher_ambiguity,
            teacher_prev_yaw_distance_bins=teacher_prev_yaw_distance_bins,
        ))

    correction_stats = {
        'correction_positive_rate': float(np.mean(correction_positive)) if correction_positive else 0.0,
        'correction_mean': float(np.mean(correction_values)) if correction_values else 0.0,
        'correction_abs_mean': float(np.mean(np.abs(correction_values))) if correction_values else 0.0,
        'num_steps': int(len(correction_values)),
    }
    return rollout_results, audit_records, correction_stats


def run_eval(
    base_checkpoint_path,
    correction_checkpoint_path,
    dataset_path,
    subset_manifest_path,
    eval_dir,
    rollout_root,
    induced_output_dir,
    teacher_task_id='612',
    evaluator_task_id='612',
    evaluator_job_id='',
    device_arg='auto',
    switch_cost_sweep='0.0,0.001,0.005',
    correction_scale_sweep='0.02,0.05,0.1,0.2',
    force_rebuild=False,
    task634_ref_summary='',
    task635_ref_summary='',
    task636_ref_summary='',
    task639v3_ref_summary='',
    task640v3_ref_summary='',
    task640v2_ref_summary='',
):
    device = pick_device(device_arg)
    dataset_payload = torch.load(dataset_path, map_location='cpu', weights_only=False)
    checkpoint = torch.load(base_checkpoint_path, map_location='cpu')
    corr_payload = torch.load(correction_checkpoint_path, map_location='cpu')
    subset_info = subset_lists(dataset_payload, subset_manifest_path)
    subset_file_ids = list(subset_info['val_file_ids'] or subset_info['all_file_ids'])
    subset_tag = 'smallval8' if 'smallval' in subset_info['tag'] or 'smallval' in os.path.basename(str(subset_manifest_path)) else 'smoke'

    base_model = Task640Model(
        context_dim=int(checkpoint['context_dim']),
        nb_actions=int(checkpoint['nb_actions']),
        hidden_dim=int(checkpoint['hidden_dim']),
        dropout=float(checkpoint['dropout']),
    ).to(device)
    base_model.load_state_dict(checkpoint['model_state'])
    base_model.eval()

    corr_core = Task642Gate(
        input_dim=int(corr_payload['input_dim']),
        hidden_dim=int(corr_payload['hidden_dim']),
        dropout=float(corr_payload['dropout']),
    ).to(device)
    corr_core.load_state_dict(corr_payload['model_state'])
    correction_model = WrappedCorrection(corr_core, corr_payload['feature_mean'], corr_payload['feature_std']).to(device)
    correction_model.eval()

    refs = compare_refs(
        subset_tag,
        task634_ref_summary,
        task635_ref_summary,
        task636_ref_summary,
        task639v3_ref_summary,
        task640v3_ref_summary,
        task640v2_ref_summary,
    )

    switch_values = parse_float_sweep(0.001, switch_cost_sweep)
    correction_values = parse_float_sweep(0.05, correction_scale_sweep)
    results = {}
    best_item = None
    best_key = None
    best_seld = None

    for sc in switch_values:
        for corr_scale in correction_values:
            key = f"{switch_cost_suffix(sc)}_corr{str(corr_scale).replace('.', 'p')}"
            rollout_dir = os.path.join(rollout_root, key)
            ensure_dir(rollout_dir)
            rollout_results, audit_records, correction_stats = task643_step_records(
                base_model,
                correction_model=correction_model,
                correction_prior=float(corr_payload['train_positive_ratio']),
                correction_scale=float(corr_scale),
                dataset_payload=dataset_payload,
                file_ids=subset_file_ids,
                device=device,
                switch_cost=sc,
            )
            export_rollouts(rollout_dir, rollout_results)
            imitation_metrics = summarize_rollouts(
                rollout_results,
                dataset_payload['meta'],
                objective_name='task643',
                objective_config={'correction_scale': float(corr_scale)},
                utility_temperature=float(checkpoint.get('utility_temperature', 0.25)),
            )
            imitation_metrics['hold_score_correction_positive_rate'] = correction_stats['correction_positive_rate']
            imitation_metrics['hold_score_correction_mean'] = correction_stats['correction_mean']
            imitation_metrics['hold_score_correction_abs_mean'] = correction_stats['correction_abs_mean']
            induced = evaluate_induced_seld_from_rollout_dir(
                rollout_dir=rollout_dir,
                evaluator_task_id=evaluator_task_id,
                evaluator_job_id=evaluator_job_id,
                device=device,
                subset_file_ids=subset_file_ids,
                subset_tag=subset_tag,
                oracle_suffix_tag=f'task643_{os.path.basename(eval_dir)}_{key}',
                force_rebuild=force_rebuild,
                induced_output_dir=os.path.join(induced_output_dir, key) if induced_output_dir else '',
            )
            gaps = build_gaps(induced, refs)
            item = {
                'switch_cost': float(sc),
                'correction_scale': float(corr_scale),
                'rollout_dir': rollout_dir,
                'imitation_metrics': imitation_metrics,
                'induced_seld': induced,
                'comparison_gaps': gaps,
            }
            results[key] = item
            if best_seld is None or float(induced['SELD']) < best_seld:
                best_seld = float(induced['SELD'])
                best_key = key
                best_item = item

    summary = {
        'variant': 'task643',
        'experiment_purpose': 'Empirical hold-benefit audit with softer integration: keep task640v2_both as the base policy and add only a small learned correction to the hold score.',
        'current_hypothesis': 'Binary local hold override is too coarse, but a small hold score correction conditioned on empirical hold-benefit probability may relieve under-hold without destabilizing the base action policy.',
        'checkpoint': correction_checkpoint_path,
        'base_checkpoint': base_checkpoint_path,
        'correction_checkpoint': correction_checkpoint_path,
        'dataset_path': dataset_path,
        'subset_manifest': subset_manifest_path,
        'subset_tag': subset_tag,
        'action_set': list(dataset_payload['meta']['task640_action_names']),
        'teacher_task_id': str(teacher_task_id),
        'state_description': checkpoint.get('state_description', 'task640 base state reused'),
        'loss_description': 'task640v2_both base scorer + auxiliary empirical hold-benefit correction head added only to hold score',
        'correction_model_description': corr_payload.get('model_description', 'MLP on task640 base context + base score features'),
        'correction_input_description': corr_payload.get('input_description', []),
        'switch_cost_results': results,
        'best_setting_by_induced_seld': best_key,
        'best_switch_cost': best_item['switch_cost'],
        'best_correction_scale': best_item['correction_scale'],
        'switch_cost': best_item['switch_cost'],
        'imitation_metrics': best_item['imitation_metrics'],
        'hold_near_best_subset': {
            'hold_chosen_ratio': best_item['imitation_metrics'].get('hold_near_best_hold_chosen_ratio'),
            'hold_would_win_without_switch_cost_ratio': best_item['imitation_metrics'].get('hold_would_win_without_switch_cost_ratio'),
            'pred_hold_score_mean': best_item['imitation_metrics'].get('hold_near_best_pred_hold_score_mean'),
            'pred_best_score_mean': best_item['imitation_metrics'].get('hold_near_best_pred_best_score_mean'),
            'ordering_success_mean': best_item['imitation_metrics'].get('hold_near_best_ordering_success_mean'),
        },
        'induced_seld': best_item['induced_seld'],
        'comparison_refs': refs,
        'comparison_gaps': best_item['comparison_gaps'],
        'hold_selection_diagnosis': (
            'soft hold score correction raises hold locally without hard override'
            if float(best_item['imitation_metrics'].get('hold_ratio', 0.0) or 0.0) > 0.0
            else 'correction head never changes the winning action enough, so under-hold remains'
        ),
        'recommended_for_task64': False,
        'candidate_for_task64': False,
        'deprecated': False,
        'interpretation': (
            'task643 keeps task640v2_both as the main scorer and only adds a small learned correction to the hold logit. '
            'This is a softer alternative to task642 binary override.'
        ),
    }
    ensure_dir(eval_dir)
    with open(os.path.join(eval_dir, 'summary.json'), 'w', encoding='utf-8') as fid:
        json.dump(summary, fid, indent=2)
    save_markdown_summary(os.path.join(eval_dir, 'summary.md'), summary)
    with open(os.path.join(eval_dir, 'summary.csv'), 'w', encoding='utf-8', newline='') as fid:
        writer = csv.DictWriter(fid, fieldnames=[
            'variant', 'subset_tag', 'best_switch_cost', 'best_correction_scale',
            'induced_seld', 'hold_ratio', 'switch_rate', 'final_abs_yaw_mae',
            'hold_score_correction_positive_rate', 'hold_score_correction_abs_mean',
            'gap_to_task640v2', 'gap_to_task640v3', 'gap_to_task636', 'gap_to_lag_prev_teacher'
        ])
        writer.writeheader()
        writer.writerow({
            'variant': 'task643',
            'subset_tag': subset_tag,
            'best_switch_cost': best_item['switch_cost'],
            'best_correction_scale': best_item['correction_scale'],
            'induced_seld': best_item['induced_seld']['SELD'],
            'hold_ratio': best_item['imitation_metrics']['hold_ratio'],
            'switch_rate': best_item['imitation_metrics']['switch_rate'],
            'final_abs_yaw_mae': best_item['imitation_metrics']['final_absolute_yaw_sequence_mae'],
            'hold_score_correction_positive_rate': best_item['imitation_metrics']['hold_score_correction_positive_rate'],
            'hold_score_correction_abs_mean': best_item['imitation_metrics']['hold_score_correction_abs_mean'],
            'gap_to_task640v2': best_item['comparison_gaps'].get('gap_to_task640v2_SELD'),
            'gap_to_task640v3': best_item['comparison_gaps'].get('gap_to_task640v3_SELD'),
            'gap_to_task636': best_item['comparison_gaps'].get('gap_to_task636_SELD'),
            'gap_to_lag_prev_teacher': best_item['comparison_gaps'].get('gap_to_lag_prev_teacher_SELD'),
        })
    return summary


def cmd_train(args):
    device = pick_device(args.device)
    dataset_payload = torch.load(args.dataset_path, map_location='cpu', weights_only=False)
    checkpoint = torch.load(args.base_checkpoint, map_location='cpu')
    subset_info = subset_lists(dataset_payload, args.subset_manifest)

    base_model = Task640Model(
        context_dim=int(checkpoint['context_dim']),
        nb_actions=int(checkpoint['nb_actions']),
        hidden_dim=int(checkpoint['hidden_dim']),
        dropout=float(checkpoint['dropout']),
    ).to(device)
    base_model.load_state_dict(checkpoint['model_state'])
    base_model.eval()

    audit_root = args.audit_output_dir or os.path.join(os.getcwd(), 'results_l2', 'task643_hold_audit', args.job_id)
    ensure_dir(audit_root)
    _, train_records, _ = task642_step_records(
        base_model,
        dataset_payload,
        subset_info['train_file_ids'],
        device=device,
        switch_cost=args.switch_cost,
        override_model=None,
    )
    _, val_records, _ = task642_step_records(
        base_model,
        dataset_payload,
        subset_info['val_file_ids'],
        device=device,
        switch_cost=args.switch_cost,
        override_model=None,
    )
    train_audit = audit_summary(train_records, f"{subset_info['tag']}_train")
    val_audit = audit_summary(val_records, f"{subset_info['tag']}_val")
    ensure_dir(os.path.join(audit_root, 'train'))
    ensure_dir(os.path.join(audit_root, 'val'))
    with open(os.path.join(audit_root, 'train', 'summary.json'), 'w', encoding='utf-8') as fid:
        json.dump(train_audit, fid, indent=2)
    with open(os.path.join(audit_root, 'val', 'summary.json'), 'w', encoding='utf-8') as fid:
        json.dump(val_audit, fid, indent=2)

    corr_model, mean, std, train_summary, train_scale = train_correction_model(
        train_records,
        val_records,
        device=device,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        lr=args.lr,
        weight_decay=args.weight_decay,
        batch_size=args.batch_size,
        max_epochs=args.max_epochs,
    )
    out_dir = os.path.join(args.output_dir, f'task643_{args.job_id}')
    ensure_dir(out_dir)
    checkpoint_path = os.path.join(out_dir, 'best.pt')
    payload = {
        'variant': 'task643',
        'job_id': args.job_id,
        'teacher_task_id': str(args.teacher_task_id),
        'base_checkpoint': args.base_checkpoint,
        'dataset_path': args.dataset_path,
        'input_dim': int(len(train_records[0]['feature_vector'])),
        'hidden_dim': int(args.hidden_dim),
        'dropout': float(args.dropout),
        'lr': float(args.lr),
        'weight_decay': float(args.weight_decay),
        'switch_cost': float(args.switch_cost),
        'feature_mean': np.asarray(mean, dtype=np.float32),
        'feature_std': np.asarray(std, dtype=np.float32),
        'train_positive_ratio': float(np.mean([row['hold_benefit_flag'] for row in train_records])) if train_records else 0.0,
        'train_soft_scale': float(train_scale),
        'model_state': {k: v.detach().cpu() for k, v in corr_model.state_dict().items()},
        'train_summary': train_summary,
        'audit_summary': {'train': train_audit, 'val': val_audit},
        'model_description': 'Task643 correction head predicts empirical hold-benefit confidence; inference adds a small centered correction only to the hold score.',
        'input_description': [
            'task640 base context vector',
            'raw base policy score vector',
            'base action one-hot',
            'derived margins: hold-vs-base, hold-vs-best-nonhold, best-vs-second, entropy',
        ],
    }
    torch.save(payload, checkpoint_path)
    with open(os.path.join(out_dir, 'train_summary.json'), 'w', encoding='utf-8') as fid:
        json.dump(payload['train_summary'], fid, indent=2)
    print(json.dumps({
        'checkpoint': checkpoint_path,
        'train_summary': train_summary,
        'audit_root': audit_root,
    }, indent=2))


def cmd_eval(args):
    summary = run_eval(
        base_checkpoint_path=args.base_checkpoint,
        correction_checkpoint_path=args.correction_checkpoint,
        dataset_path=args.dataset_path,
        subset_manifest_path=args.subset_manifest,
        eval_dir=args.eval_dir,
        rollout_root=args.rollout_dir,
        induced_output_dir=args.induced_output_dir,
        teacher_task_id=args.teacher_task_id,
        evaluator_task_id=args.evaluator_task_id,
        evaluator_job_id=args.evaluator_job_id,
        device_arg=args.device,
        switch_cost_sweep=args.switch_cost_sweep,
        correction_scale_sweep=args.correction_scale_sweep,
        force_rebuild=args.force_rebuild,
        task634_ref_summary=args.task634_ref_summary,
        task635_ref_summary=args.task635_ref_summary,
        task636_ref_summary=args.task636_ref_summary,
        task639v3_ref_summary=args.task639v3_ref_summary,
        task640v3_ref_summary=args.task640v3_ref_summary,
        task640v2_ref_summary=args.task640v2_ref_summary,
    )
    print(json.dumps({
        'best_switch_cost': summary['best_switch_cost'],
        'best_correction_scale': summary['best_correction_scale'],
        'induced_seld': summary['induced_seld']['SELD'],
        'hold_ratio': summary['imitation_metrics']['hold_ratio'],
        'hold_score_correction_positive_rate': summary['imitation_metrics']['hold_score_correction_positive_rate'],
        'gap_to_lag_prev_teacher': summary['comparison_gaps'].get('gap_to_lag_prev_teacher_SELD'),
    }, indent=2))


def main():
    parser = argparse.ArgumentParser(description='Task643 empirical hold-benefit audit + soft hold score correction')
    sub = parser.add_subparsers(dest='cmd', required=True)

    train = sub.add_parser('train')
    train.add_argument('--base-checkpoint', required=True)
    train.add_argument('--dataset-path', required=True)
    train.add_argument('--subset-manifest', required=True)
    train.add_argument('--job-id', required=True)
    train.add_argument('--teacher-task-id', default='612')
    train.add_argument('--output-dir', default='policy_models')
    train.add_argument('--audit-output-dir', default='')
    train.add_argument('--device', default='auto')
    train.add_argument('--hidden-dim', type=int, default=64)
    train.add_argument('--dropout', type=float, default=0.1)
    train.add_argument('--lr', type=float, default=1e-3)
    train.add_argument('--weight-decay', type=float, default=1e-4)
    train.add_argument('--batch-size', type=int, default=128)
    train.add_argument('--max-epochs', type=int, default=20)
    train.add_argument('--switch-cost', type=float, default=0.001)
    train.set_defaults(func=cmd_train)

    ev = sub.add_parser('eval')
    ev.add_argument('--base-checkpoint', required=True)
    ev.add_argument('--correction-checkpoint', required=True)
    ev.add_argument('--dataset-path', required=True)
    ev.add_argument('--subset-manifest', required=True)
    ev.add_argument('--eval-dir', required=True)
    ev.add_argument('--rollout-dir', required=True)
    ev.add_argument('--induced-output-dir', default='')
    ev.add_argument('--teacher-task-id', default='612')
    ev.add_argument('--evaluator-task-id', default='612')
    ev.add_argument('--evaluator-job-id', default='')
    ev.add_argument('--device', default='auto')
    ev.add_argument('--switch-cost-sweep', default='0.0,0.001,0.005')
    ev.add_argument('--correction-scale-sweep', default='0.02,0.05,0.1,0.2')
    ev.add_argument('--force-rebuild', action='store_true')
    ev.add_argument('--task634-ref-summary', default='')
    ev.add_argument('--task635-ref-summary', default='')
    ev.add_argument('--task636-ref-summary', default='')
    ev.add_argument('--task639v3-ref-summary', default='')
    ev.add_argument('--task640v3-ref-summary', default='')
    ev.add_argument('--task640v2-ref-summary', default='')
    ev.set_defaults(func=cmd_eval)

    args = parser.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
