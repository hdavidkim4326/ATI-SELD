#!/usr/bin/env python3
import argparse
import csv
import json
import os

import numpy as np
import torch

from eval_task640 import build_gaps, pick_device
from task63_policy import ensure_dir
from task640_model import RolloutResult, action_meta_from_dataset, apply_absolute_action, summarize_rollouts
from task700_pipeline import softmax_np
from task703_pipeline import (
    ACTION_COUNT,
    EPS,
    GATE_KEEP,
    GATE_OVERRIDE,
    FAMILY_LEFT,
    FAMILY_CENTER,
    FAMILY_RIGHT,
    FAMILY_NAMES,
    INFERENCE_FAMILY_ACTIONS,
    SmallMLP,
    evaluate_rollout_bundle_local,
    load_refs,
    make_state_features,
    to_jsonable,
)

SOURCE_VARIANT = 'task703B_h1_h128_gm0p03_cm0p02'
SOURCE_CHECKPOINT = os.path.join('results_l2', 'task703_models', SOURCE_VARIANT, 'best.pt')
SMOKE_TARGET = os.path.join('results_l2', 'task703_targets', 'task703_smoke_strict_t612', 'target_payload.pt')
SMALLVAL_TARGET = os.path.join('results_l2', 'task703_targets', 'task703_smallval_strict_t612', 'target_payload.pt')
SMOKE_PLANNER = os.path.join('results_l2', 'task700_planner', 'task700_smoke_t612', 'summary.json')
SMALLVAL_PLANNER = os.path.join('results_l2', 'task700_planner', 'task700_smallval_t612', 'summary.json')
TASK702_SMALLVAL = os.path.join('policy_eval', 'task702_cls_h1_h256_selectorA', 'smallval', 'summary.json')
TASK702_SMOKE = os.path.join('policy_eval', 'task702_cls_h1_h256_selectorA', 'smoke', 'summary.json')
TASK703C_SMALLVAL = {
    'task703C_original_ref': os.path.join('policy_eval', 'task703c_variants', 'task703C_original', 'smallval', 'summary.json'),
    'task703C_rightgate_ref': os.path.join('policy_eval', 'task703c_variants', 'task703C_rightgate', 'smallval', 'summary.json'),
}
TASK703C_SMOKE = {
    'task703C_original_ref': os.path.join('policy_eval', 'task703c_variants', 'task703C_original', 'smoke', 'summary.json'),
    'task703C_rightgate_ref': os.path.join('policy_eval', 'task703c_variants', 'task703C_rightgate', 'smoke', 'summary.json'),
}

ACTION_TO_FAMILY = {
    0: FAMILY_CENTER,
    1: FAMILY_LEFT,
    2: FAMILY_LEFT,
    3: FAMILY_LEFT,
    4: FAMILY_CENTER,
    5: FAMILY_RIGHT,
    6: FAMILY_RIGHT,
    7: FAMILY_RIGHT,
}

VARIANT_CONFIGS = {
    'task703D_basecond': {
        'mode': 'rightbasecond',
        'description': 'base-conditioned right-family threshold only',
        'right_default_threshold': 0.60,
        'right_base_thresholds': {
            0: 0.97,  # hold -> right is the noisiest
            4: 0.90,  # yaw_0 -> right needs some extra evidence
            7: 0.95,  # yaw_p90 -> right is large-volume and noisy
        },
    },
    'task703D_basecond_conf': {
        'mode': 'rightbasecond_conf',
        'description': 'base-conditioned right threshold plus chooser confidence check',
        'right_default_threshold': 0.60,
        'right_base_thresholds': {
            0: 0.97,
            4: 0.90,
            7: 0.95,
        },
        'right_default_conf_threshold': 0.0,
        'right_base_conf_thresholds': {
            0: 0.95,
            4: 0.80,
            7: 0.92,
        },
    },
}


def family_name_from_action(action_id):
    return FAMILY_NAMES[ACTION_TO_FAMILY[int(action_id)]]


def choose_base_prior_in_family(base_action, base_prob, family_id):
    candidates = list(INFERENCE_FAMILY_ACTIONS[int(family_id)])
    cand_scores = np.asarray(base_prob[candidates], dtype=np.float32)
    if int(base_action) in candidates:
        cand_scores[candidates.index(int(base_action))] += 1e-4
    chosen = int(candidates[int(np.argmax(cand_scores))])
    if chosen == int(base_action):
        return chosen, 'gate_on_base_in_family'
    return chosen, 'override_family'


def select_action(base_action, base_prob, gate_prob, chooser_prob, variant_cfg):
    base_action = int(base_action)
    gate_override_prob = float(gate_prob[GATE_OVERRIDE])
    chooser_pred = int(np.argmax(chooser_prob))
    chooser_conf = float(np.max(chooser_prob))
    raw_gate_pred = int(np.argmax(gate_prob))
    effective_override = bool(raw_gate_pred == GATE_OVERRIDE)
    threshold_used = 0.5
    reason = 'gate_keep'

    mode = variant_cfg['mode']
    conf_threshold_used = 0.0
    if effective_override and chooser_pred == FAMILY_RIGHT:
        threshold_used = float(variant_cfg.get('right_base_thresholds', {}).get(base_action, variant_cfg['right_default_threshold']))
        effective_override = gate_override_prob >= threshold_used
        if not effective_override:
            reason = 'rightbasecond_suppressed'
        elif mode == 'rightbasecond_conf':
            conf_threshold_used = float(
                variant_cfg.get('right_base_conf_thresholds', {}).get(base_action, variant_cfg.get('right_default_conf_threshold', 0.0))
            )
            effective_override = chooser_conf >= conf_threshold_used
            if not effective_override:
                reason = 'rightconf_suppressed'

    if not effective_override:
        return {
            'chosen_action': base_action,
            'reason': reason,
            'raw_gate_pred': raw_gate_pred,
            'effective_override': 0,
            'gate_override_prob': gate_override_prob,
            'chooser_pred': chooser_pred,
            'chooser_confidence': chooser_conf,
            'threshold_used': threshold_used,
            'conf_threshold_used': conf_threshold_used,
        }

    if mode == 'reprweak':
        if chooser_pred == FAMILY_LEFT:
            chosen_action = int(variant_cfg['left_repr_action'])
            reason = 'override_reprweak_left'
        elif chooser_pred == FAMILY_RIGHT:
            chosen_action = int(variant_cfg['right_repr_action'])
            reason = 'override_reprweak_right'
        else:
            chosen_action, reason = choose_base_prior_in_family(base_action, base_prob, chooser_pred)
    else:
        chosen_action, reason = choose_base_prior_in_family(base_action, base_prob, chooser_pred)

    return {
        'chosen_action': int(chosen_action),
        'reason': reason,
        'raw_gate_pred': raw_gate_pred,
        'effective_override': 1,
        'gate_override_prob': gate_override_prob,
        'chooser_pred': chooser_pred,
        'chooser_confidence': chooser_conf,
        'threshold_used': threshold_used,
        'conf_threshold_used': conf_threshold_used,
    }


def load_models(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    hidden_dim = int(ckpt['variant_cfg']['hidden_dim'])
    input_dim = int(ckpt['input_dim'])
    gate_model = SmallMLP(input_dim, hidden_dim, 2)
    chooser_model = SmallMLP(input_dim, hidden_dim, 3)
    gate_model.load_state_dict(ckpt['gate_model_state'])
    chooser_model.load_state_dict(ckpt['chooser_model_state'])
    gate_model.to(device).eval()
    chooser_model.to(device).eval()
    return {
        'gate_model': gate_model,
        'chooser_model': chooser_model,
        'feature_mean': np.asarray(ckpt['feature_mean'], dtype=np.float32).reshape(-1),
        'feature_std': np.asarray(ckpt['feature_std'], dtype=np.float32).reshape(-1),
        'source_checkpoint': checkpoint_path,
        'source_variant': ckpt['variant'],
        'source_variant_cfg': ckpt['variant_cfg'],
        'source_gate_train_eval': ckpt.get('gate_train_summary', {}),
        'source_gate_val_eval': ckpt.get('gate_val_summary', {}),
        'source_chooser_train_eval': ckpt.get('chooser_train_summary', {}),
        'source_chooser_val_eval': ckpt.get('chooser_val_summary', {}),
    }


def save_split_summary(eval_root, summary):
    ensure_dir(eval_root)
    with open(os.path.join(eval_root, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(to_jsonable(summary), f, indent=2)
    with open(os.path.join(eval_root, 'summary.md'), 'w', encoding='utf-8') as f:
        f.write(f'# {summary["variant"]} {summary["split"]}\n\n')
        f.write(f'- induced_seld: `{summary["induced_seld"]["SELD"]:.6f}`\n')
        f.write(f'- gap_to_task640v2: `{summary["comparison_gaps"].get("gap_to_task640v2_SELD")}`\n')
        f.write(f'- gap_to_task702_best: `{summary.get("gap_to_task702_best")}`\n')
        f.write(f'- override_rate: `{summary["override_rate"]:.6f}`\n')
        f.write(f'- gate_precision: `{summary["gate_precision"]:.6f}`\n')
        f.write(f'- selector_false_override_rate: `{summary["selector_false_override_rate"]:.6f}`\n')


def evaluate_variant(target_payload, models, variant_name, variant_cfg, split_name, teacher_task_id, evaluator_job_id, planner_best_seld, eval_root):
    gate_model = models['gate_model']
    chooser_model = models['chooser_model']
    feat_mean = models['feature_mean']
    feat_std = models['feature_std']
    device = next(gate_model.parameters()).device
    refs = load_refs(split_name, teacher_task_id)
    meta = target_payload['meta']
    action_names = list(target_payload['action_space'])
    action_meta = action_meta_from_dataset(meta)
    file_ids = list(target_payload['files'].keys())
    results = []
    file_rows = []
    selector_rows = []
    family_rows = []
    subset_rows = []
    action_hist = []
    override_rates = []
    horizon = int(models['source_variant_cfg']['horizon'])
    eval_margin = float(models['source_variant_cfg'].get('eval_positive_margin', 0.01))

    for file_id in file_ids:
        target_file = target_payload['files'][file_id]
        raw_file = target_payload['files_raw'][file_id]
        nb_segments = int(np.asarray(raw_file['score_table']).shape[0])
        prev_idx = int(target_file['initial_prev_idx'])
        prev_action_id = 0
        prev_yaw_rad = 0.0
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
        rows = []
        file_proxy = 0.0
        file_override = 0
        file_hist = np.zeros((ACTION_COUNT,), dtype=np.int64)
        file_override_good = []

        for seg_idx in range(nb_segments):
            score = np.asarray(raw_file['score_table'][seg_idx, prev_idx], dtype=np.float32)
            base_prob = softmax_np(score)
            base_action = int(target_file['base_action_table'][seg_idx, prev_idx, prev_action_id])
            planner_adv = np.asarray(target_file['advantage_tables'][int(horizon)][seg_idx, prev_idx, prev_action_id], dtype=np.float32)
            planner_action = int(target_file['greedy_action_tables'][int(horizon)][seg_idx, prev_idx, prev_action_id])
            best_family = int(target_file['best_family_tables'][int(horizon)][seg_idx, prev_idx, prev_action_id])
            gate_true = int(target_file['gate_label_tables'][int(horizon)][seg_idx, prev_idx, prev_action_id])
            chooser_true = int(target_file['chooser_label_tables'][int(horizon)][seg_idx, prev_idx, prev_action_id])
            state_feature = np.asarray(target_file['state_features'][seg_idx, prev_idx, prev_action_id], dtype=np.float32)
            action_features = np.asarray(target_file['action_features'][seg_idx, prev_idx, prev_action_id], dtype=np.float32)
            feat = make_state_features(state_feature, action_features, base_action, base_prob)
            feat = ((feat - feat_mean) / feat_std).astype(np.float32).reshape(-1)
            with torch.no_grad():
                gate_prob = torch.softmax(gate_model(torch.from_numpy(feat).unsqueeze(0).to(device)), dim=-1).cpu().numpy()[0]
                chooser_prob = torch.softmax(chooser_model(torch.from_numpy(feat).unsqueeze(0).to(device)), dim=-1).cpu().numpy()[0]
            decision = select_action(base_action, base_prob, gate_prob, chooser_prob, variant_cfg)
            chosen_action = int(decision['chosen_action'])
            chosen_family = family_name_from_action(chosen_action)
            yaw_rad, yaw_deg, yaw_bin = apply_absolute_action(chosen_action, prev_yaw_rad, action_meta, meta['bin_step_deg'], meta['nb_bins'])
            target_action = int(raw_file['task640_teacher_top1_action'][seg_idx, prev_idx])
            target_yaw_ref, _, target_yaw_bin_ref = apply_absolute_action(
                target_action,
                float(raw_file['task640_prev_yaw_rad'][prev_idx]),
                action_meta,
                meta['bin_step_deg'],
                meta['nb_bins'],
            )
            proxy_reward = float(target_file['ati_reward_table'][seg_idx, prev_idx, prev_action_id, chosen_action])
            chosen_adv = float(planner_adv[chosen_action])
            false_override = int(chosen_action != base_action and chosen_adv < eval_margin)
            override_good = int(chosen_action != base_action and chosen_adv >= eval_margin)
            file_override_good.append(override_good if chosen_action != base_action else None)
            file_proxy += proxy_reward
            file_override += int(chosen_action != base_action)
            file_hist[chosen_action] += 1
            entropy = float(-(base_prob * np.log2(base_prob + EPS)).sum())

            rows.append({
                'file_id': file_id,
                'segment_idx': int(raw_file['segment_idx'][seg_idx]),
                'start_label_frame': int(raw_file['start_label_frame'][seg_idx]),
                'start_time_s': float(raw_file['start_time_s'][seg_idx]),
                'duration_frames': int(raw_file['duration_frames'][seg_idx]),
                'prev_yaw_deg': float(np.rad2deg(prev_yaw_rad)),
                'prev_yaw_bin': int(raw_file['task640_prev_yaw_bin'][prev_idx]),
                'base_action_id': int(base_action),
                'base_action': action_names[base_action],
                'chosen_action_id': int(chosen_action),
                'chosen_action': action_names[chosen_action],
                'planner_action': action_names[planner_action],
                'chosen_action_advantage': chosen_adv,
                'false_override': false_override,
                'override_improves': override_good,
                'selection_reason': decision['reason'],
                'yaw_rad': float(yaw_rad),
                'yaw_deg': float(yaw_deg),
                'yaw_bin': int(yaw_bin),
                'target_yaw_rad': float(target_yaw_ref),
                'target_yaw_deg': float(np.rad2deg(target_yaw_ref)),
                'target_yaw_bin': int(target_yaw_bin_ref),
                'proxy_reward': float(proxy_reward),
                'pred_entropy': float(entropy),
            })
            selector_rows.append({
                'split': split_name,
                'variant': variant_name,
                'file_id': file_id,
                'segment_idx': int(raw_file['segment_idx'][seg_idx]),
                'base_action': action_names[base_action],
                'base_action_id': int(base_action),
                'planner_action': action_names[planner_action],
                'planner_best_family': FAMILY_NAMES[best_family],
                'chosen_action': action_names[chosen_action],
                'chosen_action_id': int(chosen_action),
                'chosen_family': chosen_family,
                'raw_gate_pred_override': int(decision['raw_gate_pred'] == GATE_OVERRIDE),
                'gate_pred_override': int(decision['effective_override']),
                'gate_override_prob': float(decision['gate_override_prob']),
                'gate_threshold_used': float(decision['threshold_used']),
                'chooser_conf_threshold_used': float(decision['conf_threshold_used']),
                'gate_true_override': int(gate_true == GATE_OVERRIDE),
                'chooser_pred_family': FAMILY_NAMES[int(decision['chooser_pred'])],
                'chooser_true_family': FAMILY_NAMES[chooser_true] if chooser_true >= 0 else 'ignore',
                'chooser_confidence': float(decision['chooser_confidence']),
                'override': int(chosen_action != base_action),
                'false_override': false_override,
                'override_improves': override_good,
                'selection_reason': decision['reason'],
            })
            pred_action_ids.append(int(chosen_action))
            target_action_ids.append(int(target_action))
            pred_yaw_rad.append(float(yaw_rad))
            target_yaw_rad.append(float(raw_file['teacher_yaw_rad'][seg_idx]))
            pred_yaw_bins.append(int(yaw_bin))
            target_yaw_bins.append(int(raw_file['teacher_yaw_bin'][seg_idx]))
            pred_entropy.append(float(entropy))
            pred_scores.append(np.asarray(score, dtype=np.float32))
            teacher_utility_raw.append(np.asarray(raw_file['task640_action_utilities_raw'][seg_idx, prev_idx], dtype=np.float32))
            teacher_margin.append(float(raw_file['task640_teacher_top1_margin'][seg_idx, prev_idx]))
            teacher_hold_margin.append(float(raw_file['task640_teacher_top1_hold_margin'][seg_idx, prev_idx]))
            teacher_hold_near_best.append(int(raw_file['task640_hold_near_best'][seg_idx, prev_idx]))
            teacher_hold_activation.append(0)
            teacher_top2_action_ids.append(int(raw_file['task640_teacher_top2_action'][seg_idx, prev_idx]))
            teacher_best_gain.append(float(raw_file['task640_best_gain'][seg_idx, prev_idx]))
            teacher_ambiguity.append(float(raw_file['ambiguity'][seg_idx]))
            teacher_prev_yaw_distance_bins.append(float(min(
                abs(int(raw_file['task640_prev_yaw_bin'][prev_idx]) - int(raw_file['teacher_yaw_bin'][seg_idx])),
                int(meta['nb_bins']) - abs(int(raw_file['task640_prev_yaw_bin'][prev_idx]) - int(raw_file['teacher_yaw_bin'][seg_idx])),
            )))
            prev_idx = int(target_file['next_prev_idx'][prev_idx, chosen_action])
            prev_action_id = int(target_file['next_prev_action'][chosen_action])
            prev_yaw_rad = float(yaw_rad)

        result = RolloutResult(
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
        )
        results.append(result)
        override_rates.append(float(file_override) / float(max(nb_segments, 1)))
        action_hist.append(file_hist.astype(np.float32) / float(max(np.sum(file_hist), 1)))
        valid_good = [x for x in file_override_good if x is not None]
        file_rows.append({
            'split': split_name,
            'variant': variant_name,
            'file_id': file_id,
            'proxy_return': float(file_proxy),
            'hold_ratio': float(np.mean(np.asarray(pred_action_ids) == 0)) if pred_action_ids else 0.0,
            'switch_rate': float(np.mean(np.asarray(pred_action_ids)[1:] != np.asarray(pred_action_ids)[:-1])) if len(pred_action_ids) > 1 else 0.0,
            'override_rate': float(file_override) / float(max(nb_segments, 1)),
            'dominant_action': action_names[int(np.argmax(file_hist))],
            'override_improvement_rate': float(np.mean(valid_good)) if valid_good else 0.0,
        })

    induced = evaluate_rollout_bundle_local(
        rollout_results=results,
        rollout_dir=os.path.join(eval_root, variant_name, split_name, 'rollouts'),
        induced_output_dir=os.path.join(eval_root, variant_name, split_name, 'induced'),
        teacher_task_id=teacher_task_id,
        evaluator_job_id=evaluator_job_id,
        subset_file_ids=file_ids,
        subset_tag=target_payload['subset_tag'],
        oracle_suffix_tag=f'{variant_name}_{split_name}',
        force_rebuild=True,
    )
    imitation = summarize_rollouts(results, meta)
    comparison = build_gaps(induced, refs)
    full_hist = np.mean(np.asarray(action_hist, dtype=np.float32), axis=0).tolist() if action_hist else [0.0] * ACTION_COUNT
    override_rows = [row for row in selector_rows if row['override'] == 1]
    gate_valid_rows = [row for row in selector_rows if row['gate_true_override'] in (0, 1)]
    chooser_valid_rows = [row for row in selector_rows if row['gate_pred_override'] == 1 and row['chooser_true_family'] != 'ignore']

    for family_name in FAMILY_NAMES:
        fam_rows = [row for row in override_rows if row['chosen_family'] == family_name]
        family_rows.append({
            'split': split_name,
            'variant': variant_name,
            'family': family_name,
            'override_count': int(len(fam_rows)),
            'override_rate': float(len(fam_rows)) / float(max(len(selector_rows), 1)),
            'improvement_rate': float(np.mean([row['override_improves'] for row in fam_rows])) if fam_rows else 0.0,
            'false_override_rate': float(np.mean([row['false_override'] for row in fam_rows])) if fam_rows else 0.0,
        })

    subset_key_map = {}
    for row in selector_rows:
        key = (row['base_action'], row['chosen_family'])
        subset_key_map.setdefault(key, []).append(row)
    for (base_action, chosen_family), rows_group in subset_key_map.items():
        override_group = [r for r in rows_group if r['override'] == 1]
        subset_rows.append({
            'split': split_name,
            'variant': variant_name,
            'base_action': base_action,
            'chosen_family': chosen_family,
            'count': int(len(rows_group)),
            'override_count': int(len(override_group)),
            'override_rate': float(len(override_group)) / float(max(len(rows_group), 1)),
            'improvement_rate': float(np.mean([r['override_improves'] for r in override_group])) if override_group else 0.0,
            'false_override_rate': float(np.mean([r['false_override'] for r in override_group])) if override_group else 0.0,
        })

    summary = {
        'task': 'task703D',
        'variant': variant_name,
        'variant_cfg': variant_cfg,
        'split': split_name,
        'source_variant': models['source_variant'],
        'source_variant_cfg': models['source_variant_cfg'],
        'source_gate_train_eval': models['source_gate_train_eval'],
        'source_gate_val_eval': models['source_gate_val_eval'],
        'source_chooser_train_eval': models['source_chooser_train_eval'],
        'source_chooser_val_eval': models['source_chooser_val_eval'],
        'induced_seld': induced,
        'imitation_metrics': imitation,
        'full_action_histogram': full_hist,
        'override_rate': float(np.mean(override_rates)) if override_rates else 0.0,
        'comparison_gaps': comparison,
        'gap_to_task700_best_planner': float(induced['SELD']) - float(planner_best_seld),
        'gap_to_task702_best': float(induced['SELD']) - float(refs.get('task702_best', np.nan)),
        'planner_recovery_ratio': 0.0 if comparison.get('task640v2') is None else (
            float(comparison['task640v2'] - induced['SELD']) / max(float(comparison['task640v2'] - planner_best_seld), EPS)
        ),
        'gate_override_rate': float(np.mean([row['gate_pred_override'] for row in selector_rows])) if selector_rows else 0.0,
        'raw_gate_override_rate': float(np.mean([row['raw_gate_pred_override'] for row in selector_rows])) if selector_rows else 0.0,
        'gate_precision': float(np.mean([row['gate_true_override'] for row in gate_valid_rows if row['gate_pred_override'] == 1])) if any(row['gate_pred_override'] == 1 for row in gate_valid_rows) else 0.0,
        'gate_recall': float(np.mean([row['gate_pred_override'] for row in gate_valid_rows if row['gate_true_override'] == 1])) if any(row['gate_true_override'] == 1 for row in gate_valid_rows) else 0.0,
        'chooser_accuracy_on_override_subset': float(np.mean([row['chooser_pred_family'] == row['chooser_true_family'] for row in chooser_valid_rows])) if chooser_valid_rows else 0.0,
        'override_improvement_rate': float(np.mean([row['override_improves'] for row in override_rows])) if override_rows else 0.0,
        'selector_false_override_rate': float(np.mean([row['false_override'] for row in override_rows])) if override_rows else 0.0,
        'planner_family_match_rate': float(np.mean([row['chooser_pred_family'] == row['planner_best_family'] for row in selector_rows if row['gate_pred_override'] == 1])) if any(row['gate_pred_override'] == 1 for row in selector_rows) else 0.0,
        'selector_rows': selector_rows,
        'file_rows': file_rows,
        'family_rows': family_rows,
        'subset_rows': subset_rows,
    }
    return summary


def load_task702_baseline(split_name):
    path = TASK702_SMALLVAL if split_name == 'smallval' else TASK702_SMOKE
    if not os.path.isfile(path):
        return None
    return json.load(open(path, 'r', encoding='utf-8'))


def load_task703c_refs(split_name):
    mapping = TASK703C_SMALLVAL if split_name == 'smallval' else TASK703C_SMOKE
    refs = {}
    for variant_name, path in mapping.items():
        if os.path.isfile(path):
            refs[variant_name] = json.load(open(path, 'r', encoding='utf-8'))
    return refs


def append_reference_rows(comparison_rows, teacher_task_id):
    for split_name in ['smoke', 'smallval']:
        refs = load_refs(split_name, teacher_task_id)
        task702 = load_task702_baseline(split_name)
        task703c_refs = load_task703c_refs(split_name)
        comparison_rows.append({
            'split': split_name,
            'variant': 'task640v2_both_ref',
            'induced_seld': float(refs['task640v2']),
            'hold_ratio': None,
            'override_rate': 0.0,
            'switch_rate': None,
            'gap_to_task640v2': 0.0,
            'gap_to_task702_best': float(refs['task640v2'] - refs.get('task702_best', np.nan)) if 'task702_best' in refs else None,
            'gap_to_lag_prev_teacher': float(refs['task640v2'] - refs['lag_prev_teacher']) if refs.get('lag_prev_teacher') is not None else None,
            'gap_to_task700_best_planner': None,
            'planner_recovery_ratio': None,
            'gate_precision': None,
            'gate_recall': None,
            'chooser_accuracy_on_override_subset': None,
            'override_improvement_rate': None,
                'selector_false_override_rate': None,
                'planner_family_match_rate': None,
            })
        if task702 is not None:
            comparison_rows.append({
                'split': split_name,
                'variant': 'task702_best_ref',
                'induced_seld': float(task702['induced_seld']['SELD']),
                'hold_ratio': float(task702['imitation_metrics']['hold_ratio']),
                'override_rate': float(task702.get('override_rate', 0.0) or 0.0),
                'switch_rate': float(task702['imitation_metrics']['switch_rate']),
                'gap_to_task640v2': float(task702['comparison_gaps']['gap_to_task640v2_SELD']),
                'gap_to_task702_best': 0.0,
                'gap_to_lag_prev_teacher': float(task702['comparison_gaps']['gap_to_lag_prev_teacher_SELD']),
                'gap_to_task700_best_planner': float(task702.get('gap_to_task700_best_planner', np.nan)),
                'planner_recovery_ratio': float(task702.get('planner_recovery_ratio', np.nan)),
                'gate_precision': None,
                'gate_recall': None,
                'chooser_accuracy_on_override_subset': None,
                'override_improvement_rate': None,
                'selector_false_override_rate': float(task702.get('selector_false_override_rate', np.nan)),
                'planner_family_match_rate': None,
            })
        for variant_name, summary in task703c_refs.items():
            comparison_rows.append({
                'split': split_name,
                'variant': variant_name,
                'induced_seld': float(summary['induced_seld']['SELD']),
                'hold_ratio': float(summary['imitation_metrics']['hold_ratio']),
                'override_rate': float(summary.get('override_rate', 0.0) or 0.0),
                'switch_rate': float(summary['imitation_metrics']['switch_rate']),
                'gap_to_task640v2': float(summary['comparison_gaps']['gap_to_task640v2_SELD']),
                'gap_to_task702_best': float(summary.get('gap_to_task702_best', np.nan)),
                'gap_to_lag_prev_teacher': float(summary['comparison_gaps']['gap_to_lag_prev_teacher_SELD']),
                'gap_to_task700_best_planner': float(summary.get('gap_to_task700_best_planner', np.nan)),
                'planner_recovery_ratio': float(summary.get('planner_recovery_ratio', np.nan)),
                'gate_precision': float(summary.get('gate_precision', np.nan)),
                'gate_recall': float(summary.get('gate_recall', np.nan)),
                'chooser_accuracy_on_override_subset': float(summary.get('chooser_accuracy_on_override_subset', np.nan)),
                'override_improvement_rate': float(summary.get('override_improvement_rate', np.nan)),
                'selector_false_override_rate': float(summary.get('selector_false_override_rate', np.nan)),
                'planner_family_match_rate': float(summary.get('planner_family_match_rate', np.nan)),
            })


def save_csv(path, rows):
    ensure_dir(os.path.dirname(path))
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ['variant'])
        writer.writeheader()
        writer.writerows(rows)


def cmd_run_series(args):
    device = pick_device(args.device)
    models = load_models(args.checkpoint_path, device)
    smoke_payload = torch.load(args.smoke_target_path, map_location='cpu', weights_only=False)
    smallval_payload = torch.load(args.smallval_target_path, map_location='cpu', weights_only=False)
    smoke_planner = json.load(open(args.smoke_planner_summary_json, 'r', encoding='utf-8'))
    smallval_planner = json.load(open(args.smallval_planner_summary_json, 'r', encoding='utf-8'))
    comparison_rows = []
    family_rows = []
    subset_rows = []
    all_summaries = {}

    for variant_name in args.variants.split(','):
        variant_name = variant_name.strip()
        if not variant_name:
            continue
        cfg = VARIANT_CONFIGS[variant_name]
        smoke_summary = evaluate_variant(
            target_payload=smoke_payload,
            models=models,
            variant_name=variant_name,
            variant_cfg=cfg,
            split_name='smoke',
            teacher_task_id=args.teacher_task_id,
            evaluator_job_id=args.evaluator_job_id,
            planner_best_seld=float(smoke_planner['best_planner']['induced_seld']),
            eval_root=args.eval_root,
        )
        save_split_summary(os.path.join(args.eval_root, variant_name, 'smoke'), smoke_summary)
        smallval_summary = evaluate_variant(
            target_payload=smallval_payload,
            models=models,
            variant_name=variant_name,
            variant_cfg=cfg,
            split_name='smallval',
            teacher_task_id=args.teacher_task_id,
            evaluator_job_id=args.evaluator_job_id,
            planner_best_seld=float(smallval_planner['best_planner']['induced_seld']),
            eval_root=args.eval_root,
        )
        save_split_summary(os.path.join(args.eval_root, variant_name, 'smallval'), smallval_summary)
        all_summaries[variant_name] = {'smoke': smoke_summary, 'smallval': smallval_summary}
        for split_name, sm in [('smoke', smoke_summary), ('smallval', smallval_summary)]:
            comparison_rows.append({
                'split': split_name,
                'variant': variant_name,
                'induced_seld': float(sm['induced_seld']['SELD']),
                'hold_ratio': float(sm['imitation_metrics']['hold_ratio']),
                'override_rate': float(sm['override_rate']),
                'switch_rate': float(sm['imitation_metrics']['switch_rate']),
                'gap_to_task640v2': float(sm['comparison_gaps']['gap_to_task640v2_SELD']),
                'gap_to_task702_best': float(sm['gap_to_task702_best']),
                'gap_to_lag_prev_teacher': float(sm['comparison_gaps']['gap_to_lag_prev_teacher_SELD']),
                'gap_to_task700_best_planner': float(sm['gap_to_task700_best_planner']),
                'planner_recovery_ratio': float(sm['planner_recovery_ratio']),
                'gate_precision': float(sm['gate_precision']),
                'gate_recall': float(sm['gate_recall']),
                'chooser_accuracy_on_override_subset': float(sm['chooser_accuracy_on_override_subset']),
                'override_improvement_rate': float(sm['override_improvement_rate']),
                'selector_false_override_rate': float(sm['selector_false_override_rate']),
                'planner_family_match_rate': float(sm['planner_family_match_rate']),
            })
            family_rows.extend(sm['family_rows'])
            subset_rows.extend(sm['subset_rows'])

    append_reference_rows(comparison_rows, args.teacher_task_id)
    smoke_rows = [r for r in comparison_rows if r['split'] == 'smoke' and r['variant'].startswith('task703D_')]
    smallval_rows = [r for r in comparison_rows if r['split'] == 'smallval' and r['variant'].startswith('task703D_')]
    smoke_best = min(smoke_rows, key=lambda r: r['induced_seld']) if smoke_rows else None
    smallval_best = min(smallval_rows, key=lambda r: r['induced_seld']) if smallval_rows else None
    package = {
        'task': 'task703D',
        'purpose': 'right-family conditional tightening branch for task703 gate/chooser',
        'source_variant': models['source_variant'],
        'smoke_best_variant': smoke_best['variant'] if smoke_best else None,
        'smallval_best_variant': smallval_best['variant'] if smallval_best else None,
        'variants': list(all_summaries.keys()),
    }
    ensure_dir(args.output_root)
    save_csv(os.path.join(args.output_root, 'comparison.csv'), comparison_rows)
    save_csv(os.path.join(args.output_root, 'family_breakdown.csv'), family_rows)
    save_csv(os.path.join(args.output_root, 'subset_breakdown.csv'), subset_rows)
    save_csv(os.path.join(args.sweep_root, 'smoke_results.csv'), [r for r in comparison_rows if r['split'] == 'smoke'])
    save_csv(os.path.join(args.sweep_root, 'smallval_results.csv'), [r for r in comparison_rows if r['split'] == 'smallval'])
    with open(os.path.join(args.output_root, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(to_jsonable({'package': package, 'summaries': all_summaries}), f, indent=2)
    with open(os.path.join(args.output_root, 'summary.md'), 'w', encoding='utf-8') as f:
        f.write('# Task703D Package\n\n')
        f.write(f'- source_variant: `{models["source_variant"]}`\n')
        if smoke_best:
            f.write(f'- smoke_best_variant: `{smoke_best["variant"]}` ({smoke_best["induced_seld"]:.6f})\n')
        if smallval_best:
            f.write(f'- smallval_best_variant: `{smallval_best["variant"]}` ({smallval_best["induced_seld"]:.6f})\n')
    print(json.dumps(to_jsonable(package), indent=2))


def build_parser():
    parser = argparse.ArgumentParser(description='Task703D right-family conditional tightening')
    sub = parser.add_subparsers(dest='command', required=True)

    run_series = sub.add_parser('run-series')
    run_series.add_argument('--teacher-task-id', default='612')
    run_series.add_argument('--device', default='auto')
    run_series.add_argument('--checkpoint-path', default=SOURCE_CHECKPOINT)
    run_series.add_argument('--smoke-target-path', default=SMOKE_TARGET)
    run_series.add_argument('--smallval-target-path', default=SMALLVAL_TARGET)
    run_series.add_argument('--smoke-planner-summary-json', default=SMOKE_PLANNER)
    run_series.add_argument('--smallval-planner-summary-json', default=SMALLVAL_PLANNER)
    run_series.add_argument('--evaluator-job-id', default='oracle612')
    run_series.add_argument('--variants', default=','.join(VARIANT_CONFIGS.keys()))
    run_series.add_argument('--eval-root', default=os.path.join('policy_eval', 'task703d_variants'))
    run_series.add_argument('--sweep-root', default=os.path.join('policy_eval', 'task703d_sweep'))
    run_series.add_argument('--output-root', default=os.path.join('results_l2', 'task703d_package'))
    run_series.set_defaults(func=cmd_run_series)
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
