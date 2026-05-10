import argparse
import csv
import hashlib
import json
import math
import os
from collections import defaultdict

import numpy as np
import torch

import parameters
import SELD_evaluation_metrics
from cls_compute_seld_results import ComputeSELDResults
from task811_pipeline import (
    EPS,
    angular_distance_rad,
    build_state_vector,
    clip_angle_rad_to_range,
    deterministic_initial_yaw_deg,
    format_action_value,
    histogram_entropy,
    load_policy,
    load_simulator,
    normalize_initial_yaw_deg,
    pick_device,
    summarize_scalar_list,
)


TASK_CONFIGS = {
    'task810': {
        'checkpoint_path': 'results_l2/task810_rl/task810_smoke_t612/best.pt',
        'eval_root': 'policy_eval/task810_rlonly_task810_smoke_t612',
        'summary_json': 'policy_eval/task810_rlonly_task810_smoke_t612/summary.json',
        'seed': 7,
        'sampled_seed': 19,
    },
    'task811': {
        'checkpoint_path': 'results_l2/task811_rl/task811_smoke_t612/best.pt',
        'eval_root': 'policy_eval/task811_rlonly_task811_smoke_t612',
        'summary_json': 'policy_eval/task811_rlonly_task811_smoke_t612/summary.json',
        'seed': 7,
        'sampled_seed': 19,
    },
}


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def stable_int_hash(text):
    return int(hashlib.md5(str(text).encode('utf-8')).hexdigest()[:8], 16)


def tuple_key(values):
    return ' '.join(format_action_value(v) for v in values) if values else 'EMPTY'


def default_simulator_path(split_name, teacher_task_id='612'):
    if split_name == 'smallval':
        return f'results_l2/task650_simulator/task650_smallval_t{teacher_task_id}/simulator.pt'
    return f'results_l2/task650_simulator/task650_smoke_t{teacher_task_id}/simulator.pt'


def action_name(delta_deg):
    delta_deg = float(delta_deg)
    if abs(delta_deg + 15.0) < 1e-6:
        return 'yaw_m15'
    if abs(delta_deg) < 1e-6:
        return 'hold'
    if abs(delta_deg - 15.0) < 1e-6:
        return 'yaw_p15'
    return format_action_value(delta_deg)


def summarize_choice_counter(rows, delta_actions_deg):
    hist = np.zeros((len(delta_actions_deg),), dtype=np.int64)
    for idx in rows:
        if idx is not None:
            hist[int(idx)] += 1
    return hist.astype(int).tolist()


def build_metric(score_obj):
    if score_obj.segment_level:
        return SELD_evaluation_metrics.SELDMetricsSegmentLevel(
            nb_classes=score_obj._feat_cls.get_nb_classes(),
            doa_threshold=score_obj._doa_thresh,
            average=score_obj._average,
        )
    return SELD_evaluation_metrics.SELDMetrics(
        nb_classes=score_obj._feat_cls.get_nb_classes(),
        doa_threshold=score_obj._doa_thresh,
        average=score_obj._average,
        eval_dist=score_obj.evaluate_distance,
        dist_threshold=score_obj._dist_thresh,
        reldist_threshold=score_obj._reldist_thresh,
    )


def compute_single_file_seld(score_obj, pred_dir, file_id):
    pred_name = f'{file_id}.csv'
    pred_path = os.path.join(pred_dir, pred_name)
    pred_dict = score_obj._feat_cls.load_output_format_file(pred_path)
    pred_dict = score_obj._feat_cls.convert_output_format_polar_to_cartesian(pred_dict)
    nb_ref_frames = score_obj._ref_labels[pred_name][1]
    if score_obj.segment_level:
        pred_labels = score_obj._feat_cls.segment_labels(pred_dict, nb_ref_frames)
    else:
        pred_labels = score_obj._feat_cls.organize_labels(pred_dict, nb_ref_frames)
    metric = build_metric(score_obj)
    metric.update_seld_scores(pred_labels, score_obj._ref_labels[pred_name][0], eval_dist=score_obj.evaluate_distance)
    if score_obj.evaluate_distance:
        ER, F, AngE, DistE, RelDistE, LR, seld_scr, _ = metric.compute_seld_scores()
        return {
            'SELD': float(seld_scr),
            'ER': float(ER),
            'F_score': float(F),
            'AngularError': float(AngE),
            'DistanceError': float(DistE),
            'RelativeDistanceError': float(RelDistE),
            'LR': float(LR),
        }
    ER, F, AngE, LR, seld_scr, _ = metric.compute_seld_scores()
    return {
        'SELD': float(seld_scr),
        'ER': float(ER),
        'F_score': float(F),
        'AngularError': float(AngE),
        'DistanceError': float('nan'),
        'RelativeDistanceError': float('nan'),
        'LR': float(LR),
    }


def statewise_sample_idx(probs, key):
    rng = np.random.default_rng(stable_int_hash(key))
    return int(rng.choice(len(probs), p=probs))


def simulate_rollout(
    model,
    file_payload,
    file_id,
    delta_actions_deg,
    initial_yaw_deg,
    deterministic,
    device,
    sample_temperature,
    seed,
    split_name,
    task_name,
    mode_name,
    max_steps=None,
):
    zero_idx = int(np.argmin(np.abs(np.asarray(delta_actions_deg, dtype=np.float32))))
    current_yaw = math.radians(float(initial_yaw_deg))
    prev_action_idx = zero_idx
    nseg_total = int(np.asarray(file_payload['segment_idx']).shape[0])
    if max_steps is not None:
        nseg_total = min(nseg_total, int(max_steps))
    actual_rng = np.random.default_rng(stable_int_hash(f'{seed}:{split_name}:{file_id}'))
    action_ids = []
    rows = []
    for local_step in range(nseg_total):
        seg_idx = int(np.asarray(file_payload['segment_idx'])[local_step])
        state_np, prev_idx = build_state_vector(file_payload, local_step, current_yaw, prev_action_idx, delta_actions_deg)
        state = torch.from_numpy(state_np).unsqueeze(0).to(device)
        with torch.no_grad():
            logits, _ = model(state)
        logits_np = logits.cpu().numpy()[0].astype(np.float32, copy=False)
        probs = torch.softmax(logits, dim=-1).cpu().numpy()[0].astype(np.float32, copy=False)
        probs_temp = torch.softmax(logits / max(float(sample_temperature), EPS), dim=-1).cpu().numpy()[0].astype(np.float32, copy=False)
        order = np.argsort(probs)[::-1]
        top1 = int(order[0])
        top2 = int(order[1]) if probs.shape[0] > 1 else int(order[0])
        if deterministic:
            action_idx = top1
        else:
            action_idx = int(actual_rng.choice(len(delta_actions_deg), p=probs_temp))
        same_state_sample = statewise_sample_idx(
            probs_temp,
            key=f'{task_name}:{mode_name}:{split_name}:{file_id}:{normalize_initial_yaw_deg(initial_yaw_deg)}:{local_step}:{round(math.degrees(current_yaw), 4)}',
        )
        quant_yaw = float(file_payload['task640_prev_yaw_rad'][prev_idx])
        ambiguity_arr = np.asarray(file_payload.get('ambiguity', np.zeros((nseg_total,), dtype=np.float32)), dtype=np.float32)
        l3_conf_arr = np.asarray(file_payload.get('l3_conf', np.zeros((nseg_total,), dtype=np.float32)), dtype=np.float32)
        entropy = float(-(probs * np.log(np.clip(probs, EPS, None))).sum())
        row = {
            'task': task_name,
            'split': split_name,
            'mode': mode_name,
            'file_id': file_id,
            'initial_yaw_deg': float(initial_yaw_deg),
            'step_idx': int(local_step),
            'segment_idx': int(seg_idx),
            'current_yaw_before_deg': float(math.degrees(current_yaw)),
            'quant_prev_yaw_deg': float(math.degrees(quant_yaw)),
            'yaw_distance_norm': float(angular_distance_rad(current_yaw, quant_yaw) / math.pi),
            'ambiguity': float(ambiguity_arr[local_step]),
            'l3_conf': float(l3_conf_arr[local_step]),
            'chosen_action_idx': int(action_idx),
            'chosen_action_deg': float(delta_actions_deg[action_idx]),
            'chosen_action_name': action_name(delta_actions_deg[action_idx]),
            'greedy_action_idx': int(top1),
            'greedy_action_deg': float(delta_actions_deg[top1]),
            'greedy_action_name': action_name(delta_actions_deg[top1]),
            'top2_action_idx': int(top2),
            'top2_action_deg': float(delta_actions_deg[top2]),
            'top2_action_name': action_name(delta_actions_deg[top2]),
            'same_state_sampled_action_idx': int(same_state_sample),
            'same_state_sampled_action_deg': float(delta_actions_deg[same_state_sample]),
            'same_state_greedy_sample_diff': int(same_state_sample != top1),
            'expected_greedy_sampled_diff': float(1.0 - probs_temp[top1]),
            'top1_prob': float(probs[top1]),
            'top2_prob': float(probs[top2]),
            'prob_margin': float(probs[top1] - probs[top2]),
            'logit_margin': float(logits_np[top1] - logits_np[top2]),
            'chosen_prob': float(probs[action_idx]),
            'max_prob': float(probs[top1]),
            'entropy': entropy,
        }
        rows.append(row)
        current_yaw = clip_angle_rad_to_range(current_yaw + math.radians(float(delta_actions_deg[action_idx])), -90.0, 90.0)
        prev_action_idx = int(action_idx)
        action_ids.append(int(action_idx))
    return rows, action_ids


def analyze_file_counterfactual(
    task_name,
    split_name,
    file_id,
    file_payload,
    model,
    delta_actions_deg,
    initial_yaw_choices_deg,
    device,
    sample_temperature,
    greedy_seed,
    sampled_seed,
    analysis_steps,
):
    out_rows = []
    greedy_first_actions = []
    greedy_first_three = []
    sampled_first_actions = []
    sampled_first_three = []
    for yaw_deg in initial_yaw_choices_deg:
        greedy_rows, greedy_actions = simulate_rollout(
            model,
            file_payload,
            file_id,
            delta_actions_deg,
            initial_yaw_deg=yaw_deg,
            deterministic=True,
            device=device,
            sample_temperature=1.0,
            seed=greedy_seed,
            split_name=f'greedy_{split_name}_counterfactual',
            task_name=task_name,
            mode_name='greedy_counterfactual',
            max_steps=analysis_steps,
        )
        sampled_rows, sampled_actions = simulate_rollout(
            model,
            file_payload,
            file_id,
            delta_actions_deg,
            initial_yaw_deg=yaw_deg,
            deterministic=False,
            device=device,
            sample_temperature=sample_temperature,
            seed=sampled_seed,
            split_name=f'sampled_{split_name}_counterfactual',
            task_name=task_name,
            mode_name='sampled_counterfactual',
            max_steps=analysis_steps,
        )
        greedy_first = None if not greedy_actions else float(delta_actions_deg[int(greedy_actions[0])])
        greedy_second = None if len(greedy_actions) < 2 else float(delta_actions_deg[int(greedy_actions[1])])
        greedy_third = None if len(greedy_actions) < 3 else float(delta_actions_deg[int(greedy_actions[2])])
        sampled_first = None if not sampled_actions else float(delta_actions_deg[int(sampled_actions[0])])
        sampled_second = None if len(sampled_actions) < 2 else float(delta_actions_deg[int(sampled_actions[1])])
        sampled_third = None if len(sampled_actions) < 3 else float(delta_actions_deg[int(sampled_actions[2])])
        greedy_prefix2 = tuple_key([float(delta_actions_deg[idx]) for idx in greedy_actions[:2]])
        greedy_prefix3 = tuple_key([float(delta_actions_deg[idx]) for idx in greedy_actions[:3]])
        sampled_prefix2 = tuple_key([float(delta_actions_deg[idx]) for idx in sampled_actions[:2]])
        sampled_prefix3 = tuple_key([float(delta_actions_deg[idx]) for idx in sampled_actions[:3]])
        greedy_first_actions.append(greedy_first)
        greedy_first_three.append(greedy_prefix3)
        sampled_first_actions.append(sampled_first)
        sampled_first_three.append(sampled_prefix3)
        out_rows.append({
            'task': task_name,
            'split': split_name,
            'file_id': file_id,
            'initial_yaw_deg': float(yaw_deg),
            'greedy_first_action_deg': greedy_first,
            'greedy_second_action_deg': greedy_second,
            'greedy_third_action_deg': greedy_third,
            'greedy_first_2_prefix': greedy_prefix2,
            'greedy_first_3_prefix': greedy_prefix3,
            'sampled_first_action_deg': sampled_first,
            'sampled_second_action_deg': sampled_second,
            'sampled_third_action_deg': sampled_third,
            'sampled_first_2_prefix': sampled_prefix2,
            'sampled_first_3_prefix': sampled_prefix3,
            'greedy_prob_margin_mean_first3': float(np.mean([r['prob_margin'] for r in greedy_rows])) if greedy_rows else 0.0,
            'sampled_prob_margin_mean_first3': float(np.mean([r['prob_margin'] for r in sampled_rows])) if sampled_rows else 0.0,
        })
    return out_rows, {
        'same_greedy_first_action_across_initial_yaws': int(len(set(greedy_first_actions)) == 1),
        'same_greedy_first_three_prefix_across_initial_yaws': int(len(set(greedy_first_three)) == 1),
        'same_sampled_first_action_across_initial_yaws': int(len(set(sampled_first_actions)) == 1),
        'same_sampled_first_three_prefix_across_initial_yaws': int(len(set(sampled_first_three)) == 1),
        'unique_greedy_first_actions': int(len(set(greedy_first_actions))),
    }


def write_csv(path, rows, fieldnames):
    ensure_dir(os.path.dirname(path))
    with open(path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_action_feature_summary(rows, delta_actions_deg):
    by_action = {}
    for idx, delta_deg in enumerate(delta_actions_deg):
        action_rows = [r for r in rows if int(r['chosen_action_idx']) == int(idx)]
        by_action[action_name(delta_deg)] = {
            'count': int(len(action_rows)),
            'prob_margin_summary': summarize_scalar_list(r['prob_margin'] for r in action_rows),
            'entropy_summary': summarize_scalar_list(r['entropy'] for r in action_rows),
            'ambiguity_summary': summarize_scalar_list(r['ambiguity'] for r in action_rows),
            'l3_conf_summary': summarize_scalar_list(r['l3_conf'] for r in action_rows),
            'yaw_distance_norm_summary': summarize_scalar_list(r['yaw_distance_norm'] for r in action_rows),
        }
    return by_action


def analyze_task(task_name, cfg, args, score_obj):
    device = pick_device(args.device)
    ckpt, model = load_policy(cfg['checkpoint_path'], device=device)
    delta_actions_deg = tuple(float(x) for x in ckpt['delta_actions_deg'])
    initial_yaw_choices_deg = tuple(float(x) for x in ckpt.get('initial_yaw_choices_deg', (-30.0, 0.0, 30.0)))
    eval_summary = json.loads(open(cfg['summary_json'], 'r', encoding='utf-8').read())
    compare_lookup = {(row['split'], row['policy_mode']): row for row in eval_summary['comparison_rows']}
    task_summary = {
        'checkpoint_path': cfg['checkpoint_path'],
        'delta_actions_deg': list(delta_actions_deg),
        'initial_yaw_choices_deg': list(initial_yaw_choices_deg),
        'splits': {},
    }
    flatness_rows = []
    first_step_rows = []
    file_rows = []

    for split_name in ['smoke', 'smallval']:
        sim_payload = load_simulator(default_simulator_path(split_name, args.teacher_task_id))
        file_ids = list(sim_payload.get('val_file_ids', []))
        eval_root = os.path.join(cfg['eval_root'], split_name)
        induced_dirs = {
            'greedy': os.path.join(eval_root, 'greedy_induced'),
            'sampled': os.path.join(eval_root, 'sampled_induced'),
            'fixed_yaw0': os.path.join(eval_root, 'fixed_yaw0_induced'),
            'matched_fixed': os.path.join(eval_root, 'matched_fixed_induced'),
        }

        actual_rows_by_mode = {}
        per_file_action_counts = defaultdict(list)
        per_file_prob_margins = defaultdict(list)
        per_file_same_state_diff = defaultdict(list)

        for mode_name, deterministic, seed, sample_temp in [
            ('greedy', True, cfg['seed'], 1.0),
            ('sampled', False, cfg['sampled_seed'], args.sample_temperature),
        ]:
            mode_rows = []
            for file_id in file_ids:
                file_payload = sim_payload['files'][file_id]
                initial_yaw_deg = deterministic_initial_yaw_deg(
                    file_id,
                    seed,
                    initial_yaw_choices_deg,
                    split_name=f'{mode_name}_{split_name}',
                )
                rows, action_ids = simulate_rollout(
                    model,
                    file_payload,
                    file_id,
                    delta_actions_deg,
                    initial_yaw_deg=initial_yaw_deg,
                    deterministic=deterministic,
                    device=device,
                    sample_temperature=sample_temp,
                    seed=seed,
                    split_name=f'{mode_name}_{split_name}',
                    task_name=task_name,
                    mode_name=mode_name,
                    max_steps=None,
                )
                mode_rows.extend(rows)
                if mode_name == 'greedy':
                    per_file_action_counts[file_id] = action_ids
                    per_file_prob_margins[file_id].extend(r['prob_margin'] for r in rows)
                    per_file_same_state_diff[file_id].extend(r['same_state_greedy_sample_diff'] for r in rows)
            actual_rows_by_mode[mode_name] = mode_rows
            flatness_rows.extend(mode_rows)

        counterfactual_summaries = {}
        same_first_action_rates = []
        same_first_prefix_rates = []
        unique_first_counts = []
        for file_id in file_ids:
            cf_rows, cf_summary = analyze_file_counterfactual(
                task_name,
                split_name,
                file_id,
                sim_payload['files'][file_id],
                model,
                delta_actions_deg,
                initial_yaw_choices_deg,
                device=device,
                sample_temperature=args.sample_temperature,
                greedy_seed=cfg['seed'],
                sampled_seed=cfg['sampled_seed'],
                analysis_steps=args.analysis_steps,
            )
            first_step_rows.extend(cf_rows)
            counterfactual_summaries[file_id] = cf_summary
            same_first_action_rates.append(cf_summary['same_greedy_first_action_across_initial_yaws'])
            same_first_prefix_rates.append(cf_summary['same_greedy_first_three_prefix_across_initial_yaws'])
            unique_first_counts.append(cf_summary['unique_greedy_first_actions'])

        greedy_rows = actual_rows_by_mode['greedy']
        sampled_rows = actual_rows_by_mode['sampled']
        greedy_plus15_rows = [r for r in greedy_rows if action_name(r['chosen_action_deg']) == 'yaw_p15']
        greedy_non_plus15_rows = [r for r in greedy_rows if action_name(r['chosen_action_deg']) != 'yaw_p15']

        split_summary = {
            'actual_metrics': {
                'greedy': compare_lookup.get((split_name, 'greedy')),
                'sampled': compare_lookup.get((split_name, 'sampled')),
            },
            'greedy_expected_same_state_divergence': summarize_scalar_list(r['expected_greedy_sampled_diff'] for r in greedy_rows),
            'sampled_expected_same_state_divergence': summarize_scalar_list(r['expected_greedy_sampled_diff'] for r in sampled_rows),
            'greedy_realized_same_state_sample_diff_rate': float(np.mean([r['same_state_greedy_sample_diff'] for r in greedy_rows])) if greedy_rows else 0.0,
            'sampled_realized_same_state_sample_diff_rate': float(np.mean([r['same_state_greedy_sample_diff'] for r in sampled_rows])) if sampled_rows else 0.0,
            'greedy_flatness': {
                'top1_prob': summarize_scalar_list(r['top1_prob'] for r in greedy_rows),
                'top2_prob': summarize_scalar_list(r['top2_prob'] for r in greedy_rows),
                'prob_margin': summarize_scalar_list(r['prob_margin'] for r in greedy_rows),
                'logit_margin': summarize_scalar_list(r['logit_margin'] for r in greedy_rows),
                'entropy': summarize_scalar_list(r['entropy'] for r in greedy_rows),
                'chosen_prob': summarize_scalar_list(r['chosen_prob'] for r in greedy_rows),
                'plus15_margin': summarize_scalar_list(r['prob_margin'] for r in greedy_plus15_rows),
                'non_plus15_margin': summarize_scalar_list(r['prob_margin'] for r in greedy_non_plus15_rows),
            },
            'sampled_flatness': {
                'top1_prob': summarize_scalar_list(r['top1_prob'] for r in sampled_rows),
                'top2_prob': summarize_scalar_list(r['top2_prob'] for r in sampled_rows),
                'prob_margin': summarize_scalar_list(r['prob_margin'] for r in sampled_rows),
                'logit_margin': summarize_scalar_list(r['logit_margin'] for r in sampled_rows),
                'entropy': summarize_scalar_list(r['entropy'] for r in sampled_rows),
                'chosen_prob': summarize_scalar_list(r['chosen_prob'] for r in sampled_rows),
            },
            'counterfactual_shortcut': {
                'analysis_steps': int(args.analysis_steps),
                'same_first_action_across_initial_yaws_rate': float(np.mean(same_first_action_rates)) if same_first_action_rates else 0.0,
                'same_first_three_prefix_across_initial_yaws_rate': float(np.mean(same_first_prefix_rates)) if same_first_prefix_rates else 0.0,
                'mean_unique_first_actions_per_file': float(np.mean(unique_first_counts)) if unique_first_counts else 0.0,
            },
            'greedy_state_features_by_action': build_action_feature_summary(greedy_rows, delta_actions_deg),
            'sampled_state_features_by_action': build_action_feature_summary(sampled_rows, delta_actions_deg),
        }
        task_summary['splits'][split_name] = split_summary

        for file_id in file_ids:
            greedy_metrics = compute_single_file_seld(score_obj, induced_dirs['greedy'], file_id)
            sampled_metrics = compute_single_file_seld(score_obj, induced_dirs['sampled'], file_id)
            fixed_metrics = compute_single_file_seld(score_obj, induced_dirs['fixed_yaw0'], file_id)
            matched_metrics = compute_single_file_seld(score_obj, induced_dirs['matched_fixed'], file_id)
            action_ids = np.asarray(per_file_action_counts[file_id], dtype=np.int64)
            plus15_idx = int(np.argmax(np.asarray(delta_actions_deg, dtype=np.float32)))
            hold_idx = int(np.argmin(np.abs(np.asarray(delta_actions_deg, dtype=np.float32))))
            plus15_rate = float(np.mean(action_ids == plus15_idx)) if action_ids.size else 0.0
            hold_rate = float(np.mean(action_ids == hold_idx)) if action_ids.size else 0.0
            switch_rate = float(np.mean(action_ids[1:] != action_ids[:-1])) if action_ids.size > 1 else 0.0
            severity = float(plus15_rate * counterfactual_summaries[file_id]['same_greedy_first_three_prefix_across_initial_yaws'])
            file_rows.append({
                'task': task_name,
                'split': split_name,
                'file_id': file_id,
                'greedy_actual_seld': float(greedy_metrics['SELD']),
                'sampled_actual_seld': float(sampled_metrics['SELD']),
                'fixed_yaw0_actual_seld': float(fixed_metrics['SELD']),
                'matched_fixed_actual_seld': float(matched_metrics['SELD']),
                'greedy_delta_vs_fixed_yaw0': float(greedy_metrics['SELD'] - fixed_metrics['SELD']),
                'greedy_delta_vs_matched_fixed': float(greedy_metrics['SELD'] - matched_metrics['SELD']),
                'greedy_plus15_rate': plus15_rate,
                'greedy_hold_rate': hold_rate,
                'greedy_action_entropy': histogram_entropy(np.bincount(action_ids, minlength=len(delta_actions_deg))),
                'greedy_switch_rate': switch_rate,
                'same_greedy_first_action_across_initial_yaws': int(counterfactual_summaries[file_id]['same_greedy_first_action_across_initial_yaws']),
                'same_greedy_first_three_prefix_across_initial_yaws': int(counterfactual_summaries[file_id]['same_greedy_first_three_prefix_across_initial_yaws']),
                'unique_greedy_first_actions_across_initial_yaws': int(counterfactual_summaries[file_id]['unique_greedy_first_actions']),
                'mean_prob_margin': float(np.mean(per_file_prob_margins[file_id])) if per_file_prob_margins[file_id] else 0.0,
                'mean_expected_same_state_divergence': float(np.mean([1.0 - r['top1_prob'] for r in greedy_rows if r['file_id'] == file_id])) if greedy_rows else 0.0,
                'realized_same_state_sample_diff_rate': float(np.mean(per_file_same_state_diff[file_id])) if per_file_same_state_diff[file_id] else 0.0,
                'shortcut_severity_proxy': severity,
            })

    return task_summary, flatness_rows, first_step_rows, file_rows


def main():
    parser = argparse.ArgumentParser(description='Task810/811 shortcut analysis without retraining')
    parser.add_argument('--teacher-task-id', default='612')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--sample-temperature', type=float, default=1.25)
    parser.add_argument('--analysis-steps', type=int, default=3)
    parser.add_argument('--output-root', default='results_l2/task810_811_shortcut_analysis')
    args = parser.parse_args()

    ensure_dir(args.output_root)
    score_obj = ComputeSELDResults(parameters.get_params(str(args.teacher_task_id)))

    overall = {
        'teacher_task_id': str(args.teacher_task_id),
        'analysis_steps': int(args.analysis_steps),
        'tasks': {},
    }
    all_flatness_rows = []
    all_first_step_rows = []
    all_file_rows = []
    for task_name, cfg in TASK_CONFIGS.items():
        task_summary, flatness_rows, first_step_rows, file_rows = analyze_task(task_name, cfg, args, score_obj)
        overall['tasks'][task_name] = task_summary
        all_flatness_rows.extend(flatness_rows)
        all_first_step_rows.extend(first_step_rows)
        all_file_rows.extend(file_rows)

    overall_path = os.path.join(args.output_root, 'overall_shortcut_summary.json')
    with open(overall_path, 'w', encoding='utf-8') as f:
        json.dump(overall, f, indent=2)

    first_step_fields = [
        'task', 'split', 'file_id', 'initial_yaw_deg',
        'greedy_first_action_deg', 'greedy_second_action_deg', 'greedy_third_action_deg',
        'greedy_first_2_prefix', 'greedy_first_3_prefix',
        'sampled_first_action_deg', 'sampled_second_action_deg', 'sampled_third_action_deg',
        'sampled_first_2_prefix', 'sampled_first_3_prefix',
        'greedy_prob_margin_mean_first3', 'sampled_prob_margin_mean_first3',
    ]
    write_csv(os.path.join(args.output_root, 'first_step_breakdown.csv'), all_first_step_rows, first_step_fields)

    flatness_fields = [
        'task', 'split', 'mode', 'file_id', 'initial_yaw_deg', 'step_idx', 'segment_idx',
        'current_yaw_before_deg', 'quant_prev_yaw_deg', 'yaw_distance_norm',
        'ambiguity', 'l3_conf',
        'chosen_action_idx',
        'chosen_action_deg', 'chosen_action_name',
        'greedy_action_idx',
        'greedy_action_deg', 'greedy_action_name',
        'top2_action_idx',
        'top2_action_deg', 'top2_action_name',
        'same_state_sampled_action_idx',
        'same_state_sampled_action_deg', 'same_state_greedy_sample_diff',
        'expected_greedy_sampled_diff',
        'top1_prob', 'top2_prob', 'prob_margin', 'logit_margin',
        'chosen_prob', 'max_prob', 'entropy',
    ]
    write_csv(os.path.join(args.output_root, 'flatness_breakdown.csv'), all_flatness_rows, flatness_fields)

    file_fields = [
        'task', 'split', 'file_id',
        'greedy_actual_seld', 'sampled_actual_seld', 'fixed_yaw0_actual_seld', 'matched_fixed_actual_seld',
        'greedy_delta_vs_fixed_yaw0', 'greedy_delta_vs_matched_fixed',
        'greedy_plus15_rate', 'greedy_hold_rate', 'greedy_action_entropy', 'greedy_switch_rate',
        'same_greedy_first_action_across_initial_yaws', 'same_greedy_first_three_prefix_across_initial_yaws',
        'unique_greedy_first_actions_across_initial_yaws',
        'mean_prob_margin', 'mean_expected_same_state_divergence', 'realized_same_state_sample_diff_rate',
        'shortcut_severity_proxy',
    ]
    write_csv(os.path.join(args.output_root, 'file_shortcut_breakdown.csv'), all_file_rows, file_fields)

    print(json.dumps({
        'overall_shortcut_summary': overall_path,
        'first_step_breakdown': os.path.join(args.output_root, 'first_step_breakdown.csv'),
        'flatness_breakdown': os.path.join(args.output_root, 'flatness_breakdown.csv'),
        'file_shortcut_breakdown': os.path.join(args.output_root, 'file_shortcut_breakdown.csv'),
        'flatness_rows': len(all_flatness_rows),
        'first_step_rows': len(all_first_step_rows),
        'file_rows': len(all_file_rows),
    }, indent=2))


if __name__ == '__main__':
    main()
