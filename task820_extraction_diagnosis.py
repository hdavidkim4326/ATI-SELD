#!/usr/bin/env python3
"""Extraction-only diagnosis for task820/task821/task821plus policies.

This script intentionally does not train or modify checkpoints. It keeps the
learned policy fixed and swaps only the action extraction rule at evaluation.
"""

import argparse
import csv
import hashlib
import importlib
import json
import math
import os
import tempfile
from contextlib import contextmanager

import numpy as np
import torch

from task702_analysis import compute_per_file_actual_seld, prepare_eval_workspace

EPS = 1e-8


POLICY_SPECS = {
    'task820': {
        'module': 'task820_pipeline',
        'checkpoint': 'results_l2/task820_rl/task820_smoke_t612/best.pt',
    },
    'task821': {
        'module': 'task821_pipeline',
        'checkpoint': 'results_l2/task821_rl/task821_smoke_t612/best.pt',
    },
    'task821plus': {
        'module': 'task821plus_pipeline',
        'checkpoint': 'results_l2/task821plus_rl/task821plus_smoke_t612/best.pt',
    },
}


DEFAULT_RULES = (
    'argmax',
    'sample_t0p5',
    'sample_t0p25',
    'margin_sample_tau0p01_t0p5',
    'margin_zero_tau0p01',
)


@contextmanager
def pushd(path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def ensure_dir(path):
    if path:
        os.makedirs(path, exist_ok=True)


def write_csv(path, rows):
    rows = list(rows)
    ensure_dir(os.path.dirname(path))
    keys = []
    seen = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                keys.append(key)
                seen.add(key)
    if not keys:
        keys = ['empty']
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def read_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def extract_seld_scalar(summary_obj):
    if not summary_obj:
        return None
    if 'induced_seld' in summary_obj:
        val = summary_obj['induced_seld']
        if isinstance(val, dict):
            return None if 'SELD' not in val else float(val['SELD'])
        return float(val)
    if 'SELD' in summary_obj:
        return float(summary_obj['SELD'])
    return None


def softmax_np(logits, temperature=1.0):
    logits = np.asarray(logits, dtype=np.float64) / max(float(temperature), EPS)
    logits = logits - float(np.max(logits))
    probs = np.exp(logits)
    probs = probs / np.clip(float(np.sum(probs)), EPS, None)
    return probs.astype(np.float64, copy=False)


def parse_rule(rule_name):
    name = str(rule_name).strip()
    if name == 'argmax':
        return {'kind': 'argmax', 'name': name}
    if name.startswith('sample_t'):
        temp = float(name.split('sample_t', 1)[1].replace('p', '.'))
        return {'kind': 'sample', 'name': name, 'temperature': temp}
    if name.startswith('margin_sample_tau') and '_t' in name:
        tail = name.split('margin_sample_tau', 1)[1]
        tau_txt, temp_txt = tail.split('_t', 1)
        return {
            'kind': 'margin_sample',
            'name': name,
            'tau': float(tau_txt.replace('p', '.')),
            'temperature': float(temp_txt.replace('p', '.')),
        }
    if name.startswith('margin_zero_tau'):
        tau_txt = name.split('margin_zero_tau', 1)[1]
        return {
            'kind': 'margin_zero',
            'name': name,
            'tau': float(tau_txt.replace('p', '.')),
        }
    raise ValueError(f'Unsupported extraction rule: {rule_name}')


def stable_rng(seed, *parts):
    key = ':'.join(str(p) for p in (seed,) + parts)
    return np.random.default_rng(int(hashlib.md5(key.encode('utf-8')).hexdigest()[:8], 16))


def select_action(logits_np, rule, rng, zero_idx):
    probs = softmax_np(logits_np, temperature=1.0)
    order = np.argsort(probs)[::-1]
    top1 = int(order[0])
    top2 = int(order[1]) if len(order) > 1 else top1
    margin = float(probs[top1] - probs[top2])
    fallback_used = False
    sample_probs = None

    if rule['kind'] == 'argmax':
        action_idx = top1
    elif rule['kind'] == 'sample':
        sample_probs = softmax_np(logits_np, temperature=rule['temperature'])
        action_idx = int(rng.choice(len(probs), p=sample_probs))
    elif rule['kind'] == 'margin_sample':
        if margin > float(rule['tau']):
            action_idx = top1
        else:
            fallback_used = True
            sample_probs = softmax_np(logits_np, temperature=rule['temperature'])
            action_idx = int(rng.choice(len(probs), p=sample_probs))
    elif rule['kind'] == 'margin_zero':
        if margin > float(rule['tau']):
            action_idx = top1
        else:
            fallback_used = True
            action_idx = int(zero_idx)
    else:
        raise ValueError(rule['kind'])

    return action_idx, probs, margin, fallback_used, sample_probs


def set_active_reward_env(module, reward_env):
    if hasattr(module, 'TASK821_ACTIVE_REWARD_ENV'):
        module.TASK821_ACTIVE_REWARD_ENV = reward_env
    if hasattr(module, 'TASK821PLUS_ACTIVE_REWARD_ENV'):
        module.TASK821PLUS_ACTIVE_REWARD_ENV = reward_env


def normalize_file_id(path_or_id):
    return os.path.splitext(os.path.basename(str(path_or_id)))[0]


def rollout_full_file_extraction(
    module,
    model,
    file_payload,
    file_id,
    delta_actions_deg,
    initial_yaw_deg,
    rule,
    device='cpu',
    seed=7,
    split_name='eval',
    max_segments=None,
):
    zero_idx = int(np.argmin(np.abs(np.asarray(delta_actions_deg, dtype=np.float32))))
    current_yaw = math.radians(float(initial_yaw_deg))
    prev_action_idx = zero_idx
    action_ids = []
    yaw_schedule = []
    fallback_count = 0
    entropy_vals = []
    prob_margin_vals = []
    logit_margin_vals = []
    chosen_prob_vals = []
    max_prob_vals = []
    sample_chosen_prob_vals = []
    rng = stable_rng(seed, split_name, file_id, initial_yaw_deg, rule['name'])

    nseg_total = int(np.asarray(file_payload['segment_idx']).shape[0])
    if max_segments is not None:
        nseg_total = min(nseg_total, int(max_segments))

    for seg_idx in range(nseg_total):
        state_np, _ = module.build_state_vector(
            file_payload, int(seg_idx), current_yaw, prev_action_idx, delta_actions_deg
        )
        state = torch.from_numpy(state_np).unsqueeze(0).to(device)
        with torch.no_grad():
            logits, _ = model(state)
        logits_np = logits.detach().cpu().numpy()[0].astype(np.float32, copy=False)
        action_idx, probs_state, margin, fallback_used, sample_probs = select_action(
            logits_np, rule, rng, zero_idx
        )
        order = np.argsort(probs_state)[::-1]
        top1 = int(order[0])
        top2 = int(order[1]) if probs_state.shape[0] > 1 else int(order[0])
        fallback_count += int(fallback_used)
        entropy_vals.append(float(-(probs_state * np.log(np.clip(probs_state, EPS, None))).sum()))
        prob_margin_vals.append(float(margin))
        logit_margin_vals.append(float(logits_np[top1] - logits_np[top2]))
        chosen_prob_vals.append(float(probs_state[action_idx]))
        max_prob_vals.append(float(probs_state[top1]))
        if sample_probs is not None:
            sample_chosen_prob_vals.append(float(sample_probs[action_idx]))

        current_yaw = module.clip_angle_rad_to_range(
            current_yaw + math.radians(float(delta_actions_deg[action_idx])), -90.0, 90.0
        )
        action_ids.append(int(action_idx))
        yaw_schedule.append(float(current_yaw))
        prev_action_idx = int(action_idx)

    stats = module.rollout_stats_from_action_ids(action_ids, yaw_schedule, delta_actions_deg)
    stats['state_policy_entropy'] = float(np.mean(entropy_vals)) if entropy_vals else 0.0
    stats['prob_margin_summary'] = module.summarize_scalar_list(prob_margin_vals)
    stats['logit_margin_summary'] = module.summarize_scalar_list(logit_margin_vals)
    stats['chosen_prob_summary'] = module.summarize_scalar_list(chosen_prob_vals)
    stats['max_prob_summary'] = module.summarize_scalar_list(max_prob_vals)
    stats['sample_chosen_prob_summary'] = module.summarize_scalar_list(sample_chosen_prob_vals)
    stats['fallback_rate'] = float(fallback_count) / float(max(len(action_ids), 1))
    stats['first_action_id'] = None if not action_ids else int(action_ids[0])
    stats['second_action_id'] = None if len(action_ids) < 2 else int(action_ids[1])
    stats['third_action_id'] = None if len(action_ids) < 3 else int(action_ids[2])
    stats['first_two_prefix'] = module.prefix_token(action_ids, delta_actions_deg, 2)
    stats['first_three_prefix'] = module.prefix_token(action_ids, delta_actions_deg, 3)
    return action_ids, np.asarray(yaw_schedule, dtype=np.float32), stats


def write_extraction_rollout_csv(
    module,
    sim_payload,
    file_ids,
    model,
    delta_actions_deg,
    rollout_dir,
    initial_yaw_choices_deg,
    rule,
    device='cpu',
    seed=7,
    split_name='eval',
):
    ensure_dir(rollout_dir)
    meta = sim_payload['meta']
    overall_action_ids = []
    overall_yaw = []
    entropy_vals = []
    prob_margin_vals = []
    logit_margin_vals = []
    chosen_prob_vals = []
    max_prob_vals = []
    sample_chosen_prob_vals = []
    fallback_rates = []
    first_action_hist = np.zeros((len(delta_actions_deg),), dtype=np.int64)
    second_action_hist = np.zeros((len(delta_actions_deg),), dtype=np.int64)
    third_action_hist = np.zeros((len(delta_actions_deg),), dtype=np.int64)
    first_two_prefix_counts = {}
    first_three_prefix_counts = {}
    per_file = {}
    init_breakdown = {
        str(module.normalize_initial_yaw_deg(v)): {
            'file_count': 0,
            'action_histogram': np.zeros((len(delta_actions_deg),), dtype=np.int64),
            'first_action_histogram': np.zeros((len(delta_actions_deg),), dtype=np.int64),
            'second_action_histogram': np.zeros((len(delta_actions_deg),), dtype=np.int64),
            'third_action_histogram': np.zeros((len(delta_actions_deg),), dtype=np.int64),
            'first_two_prefix_counts': {},
            'first_three_prefix_counts': {},
            'prob_margin_vals': [],
            'logit_margin_vals': [],
            'chosen_prob_vals': [],
            'max_prob_vals': [],
            'fallback_rates': [],
        }
        for v in initial_yaw_choices_deg
    }

    for file_id in file_ids:
        file_payload = sim_payload['files'][file_id]
        # Keep the randomized-start assignment fixed across extraction rules.
        # This makes the comparison "same policy, same starts, extraction only".
        initial_yaw_deg = module.deterministic_initial_yaw_deg(
            file_id, seed, initial_yaw_choices_deg, split_name=f'greedy_{split_name}'
        )
        action_ids, yaw_schedule, stats = rollout_full_file_extraction(
            module,
            model,
            file_payload,
            file_id,
            delta_actions_deg,
            initial_yaw_deg,
            rule,
            device=device,
            seed=seed,
            split_name=split_name,
        )
        entropy_vals.append(float(stats['state_policy_entropy']))
        prob_margin_vals.append(float(stats['prob_margin_summary']['mean']))
        logit_margin_vals.append(float(stats['logit_margin_summary']['mean']))
        chosen_prob_vals.append(float(stats['chosen_prob_summary']['mean']))
        max_prob_vals.append(float(stats['max_prob_summary']['mean']))
        sample_chosen_prob_vals.append(float(stats['sample_chosen_prob_summary']['mean']))
        fallback_rates.append(float(stats['fallback_rate']))
        overall_action_ids.extend(action_ids)
        overall_yaw.extend(yaw_schedule.tolist())

        init_key = str(module.normalize_initial_yaw_deg(initial_yaw_deg))
        init_rec = init_breakdown[init_key]
        init_rec['file_count'] += 1
        init_rec['action_histogram'] += np.asarray(stats['action_histogram'], dtype=np.int64)
        if stats['first_action_id'] is not None:
            first_action_hist[int(stats['first_action_id'])] += 1
            init_rec['first_action_histogram'][int(stats['first_action_id'])] += 1
        if stats['second_action_id'] is not None:
            second_action_hist[int(stats['second_action_id'])] += 1
            init_rec['second_action_histogram'][int(stats['second_action_id'])] += 1
        if stats['third_action_id'] is not None:
            third_action_hist[int(stats['third_action_id'])] += 1
            init_rec['third_action_histogram'][int(stats['third_action_id'])] += 1
        first_two_prefix_counts[stats['first_two_prefix']] = int(first_two_prefix_counts.get(stats['first_two_prefix'], 0)) + 1
        first_three_prefix_counts[stats['first_three_prefix']] = int(first_three_prefix_counts.get(stats['first_three_prefix'], 0)) + 1
        init_rec['first_two_prefix_counts'][stats['first_two_prefix']] = int(init_rec['first_two_prefix_counts'].get(stats['first_two_prefix'], 0)) + 1
        init_rec['first_three_prefix_counts'][stats['first_three_prefix']] = int(init_rec['first_three_prefix_counts'].get(stats['first_three_prefix'], 0)) + 1
        init_rec['prob_margin_vals'].append(float(stats['prob_margin_summary']['mean']))
        init_rec['logit_margin_vals'].append(float(stats['logit_margin_summary']['mean']))
        init_rec['chosen_prob_vals'].append(float(stats['chosen_prob_summary']['mean']))
        init_rec['max_prob_vals'].append(float(stats['max_prob_summary']['mean']))
        init_rec['fallback_rates'].append(float(stats['fallback_rate']))

        csv_path = os.path.join(rollout_dir, f'{file_id}.csv')
        with open(csv_path, 'w', encoding='utf-8', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                'file_id', 'segment_idx', 'start_label_frame', 'start_time_s', 'duration_frames',
                'yaw_rad', 'yaw_deg', 'yaw_bin', 'oracle_mode', 'oracle_update_frames',
                'oracle_slew_deg_per_sec',
            ])
            for local_idx, seg_idx in enumerate(np.asarray(file_payload['segment_idx'], dtype=np.int64).tolist()):
                yaw_val = float(yaw_schedule[local_idx])
                writer.writerow([
                    file_id,
                    int(seg_idx),
                    int(file_payload['start_label_frame'][local_idx]),
                    f'{float(file_payload["start_time_s"][local_idx]):.3f}',
                    int(file_payload['duration_frames'][local_idx]),
                    f'{yaw_val:.6f}',
                    f'{float(math.degrees(yaw_val)):.3f}',
                    int(module.yaw_deg_to_bin(math.degrees(yaw_val), meta['bin_step_deg'], meta['nb_bins'])),
                    f'extract_{rule["name"]}',
                    int(meta['update_frames']),
                    0.0,
                ])
        per_file[file_id] = {
            **stats,
            'initial_yaw_deg': float(initial_yaw_deg),
            'plus15_ratio': float(np.mean(np.asarray(action_ids, dtype=np.int64) == (len(delta_actions_deg) - 1))) if action_ids else 0.0,
        }

    stats = module.rollout_stats_from_action_ids(overall_action_ids, overall_yaw, delta_actions_deg)
    stats['state_policy_entropy'] = float(np.mean(entropy_vals)) if entropy_vals else 0.0
    stats['prob_margin_summary'] = module.summarize_scalar_list(prob_margin_vals)
    stats['logit_margin_summary'] = module.summarize_scalar_list(logit_margin_vals)
    stats['chosen_prob_summary'] = module.summarize_scalar_list(chosen_prob_vals)
    stats['max_prob_summary'] = module.summarize_scalar_list(max_prob_vals)
    stats['sample_chosen_prob_summary'] = module.summarize_scalar_list(sample_chosen_prob_vals)
    stats['fallback_rate'] = float(np.mean(fallback_rates)) if fallback_rates else 0.0
    stats['first_action_histogram'] = first_action_hist.astype(int).tolist()
    stats['second_action_histogram'] = second_action_hist.astype(int).tolist()
    stats['third_action_histogram'] = third_action_hist.astype(int).tolist()
    stats['first_two_prefix_histogram'] = dict(sorted(first_two_prefix_counts.items()))
    stats['first_three_prefix_histogram'] = dict(sorted(first_three_prefix_counts.items()))
    stats['initial_yaw_breakdown'] = {
        key: {
            'file_count': int(rec['file_count']),
            'action_histogram': rec['action_histogram'].astype(int).tolist(),
            'action_entropy': module.histogram_entropy(rec['action_histogram']),
            'first_action_histogram': rec['first_action_histogram'].astype(int).tolist(),
            'second_action_histogram': rec['second_action_histogram'].astype(int).tolist(),
            'third_action_histogram': rec['third_action_histogram'].astype(int).tolist(),
            'first_two_prefix_histogram': dict(sorted(rec['first_two_prefix_counts'].items())),
            'first_three_prefix_histogram': dict(sorted(rec['first_three_prefix_counts'].items())),
            'prob_margin_summary': module.summarize_scalar_list(rec['prob_margin_vals']),
            'logit_margin_summary': module.summarize_scalar_list(rec['logit_margin_vals']),
            'chosen_prob_summary': module.summarize_scalar_list(rec['chosen_prob_vals']),
            'max_prob_summary': module.summarize_scalar_list(rec['max_prob_vals']),
            'fallback_rate': float(np.mean(rec['fallback_rates'])) if rec['fallback_rates'] else 0.0,
        }
        for key, rec in init_breakdown.items()
    }
    stats['per_file'] = per_file
    return stats


def schedule_hash(rollout_dir):
    h = hashlib.sha256()
    for name in sorted(os.listdir(rollout_dir)):
        if not name.endswith('.csv'):
            continue
        h.update(name.encode('utf-8'))
        with open(os.path.join(rollout_dir, name), 'rb') as f:
            while True:
                chunk = f.read(1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
    return h.hexdigest()


def analyze_counterfactuals(module, sim_payload, file_ids, model, delta_actions_deg, initial_yaw_choices_deg, rule, device, seed, split_name, analysis_steps=3):
    per_yaw = {}
    file_first_actions = {}
    file_prefixes = {}
    for yaw_deg in initial_yaw_choices_deg:
        yaw_key = str(module.normalize_initial_yaw_deg(yaw_deg))
        first_hist = np.zeros((len(delta_actions_deg),), dtype=np.int64)
        second_hist = np.zeros((len(delta_actions_deg),), dtype=np.int64)
        third_hist = np.zeros((len(delta_actions_deg),), dtype=np.int64)
        first_two_counts = {}
        first_three_counts = {}
        prob_margin_vals = []
        logit_margin_vals = []
        chosen_prob_vals = []
        max_prob_vals = []
        fallback_rates = []
        for file_id in file_ids:
            file_payload = sim_payload['files'][file_id]
            _, _, stats = rollout_full_file_extraction(
                module,
                model,
                file_payload,
                file_id,
                delta_actions_deg,
                initial_yaw_deg=yaw_deg,
                rule=rule,
                device=device,
                seed=seed,
                split_name=f'{split_name}_counterfactual',
                max_segments=analysis_steps,
            )
            if stats['first_action_id'] is not None:
                first_hist[int(stats['first_action_id'])] += 1
                file_first_actions.setdefault(file_id, []).append(int(stats['first_action_id']))
            if stats['second_action_id'] is not None:
                second_hist[int(stats['second_action_id'])] += 1
            if stats['third_action_id'] is not None:
                third_hist[int(stats['third_action_id'])] += 1
            first_two_counts[stats['first_two_prefix']] = int(first_two_counts.get(stats['first_two_prefix'], 0)) + 1
            first_three_counts[stats['first_three_prefix']] = int(first_three_counts.get(stats['first_three_prefix'], 0)) + 1
            file_prefixes.setdefault(file_id, []).append(stats['first_three_prefix'])
            prob_margin_vals.append(float(stats['prob_margin_summary']['mean']))
            logit_margin_vals.append(float(stats['logit_margin_summary']['mean']))
            chosen_prob_vals.append(float(stats['chosen_prob_summary']['mean']))
            max_prob_vals.append(float(stats['max_prob_summary']['mean']))
            fallback_rates.append(float(stats['fallback_rate']))
        per_yaw[yaw_key] = {
            'file_count': int(len(file_ids)),
            'first_action_histogram': first_hist.astype(int).tolist(),
            'second_action_histogram': second_hist.astype(int).tolist(),
            'third_action_histogram': third_hist.astype(int).tolist(),
            'first_two_prefix_histogram': dict(sorted(first_two_counts.items())),
            'first_three_prefix_histogram': dict(sorted(first_three_counts.items())),
            'prob_margin_summary': module.summarize_scalar_list(prob_margin_vals),
            'logit_margin_summary': module.summarize_scalar_list(logit_margin_vals),
            'chosen_prob_summary': module.summarize_scalar_list(chosen_prob_vals),
            'max_prob_summary': module.summarize_scalar_list(max_prob_vals),
            'fallback_rate': float(np.mean(fallback_rates)) if fallback_rates else 0.0,
        }
    unique_first_counts = [len(set(v)) for v in file_first_actions.values()]
    same_first_rate = float(np.mean([len(set(v)) == 1 for v in file_first_actions.values()])) if file_first_actions else 0.0
    same_prefix_rate = float(np.mean([len(set(v)) == 1 for v in file_prefixes.values()])) if file_prefixes else 0.0
    return {
        'analysis_steps': int(analysis_steps),
        'per_initial_yaw': per_yaw,
        'cross_yaw_state_dependence': {
            'files_evaluated': int(len(file_ids)),
            'mean_unique_first_actions_per_file': float(np.mean(unique_first_counts)) if unique_first_counts else 0.0,
            'same_first_action_across_all_initial_yaws_rate': same_first_rate,
            'same_first_three_prefix_across_all_initial_yaws_rate': same_prefix_rate,
        },
    }


def score_induced_dir(induced_dir, teacher_task_id, workspace):
    from cls_compute_seld_results import ComputeSELDResults
    import parameters

    with pushd(workspace):
        params = parameters.get_params(str(teacher_task_id))
        score_obj = ComputeSELDResults(params)
        csv_names = [name for name in sorted(os.listdir(induced_dir)) if name.endswith('.csv')]
        with tempfile.TemporaryDirectory(prefix='seld_csv_only_') as tmpdir:
            for name in csv_names:
                os.symlink(os.path.join(induced_dir, name), os.path.join(tmpdir, name))
            ER, F, LE, DistE, RelDistE, LR, seld_scr, _ = score_obj.get_SELD_Results(tmpdir)
    return {
        'SELD': float(seld_scr),
        'ER': float(ER),
        'F_score': float(F),
        'AngularError': float(LE),
        'DistanceError': float(DistE),
        'RelativeDistanceError': float(RelDistE),
        'LR': float(LR),
    }


def fixed_ref_for_split(split_name, workspace, teacher_task_id):
    fixed_dir = os.path.abspath(f'policy_eval/task820_rlonly_task820_smoke_t612/{split_name}/fixed_yaw0_induced')
    if not os.path.isdir(fixed_dir):
        return None, {}
    overall = score_induced_dir(fixed_dir, teacher_task_id, workspace)
    per_file = {row['file_id']: row for row in compute_per_file_actual_seld(fixed_dir, teacher_task_id, workspace)}
    return overall, per_file


def task640_ref_for_split(defaults, workspace, teacher_task_id):
    ref_path = defaults.get('task640v2_ref')
    if not ref_path or not os.path.isfile(ref_path):
        return None, {}
    ref = read_json(ref_path)
    seld = extract_seld_scalar(ref)
    induced_dir = None
    best_key = ref.get('best_switch_cost_by_induced_seld')
    switch_results = ref.get('switch_cost_results') or {}
    if best_key in switch_results:
        induced_dir = switch_results[best_key].get('induced_seld', {}).get('output_dir')
    if not induced_dir and ref.get('induced_seld', {}).get('output_dir'):
        induced_dir = ref['induced_seld']['output_dir']
    per_file = {}
    if induced_dir and os.path.isdir(induced_dir):
        per_file = {row['file_id']: row for row in compute_per_file_actual_seld(os.path.abspath(induced_dir), teacher_task_id, workspace)}
    return seld, per_file


def task702_ref_for_split(defaults):
    ref_path = defaults.get('task702_ref')
    if not ref_path or not os.path.isfile(ref_path):
        return None
    return extract_seld_scalar(read_json(ref_path))


def main():
    parser = argparse.ArgumentParser(description='Extraction-only diagnosis for task820 family policies')
    parser.add_argument('--teacher-task-id', default='612')
    parser.add_argument('--evaluator-job-id', default='oracle612')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--output-root', default='results_l2/task820_extraction_diagnosis')
    parser.add_argument('--policies', default='task820,task821,task821plus')
    parser.add_argument('--rules', default=','.join(DEFAULT_RULES))
    parser.add_argument('--splits', default='smoke,smallval')
    parser.add_argument('--initial-yaw-choices-deg', default='-30,0,30')
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--analysis-steps', type=int, default=3)
    args = parser.parse_args()

    repo_root = os.path.abspath(os.getcwd())
    output_root = os.path.abspath(args.output_root)
    ensure_dir(output_root)
    workspace = prepare_eval_workspace(repo_root, output_root)
    policies = [x.strip() for x in args.policies.split(',') if x.strip()]
    rules = [parse_rule(x.strip()) for x in args.rules.split(',') if x.strip()]
    splits = [x.strip() for x in args.splits.split(',') if x.strip()]
    initial_yaw_choices_deg = tuple(float(x) for x in args.initial_yaw_choices_deg.split(',') if x.strip())

    comparison_rows = []
    shortcut_rows = []
    file_delta_rows = []
    nested = {}
    eval_cache = {}

    for policy_name in policies:
        spec = POLICY_SPECS[policy_name]
        module = importlib.import_module(spec['module'])
        device = module.pick_device(args.device)
        checkpoint_path = os.path.abspath(spec['checkpoint'])
        ckpt, model = module.load_policy(checkpoint_path, device=device)
        delta_actions_deg = tuple(float(x) for x in ckpt['delta_actions_deg'])
        policy_initial_yaws = tuple(float(x) for x in ckpt.get('initial_yaw_choices_deg', initial_yaw_choices_deg))
        nested.setdefault(policy_name, {'checkpoint_path': checkpoint_path, 'splits': {}})

        for split_name in splits:
            defaults = module.default_paths(split_name, args.teacher_task_id)
            sim_payload = module.load_simulator(os.path.abspath(defaults['simulator_path']))
            file_ids = list(sim_payload.get('val_file_ids', []))
            if policy_name == 'task820':
                reward_env = None
            else:
                reward_env = module.DenseSeldReward(
                    teacher_task_id=args.teacher_task_id,
                    evaluator_job_id=args.evaluator_job_id,
                    device=args.device,
                )
            set_active_reward_env(module, reward_env)

            fixed_ref, fixed_file = fixed_ref_for_split(split_name, workspace, args.teacher_task_id)
            task640_seld, task640_file = task640_ref_for_split(defaults, workspace, args.teacher_task_id)
            task702_seld = task702_ref_for_split(defaults)
            nested[policy_name]['splits'].setdefault(split_name, {})

            for rule in rules:
                combo_root = os.path.join(output_root, policy_name, split_name, rule['name'])
                rollout_dir = os.path.join(combo_root, 'rollouts')
                induced_dir = os.path.join(combo_root, 'induced')
                feat_cache_root = os.path.join(output_root, '_feat_label_cache', f'{policy_name}_{split_name}_{rule["name"]}')

                rollout_stats = write_extraction_rollout_csv(
                    module,
                    sim_payload,
                    file_ids,
                    model,
                    delta_actions_deg,
                    rollout_dir,
                    policy_initial_yaws,
                    rule,
                    device=device,
                    seed=args.seed,
                    split_name=split_name,
                )
                shash = schedule_hash(rollout_dir)
                cache_key = (split_name, shash)
                if cache_key in eval_cache:
                    induced = eval_cache[cache_key]['induced']
                    per_file_actual = eval_cache[cache_key]['per_file_actual']
                    induced_cached_from = eval_cache[cache_key]['combo']
                    reused_induced = True
                else:
                    with pushd(workspace):
                        induced = module.evaluate_induced_seld_local(
                            rollout_dir=os.path.abspath(rollout_dir),
                            evaluator_task_id=args.teacher_task_id,
                            evaluator_job_id=args.evaluator_job_id,
                            device=device,
                            subset_file_ids=file_ids,
                            subset_tag=defaults['subset_name'],
                            oracle_suffix_tag=f'extract_{policy_name}_{split_name}_{rule["name"]}',
                            induced_output_dir=os.path.abspath(induced_dir),
                            feat_label_root=os.path.abspath(feat_cache_root),
                        )
                    per_file_actual = {
                        row['file_id']: row
                        for row in compute_per_file_actual_seld(os.path.abspath(induced_dir), args.teacher_task_id, workspace)
                    }
                    eval_cache[cache_key] = {
                        'induced': induced,
                        'per_file_actual': per_file_actual,
                        'combo': f'{policy_name}/{split_name}/{rule["name"]}',
                    }
                    induced_cached_from = None
                    reused_induced = False

                shortcut = analyze_counterfactuals(
                    module,
                    sim_payload,
                    file_ids,
                    model,
                    delta_actions_deg,
                    policy_initial_yaws,
                    rule,
                    device=device,
                    seed=args.seed,
                    split_name=split_name,
                    analysis_steps=args.analysis_steps,
                )
                cross = shortcut['cross_yaw_state_dependence']
                plus_idx = int(np.argmax(np.asarray(delta_actions_deg, dtype=np.float32)))
                action_hist = np.asarray(rollout_stats['action_histogram'], dtype=np.float64)
                plus15_ratio = float(action_hist[plus_idx] / np.clip(action_hist.sum(), 1.0, None))
                row = {
                    'policy': policy_name,
                    'extraction_rule': rule['name'],
                    'split': split_name,
                    'SELD': float(induced['SELD']),
                    'gap_vs_fixed_yaw0': None if not fixed_ref else float(induced['SELD'] - fixed_ref['SELD']),
                    'gap_vs_task640': None if task640_seld is None else float(induced['SELD'] - task640_seld),
                    'gap_vs_task702': None if task702_seld is None else float(induced['SELD'] - task702_seld),
                    'fixed_yaw0_seld': None if not fixed_ref else float(fixed_ref['SELD']),
                    'task640_seld': task640_seld,
                    'task702_seld': task702_seld,
                    'action_histogram': json.dumps(rollout_stats['action_histogram']),
                    'plus15_ratio': plus15_ratio,
                    'hold_ratio': float(rollout_stats['hold_ratio']),
                    'override_rate': float(rollout_stats['override_rate']),
                    'switch_rate': float(rollout_stats['switch_rate']),
                    'action_entropy': float(module.histogram_entropy(rollout_stats['action_histogram'])),
                    'state_policy_entropy': float(rollout_stats['state_policy_entropy']),
                    'prob_margin_mean': float(rollout_stats['prob_margin_summary']['mean']),
                    'logit_margin_mean': float(rollout_stats['logit_margin_summary']['mean']),
                    'chosen_prob_mean': float(rollout_stats['chosen_prob_summary']['mean']),
                    'max_prob_mean': float(rollout_stats['max_prob_summary']['mean']),
                    'fallback_rate': float(rollout_stats.get('fallback_rate', 0.0)),
                    'same_first_action_across_init_yaws_rate': float(cross['same_first_action_across_all_initial_yaws_rate']),
                    'same_first_three_prefix_across_init_yaws_rate': float(cross['same_first_three_prefix_across_all_initial_yaws_rate']),
                    'mean_unique_first_actions_per_file': float(cross['mean_unique_first_actions_per_file']),
                    'schedule_hash': shash,
                    'reused_induced': reused_induced,
                    'induced_cached_from': induced_cached_from,
                    'checkpoint_path': checkpoint_path,
                }
                comparison_rows.append(row)
                nested[policy_name]['splits'][split_name][rule['name']] = {
                    'overall': row,
                    'rollout_stats': rollout_stats,
                    'shortcut_analysis': shortcut,
                    'induced': induced,
                }
                for yaw_key, yaw_rec in shortcut['per_initial_yaw'].items():
                    shortcut_rows.append({
                        'policy': policy_name,
                        'extraction_rule': rule['name'],
                        'split': split_name,
                        'initial_yaw': yaw_key,
                        'first_action_histogram': json.dumps(yaw_rec['first_action_histogram']),
                        'second_action_histogram': json.dumps(yaw_rec['second_action_histogram']),
                        'third_action_histogram': json.dumps(yaw_rec['third_action_histogram']),
                        'first_two_prefix_histogram': json.dumps(yaw_rec['first_two_prefix_histogram'], sort_keys=True),
                        'first_three_prefix_histogram': json.dumps(yaw_rec['first_three_prefix_histogram'], sort_keys=True),
                        'prob_margin_mean': float(yaw_rec['prob_margin_summary']['mean']),
                        'chosen_prob_mean': float(yaw_rec['chosen_prob_summary']['mean']),
                        'fallback_rate': float(yaw_rec['fallback_rate']),
                        'same_first_action_across_init_yaws_rate': float(cross['same_first_action_across_all_initial_yaws_rate']),
                        'same_first_three_prefix_across_init_yaws_rate': float(cross['same_first_three_prefix_across_all_initial_yaws_rate']),
                        'mean_unique_first_actions_per_file': float(cross['mean_unique_first_actions_per_file']),
                    })
                for file_id in file_ids:
                    fid = normalize_file_id(file_id)
                    actual = per_file_actual.get(fid)
                    if not actual:
                        continue
                    fixed = fixed_file.get(fid, {})
                    task640 = task640_file.get(fid, {})
                    pf = rollout_stats['per_file'].get(file_id, {})
                    file_delta_rows.append({
                        'policy': policy_name,
                        'extraction_rule': rule['name'],
                        'split': split_name,
                        'file': fid,
                        'actual_seld': float(actual['SELD']),
                        'delta_vs_fixed_yaw0': None if not fixed else float(actual['SELD'] - fixed['SELD']),
                        'delta_vs_task640': None if not task640 else float(actual['SELD'] - task640['SELD']),
                        'fixed_yaw0_seld': None if not fixed else float(fixed['SELD']),
                        'task640_seld': None if not task640 else float(task640['SELD']),
                        'action_histogram': json.dumps(pf.get('action_histogram')),
                        'plus15_ratio': float(pf.get('plus15_ratio', 0.0)),
                        'hold_ratio': float(pf.get('hold_ratio', 0.0)),
                        'override_rate': float(pf.get('override_rate', 0.0)),
                        'switch_rate': float(pf.get('switch_rate', 0.0)),
                        'first_action_id': pf.get('first_action_id'),
                        'first_two_prefix': pf.get('first_two_prefix'),
                        'first_three_prefix': pf.get('first_three_prefix'),
                        'initial_yaw_deg': pf.get('initial_yaw_deg'),
                    })

                print(json.dumps({
                    'policy': policy_name,
                    'split': split_name,
                    'rule': rule['name'],
                    'SELD': float(induced['SELD']),
                    'plus15_ratio': plus15_ratio,
                    'same_first_rate': float(cross['same_first_action_across_all_initial_yaws_rate']),
                    'cached': reused_induced,
                }, ensure_ascii=False))

    write_csv(os.path.join(output_root, 'extraction_rule_comparison.csv'), comparison_rows)
    write_csv(os.path.join(output_root, 'extraction_shortcut_breakdown.csv'), shortcut_rows)
    write_csv(os.path.join(output_root, 'extraction_file_delta.csv'), file_delta_rows)

    summary = {
        'task': 'task820_family_extraction_diagnosis',
        'no_training': True,
        'changed_only': 'evaluation_action_extraction_rule',
        'policies': policies,
        'rules': [r['name'] for r in rules],
        'splits': splits,
        'comparison_csv': os.path.join(output_root, 'extraction_rule_comparison.csv'),
        'shortcut_csv': os.path.join(output_root, 'extraction_shortcut_breakdown.csv'),
        'file_delta_csv': os.path.join(output_root, 'extraction_file_delta.csv'),
        'comparison_rows': comparison_rows,
        'nested': nested,
    }
    with open(os.path.join(output_root, 'extraction_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({'output_root': output_root, 'rows': len(comparison_rows)}, indent=2))


if __name__ == '__main__':
    main()
