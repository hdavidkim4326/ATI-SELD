#!/usr/bin/env python3
import argparse
import csv
import json
import math
import os
from contextlib import contextmanager
from collections import Counter, defaultdict

import numpy as np
import torch

import parameters
from cls_compute_seld_results import ComputeSELDResults
from task63_policy import ensure_dir
from task640_model import RolloutResult, action_meta_from_dataset, apply_absolute_action, summarize_rollouts
from task650_pipeline import evaluate_rollout_bundle
from task700_pipeline import softmax_np
from task702_pipeline import (
    ACTION_COUNT,
    CLASS_GOOD,
    ActionValueClassifier,
    make_pair_features,
    selector_choose_action,
)

EPS = 1e-8
ACTION_FAMILY = {
    'hold': 'center',
    'yaw_m90': 'left',
    'yaw_m60': 'left',
    'yaw_m30': 'left',
    'yaw_0': 'center',
    'yaw_p30': 'right',
    'yaw_p60': 'right',
    'yaw_p90': 'right',
}


def safe_div(num, den):
    den = float(den)
    if den == 0.0:
        return 0.0
    return float(num) / den


def entropy_from_hist(hist):
    arr = np.asarray(hist, dtype=np.float64)
    arr = arr / np.clip(arr.sum(), EPS, None)
    return float(-(arr * np.log2(arr + EPS)).sum())


def write_csv(path, rows, fieldnames=None):
    ensure_dir(os.path.dirname(path))
    rows = list(rows)
    if fieldnames is None:
        keys = set()
        for row in rows:
            keys.update(row.keys())
        fieldnames = list(sorted(keys))
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def load_json(path):
    with open(path, 'r') as f:
        return json.load(f)


def load_model(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location='cpu')
    model = ActionValueClassifier(ckpt['input_dim'], ckpt['hidden_dim'])
    model.load_state_dict(ckpt['model_state'])
    model.to(device)
    model.eval()
    feat_mean = np.asarray(ckpt['feature_mean'], dtype=np.float32)
    feat_std = np.asarray(ckpt['feature_std'], dtype=np.float32)
    return model, feat_mean, feat_std, ckpt


@contextmanager
def pushd(path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def ensure_symlink(src, dst):
    if os.path.islink(dst) or os.path.exists(dst):
        return
    os.symlink(src, dst)


def prepare_eval_workspace(repo_root, output_root):
    ws_root = os.path.join(output_root, 'eval_workspace')
    dataset_src = '/home/datasets/DCASE2024_SELD_dataset'
    dataset_root = os.path.join(ws_root, 'DCASE2024_SELD_dataset')
    run_root = os.path.join(ws_root, 'run')
    ensure_dir(dataset_root)
    ensure_dir(run_root)
    for name in ['foa_dev', 'metadata_dev', 'mic_dev']:
        ensure_symlink(os.path.join(dataset_src, name), os.path.join(dataset_root, name))
    local_feat_root = os.path.join(dataset_root, 'seld_feat_label')
    ensure_dir(local_feat_root)
    for name in os.listdir(os.path.join(dataset_src, 'seld_feat_label')):
        src = os.path.join(dataset_src, 'seld_feat_label', name)
        dst = os.path.join(local_feat_root, name)
        if os.path.isfile(src):
            ensure_symlink(src, dst)
    ensure_symlink(os.path.join(repo_root, 'models_audio'), os.path.join(run_root, 'models_audio'))
    ensure_symlink(os.path.join(repo_root, 'logs'), os.path.join(run_root, 'logs'))
    ensure_dir(os.path.join(run_root, 'results_audio'))
    return run_root


def infer_state(model, feat_mean, feat_std, state_feature, action_features, base_action, device):
    pair_feat = make_pair_features(state_feature, action_features, base_action, feat_mean, feat_std)
    with torch.no_grad():
        logits = model(torch.from_numpy(pair_feat).to(device)).cpu().numpy()
    prob = np.exp(logits - logits.max(axis=1, keepdims=True))
    prob = prob / np.clip(prob.sum(axis=1, keepdims=True), EPS, None)
    pred_class = np.argmax(prob, axis=1).astype(np.int64)
    good_prob = prob[:, CLASS_GOOD]
    return prob, pred_class, good_prob


def select_action(rule_name, base_action, base_prob, planner_adv, pred_class, good_prob, action_yaw_deg=None, state_key=''):
    if rule_name in ('selectorA', 'argmax_selectorA'):
        return selector_choose_action('selectorA', base_action, base_prob, planner_adv, pred_class, good_prob)
    threshold_rules = {
        'looser_p040': 0.40,
        'stricter_p055': 0.55,
    }
    if rule_name in threshold_rules:
        pred_good = good_prob >= float(threshold_rules[rule_name])
    else:
        pred_good = pred_class == CLASS_GOOD
    if pred_good[int(base_action)]:
        return int(base_action), 'base_good'
    good_actions = np.where(pred_good)[0]
    if good_actions.size == 0:
        return int(base_action), 'no_good'
    if rule_name in ('max_planner_adv', 'looser_p040', 'stricter_p055'):
        score = planner_adv[good_actions]
        best_local = int(good_actions[np.argmax(score)])
    elif rule_name == 'max_good_prob':
        score = good_prob[good_actions]
        best_local = int(good_actions[np.argmax(score)])
    elif rule_name == 'nearest_to_base':
        if action_yaw_deg is None:
            raise ValueError('action_yaw_deg required for nearest_to_base')
        base_yaw = float(action_yaw_deg[int(base_action)])
        dist = np.asarray([abs(float(action_yaw_deg[int(a)]) - base_yaw) for a in good_actions], dtype=np.float32)
        score = -dist + 1e-4 * planner_adv[good_actions]
        best_local = int(good_actions[np.argmax(score)])
    elif rule_name == 'random_pred_good':
        rng = np.random.default_rng(abs(hash(state_key)) % (2 ** 32))
        best_local = int(rng.choice(good_actions))
    else:
        raise ValueError(f'unknown rule: {rule_name}')
    return best_local, 'override_good'


def family_for_action(action_name):
    return ACTION_FAMILY[action_name]


def compute_state_rows(target_payload, summary_json, model, feat_mean, feat_std, device, horizon, selector_rule):
    action_names = list(target_payload['action_space'])
    action_yaw_deg = list(target_payload['meta']['task640_action_yaw_deg'])
    summary_rows = summary_json['selector_rows']
    state_rows = []
    by_file_segment = {(row['file_id'], int(row['segment_idx'])): row for row in summary_rows}
    files = target_payload['files']
    meta = target_payload['meta']
    for file_id, file_payload in files.items():
        raw = target_payload['files_raw'][file_id]
        n_seg = len(file_payload['aggregated_state_rows'])
        for local_idx in range(n_seg):
            agg = file_payload['aggregated_state_rows'][local_idx]
            seg_idx = int(agg['segment_idx'])
            prev_idx = int(agg['prev_idx'])
            prev_action_id = int(agg['prev_action_id'])
            base_action = int(agg['base_action_id'])
            state_feature = np.asarray(file_payload['state_features'][seg_idx, prev_idx, prev_action_id], dtype=np.float32)
            action_features = np.asarray(file_payload['action_features'][seg_idx, prev_idx, prev_action_id], dtype=np.float32)
            planner_adv = np.asarray(file_payload['advantage_tables'][int(horizon)][seg_idx, prev_idx, prev_action_id], dtype=np.float32)
            true_class = np.asarray(file_payload['class_label_tables'][int(horizon)][seg_idx, prev_idx, prev_action_id], dtype=np.int64)
            base_score = np.asarray(raw['score_table'][seg_idx, prev_idx], dtype=np.float32)
            base_prob = softmax_np(base_score)
            planner_action = int(file_payload['greedy_action_tables'][int(horizon)][seg_idx, prev_idx, prev_action_id])
            prob, pred_class, good_prob = infer_state(model, feat_mean, feat_std, state_feature, action_features, base_action, device)
            chosen_action, reason = select_action(
                selector_rule,
                base_action,
                base_prob,
                planner_adv,
                pred_class,
                good_prob,
                action_yaw_deg=action_yaw_deg,
                state_key=f'{file_id}:{seg_idx}:{prev_idx}:{prev_action_id}',
            )
            pred_good_mask = pred_class == CLASS_GOOD if selector_rule == 'argmax_selectorA' else (good_prob >= (0.40 if selector_rule == 'looser_p040' else 0.55))
            pred_good_actions = np.where(pred_good_mask)[0]
            true_good_actions = np.where(true_class == CLASS_GOOD)[0]
            best_pred_good_by_adv = int(pred_good_actions[np.argmax(planner_adv[pred_good_actions])]) if pred_good_actions.size else None
            best_pred_good_by_prob = int(pred_good_actions[np.argmax(good_prob[pred_good_actions])]) if pred_good_actions.size else None
            summary_row = by_file_segment.get((file_id, seg_idx), {})
            row = {
                'file_id': file_id,
                'segment_idx': seg_idx,
                'prev_idx': prev_idx,
                'prev_yaw_deg': float(meta['task640_prev_yaw_deg'][prev_idx]),
                'prev_action': action_names[prev_action_id],
                'base_action': action_names[base_action],
                'base_family': family_for_action(action_names[base_action]),
                'planner_action': action_names[planner_action],
                'planner_family': family_for_action(action_names[planner_action]),
                'chosen_action': action_names[chosen_action],
                'chosen_family': family_for_action(action_names[chosen_action]),
                'selection_reason': reason,
                'override': int(chosen_action != base_action),
                'good_set_size': int(pred_good_actions.size),
                'multiple_pred_good': int(pred_good_actions.size >= 2),
                'base_pred_good': int(bool(pred_good_mask[base_action])),
                'planner_in_pred_good': int(bool(pred_good_mask[planner_action])),
                'true_good_count': int(true_good_actions.size),
                'has_true_good': int(true_good_actions.size > 0),
                'chosen_true_good': int(true_class[chosen_action] == CLASS_GOOD),
                'chosen_true_bad': int(true_class[chosen_action] == 0),
                'false_override': int(chosen_action != base_action and true_class[chosen_action] != CLASS_GOOD),
                'override_improvement': int(chosen_action != base_action and true_class[chosen_action] == CLASS_GOOD),
                'missed_opportunity': int(chosen_action == base_action and true_good_actions.size > 0),
                'true_best_action': action_names[int(np.argmax(planner_adv))],
                'true_best_family': family_for_action(action_names[int(np.argmax(planner_adv))]),
                'true_best_advantage': float(np.max(planner_adv)),
                'base_advantage': float(planner_adv[base_action]),
                'chosen_advantage': float(planner_adv[chosen_action]),
                'planner_advantage': float(planner_adv[planner_action]),
                'good_prob_base': float(good_prob[base_action]),
                'good_prob_planner': float(good_prob[planner_action]),
                'good_prob_chosen': float(good_prob[chosen_action]),
                'chosen_eq_best_pred_good_by_adv': int(best_pred_good_by_adv is not None and chosen_action == best_pred_good_by_adv),
                'chosen_eq_best_pred_good_by_prob': int(best_pred_good_by_prob is not None and chosen_action == best_pred_good_by_prob),
                'summary_override': int(summary_row.get('override', 0)),
                'summary_false_override': int(summary_row.get('false_override', 0)),
            }
            state_rows.append(row)
    return state_rows


def aggregate_subset(rows, key_name):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row[key_name]].append(row)
    out = []
    for key, subset in sorted(grouped.items(), key=lambda kv: str(kv[0])):
        overrides = [r for r in subset if r['override']]
        out.append({
            key_name: key,
            'state_count': len(subset),
            'override_count': len(overrides),
            'override_rate': safe_div(len(overrides), len(subset)),
            'improvement_rate_on_override': safe_div(sum(r['override_improvement'] for r in overrides), len(overrides)),
            'false_override_rate_on_override': safe_div(sum(r['false_override'] for r in overrides), len(overrides)),
            'missed_opportunity_rate': safe_div(sum(r['missed_opportunity'] for r in subset), len(subset)),
            'has_true_good_rate': safe_div(sum(r['has_true_good'] for r in subset), len(subset)),
            'mean_true_good_count': safe_div(sum(r['true_good_count'] for r in subset), len(subset)),
            'mean_true_best_advantage': safe_div(sum(r['true_best_advantage'] for r in subset), len(subset)),
        })
    return out


def aggregate_family(rows):
    grouped = defaultdict(list)
    for row in rows:
        if row['override']:
            grouped[row['chosen_family']].append(row)
    out = []
    for family in ['left', 'center', 'right']:
        subset = grouped.get(family, [])
        out.append({
            'family': family,
            'override_count': len(subset),
            'improve_rate': safe_div(sum(r['override_improvement'] for r in subset), len(subset)),
            'false_override_rate': safe_div(sum(r['false_override'] for r in subset), len(subset)),
            'mean_chosen_advantage': safe_div(sum(r['chosen_advantage'] for r in subset), len(subset)),
        })
    return out


def aggregate_file(rows, file_rows_from_summary):
    summary_by_file = {row['file_id']: row for row in file_rows_from_summary}
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['file_id']].append(row)
    out = []
    for file_id, subset in sorted(grouped.items()):
        overrides = [r for r in subset if r['override']]
        out.append({
            'file_id': file_id,
            'state_count': len(subset),
            'override_count': len(overrides),
            'override_rate': safe_div(len(overrides), len(subset)),
            'override_improvement_rate': safe_div(sum(r['override_improvement'] for r in overrides), len(overrides)),
            'false_override_rate': safe_div(sum(r['false_override'] for r in overrides), len(overrides)),
            'missed_opportunity_rate': safe_div(sum(r['missed_opportunity'] for r in subset), len(subset)),
            'planner_in_good_set_rate': safe_div(sum(r['planner_in_pred_good'] for r in subset), len(subset)),
            'proxy_return': float(summary_by_file[file_id]['proxy_return']),
            'dominant_action': summary_by_file[file_id]['dominant_action'],
            'summary_selector_false_override_rate': float(summary_by_file[file_id]['selector_false_override_rate']),
        })
    return out


def aggregate_selector_behavior(rows):
    reason_counts = Counter(row['selection_reason'] for row in rows)
    good_size_hist = Counter(row['good_set_size'] if row['good_set_size'] < 4 else '4+' for row in rows)
    multi = [r for r in rows if r['multiple_pred_good']]
    nonempty = [r for r in rows if r['good_set_size'] > 0]
    return {
        'state_count': len(rows),
        'reason_base_good_rate': safe_div(reason_counts.get('base_good', 0), len(rows)),
        'reason_no_good_rate': safe_div(reason_counts.get('no_good', 0), len(rows)),
        'reason_override_good_rate': safe_div(reason_counts.get('override_good', 0), len(rows)),
        'predicted_good_set_empty_rate': safe_div(sum(r['good_set_size'] == 0 for r in rows), len(rows)),
        'predicted_good_set_nonempty_rate': safe_div(sum(r['good_set_size'] > 0 for r in rows), len(rows)),
        'predicted_good_set_mean_size': safe_div(sum(r['good_set_size'] for r in rows), len(rows)),
        'multi_good_rate': safe_div(len(multi), len(rows)),
        'multi_good_choose_max_adv_rate': safe_div(sum(r['chosen_eq_best_pred_good_by_adv'] for r in multi), len(multi)),
        'multi_good_choose_max_prob_rate': safe_div(sum(r['chosen_eq_best_pred_good_by_prob'] for r in multi), len(multi)),
        'nonempty_good_choose_max_adv_rate': safe_div(sum(r['chosen_eq_best_pred_good_by_adv'] for r in nonempty), len(nonempty)),
        'nonempty_good_choose_max_prob_rate': safe_div(sum(r['chosen_eq_best_pred_good_by_prob'] for r in nonempty), len(nonempty)),
        'hist_0': int(good_size_hist.get(0, 0)),
        'hist_1': int(good_size_hist.get(1, 0)),
        'hist_2': int(good_size_hist.get(2, 0)),
        'hist_3': int(good_size_hist.get(3, 0)),
        'hist_4plus': int(good_size_hist.get('4+', 0)),
    }


def compute_overall_local_metrics(rows):
    overrides = [r for r in rows if r['override']]
    return {
        'state_count': len(rows),
        'override_rate': safe_div(len(overrides), len(rows)),
        'override_improvement_rate': safe_div(sum(r['override_improvement'] for r in overrides), len(overrides)),
        'false_override_rate': safe_div(sum(r['false_override'] for r in overrides), len(overrides)),
        'missed_opportunity_rate': safe_div(sum(r['missed_opportunity'] for r in rows), len(rows)),
        'has_true_good_rate': safe_div(sum(r['has_true_good'] for r in rows), len(rows)),
        'planner_in_pred_good_rate': safe_div(sum(r['planner_in_pred_good'] for r in rows), len(rows)),
        'mean_true_good_count': safe_div(sum(r['true_good_count'] for r in rows), len(rows)),
    }


def compute_label_threshold_sensitivity(target_payload, split_name, horizon, taus):
    rows = []
    file_ids = list(target_payload['files'].keys()) if split_name in ('smallval', 'val', 'all') else list(target_payload.get(f'{split_name}_file_ids', []))
    for tau in taus:
        state_good_counts = []
        pair_good = pair_neutral = pair_bad = 0
        for file_id in file_ids:
            file_payload = target_payload['files'][file_id]
            adv = np.asarray(file_payload['advantage_tables'][int(horizon)], dtype=np.float32)
            labels = np.full(adv.shape, 1, dtype=np.int64)
            labels[adv >= float(tau)] = CLASS_GOOD
            labels[adv <= -float(tau)] = 0
            label_flat = labels.reshape(-1, ACTION_COUNT)
            pair_good += int(np.sum(label_flat == CLASS_GOOD))
            pair_neutral += int(np.sum(label_flat == 1))
            pair_bad += int(np.sum(label_flat == 0))
            state_good_counts.append((label_flat == CLASS_GOOD).sum(axis=1))
        good_counts = np.concatenate(state_good_counts, axis=0) if state_good_counts else np.zeros((0,), dtype=np.int64)
        total_pairs = max(pair_good + pair_neutral + pair_bad, 1)
        rows.append({
            'tau': float(tau),
            'pair_good_ratio': safe_div(pair_good, total_pairs),
            'pair_neutral_ratio': safe_div(pair_neutral, total_pairs),
            'pair_bad_ratio': safe_div(pair_bad, total_pairs),
            'mean_good_actions_per_state': float(np.mean(good_counts)) if good_counts.size else 0.0,
            'zero_good_rate': float(np.mean(good_counts == 0)) if good_counts.size else 0.0,
            'one_or_more_good_rate': float(np.mean(good_counts >= 1)) if good_counts.size else 0.0,
            'two_or_more_good_rate': float(np.mean(good_counts >= 2)) if good_counts.size else 0.0,
        })
    return rows


def evaluate_threshold_variant(target_payload, model, feat_mean, feat_std, device, horizon, selector_rule, teacher_task_id, evaluator_job_id, planner_best_seld, output_root, repo_root):
    meta = target_payload['meta']
    action_names = list(target_payload['action_space'])
    action_yaw_deg = list(meta['task640_action_yaw_deg'])
    action_meta = action_meta_from_dataset(meta)
    file_ids = list(target_payload['files'].keys())
    workspace = prepare_eval_workspace(repo_root, output_root)
    results = []
    override_rates = []
    action_hist = []
    selector_rows = []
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
        file_override = 0
        file_hist = np.zeros((ACTION_COUNT,), dtype=np.int64)
        for seg_idx in range(nb_segments):
            base_score = np.asarray(raw_file['score_table'][seg_idx, prev_idx], dtype=np.float32)
            base_prob = softmax_np(base_score)
            base_action = int(target_file['base_action_table'][seg_idx, prev_idx, prev_action_id])
            planner_adv = np.asarray(target_file['advantage_tables'][int(horizon)][seg_idx, prev_idx, prev_action_id], dtype=np.float32)
            true_class = np.asarray(target_file['class_label_tables'][int(horizon)][seg_idx, prev_idx, prev_action_id], dtype=np.int64)
            state_feature = np.asarray(target_file['state_features'][seg_idx, prev_idx, prev_action_id], dtype=np.float32)
            action_features = np.asarray(target_file['action_features'][seg_idx, prev_idx, prev_action_id], dtype=np.float32)
            planner_action = int(target_file['greedy_action_tables'][int(horizon)][seg_idx, prev_idx, prev_action_id])
            prob, pred_class, good_prob = infer_state(model, feat_mean, feat_std, state_feature, action_features, base_action, device)
            chosen_action, _reason = select_action(
                selector_rule,
                base_action,
                base_prob,
                planner_adv,
                pred_class,
                good_prob,
                action_yaw_deg=action_yaw_deg,
                state_key=f'{file_id}:{seg_idx}:{prev_idx}:{prev_action_id}',
            )
            yaw_rad, yaw_deg, yaw_bin = apply_absolute_action(chosen_action, prev_yaw_rad, action_meta, meta['bin_step_deg'], meta['nb_bins'])
            target_action = int(raw_file['task640_teacher_top1_action'][seg_idx, prev_idx])
            target_yaw_ref, _, target_yaw_bin_ref = apply_absolute_action(
                target_action,
                float(raw_file['task640_prev_yaw_rad'][prev_idx]),
                action_meta,
                meta['bin_step_deg'],
                meta['nb_bins'],
            )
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
                'target_action_id': int(target_action),
                'target_action': action_names[target_action],
                'yaw_rad': float(yaw_rad),
                'yaw_deg': float(yaw_deg),
                'yaw_bin': int(yaw_bin),
                'target_yaw_rad': float(target_yaw_ref),
                'target_yaw_deg': float(np.rad2deg(target_yaw_ref)),
                'target_yaw_bin': int(target_yaw_bin_ref),
                'proxy_reward': float(target_file['ati_reward_table'][seg_idx, prev_idx, prev_action_id, chosen_action]),
                'selector_variant': selector_rule,
                'horizon': int(horizon),
                'top1_top2_margin': float(raw_file['task640_teacher_top1_margin'][seg_idx, prev_idx]),
                'top1_hold_margin': float(raw_file['task640_teacher_top1_hold_margin'][seg_idx, prev_idx]),
                'hold_near_best': int(raw_file['task640_hold_near_best'][seg_idx, prev_idx]),
                'conditional_hold_activation': 0,
                'pred_entropy': float(-(base_prob * np.log2(base_prob + EPS)).sum()),
            })
            selector_rows.append({
                'override': int(chosen_action != base_action),
                'false_override': int(chosen_action != base_action and true_class[chosen_action] != CLASS_GOOD),
            })
            pred_action_ids.append(int(chosen_action))
            target_action_ids.append(int(target_action))
            pred_yaw_rad.append(float(yaw_rad))
            target_yaw_rad.append(float(raw_file['teacher_yaw_rad'][seg_idx]))
            pred_yaw_bins.append(int(yaw_bin))
            target_yaw_bins.append(int(raw_file['teacher_yaw_bin'][seg_idx]))
            pred_entropy.append(float(-(base_prob * np.log2(base_prob + EPS)).sum()))
            pred_scores.append(np.asarray(base_score, dtype=np.float32))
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
            file_override += int(chosen_action != base_action)
            file_hist[chosen_action] += 1
        results.append(RolloutResult(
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
        override_rates.append(float(file_override) / float(max(nb_segments, 1)))
        action_hist.append(file_hist.astype(np.float32) / float(max(np.sum(file_hist), 1)))
    with pushd(workspace):
        induced = evaluate_rollout_bundle(
            results,
            os.path.join(output_root, selector_rule, 'rollouts'),
            os.path.join(output_root, selector_rule, 'induced'),
            teacher_task_id=teacher_task_id,
            evaluator_job_id=evaluator_job_id,
            subset_file_ids=file_ids,
            subset_tag=target_payload['subset_tag'],
            oracle_suffix_tag=f'task702_analysis_{selector_rule}',
            force_rebuild=True,
        )
    imitation = summarize_rollouts(results, meta)
    overrides = [r for r in selector_rows if r['override']]
    return {
        'decision_rule': selector_rule,
        'induced_seld': float(induced['SELD']),
        'override_rate': float(np.mean(override_rates)) if override_rates else 0.0,
        'selector_false_override_rate': safe_div(sum(r['false_override'] for r in overrides), len(overrides)),
        'hold_ratio': float(imitation['hold_ratio']),
        'switch_rate': float(imitation['switch_rate']),
        'action_entropy': entropy_from_hist(imitation['action_histogram']),
        'gap_to_task700_best_planner': float(induced['SELD']) - float(planner_best_seld),
        'induced_output_dir': os.path.join(output_root, selector_rule, 'induced'),
    }


def compute_decision_rule_local_metrics(target_payload, summary_json, model, feat_mean, feat_std, device, horizon, selector_rule):
    rows = compute_state_rows(target_payload, summary_json, model, feat_mean, feat_std, device, horizon, selector_rule)
    local = compute_overall_local_metrics(rows)
    pred_good_state_total = sum(r['good_set_size'] > 0 for r in rows)
    pred_good_state_correct = 0
    for r in rows:
        if r['good_set_size'] > 0:
            if r['chosen_true_good'] or (r['chosen_action'] == r['base_action'] and r['base_pred_good']):
                pred_good_state_correct += 1
    return rows, {
        'decision_rule': selector_rule,
        'predicted_good_state_precision_proxy': safe_div(pred_good_state_correct, pred_good_state_total),
        **local,
    }


def compute_per_file_actual_seld(induced_dir, teacher_task_id, workspace):
    rows = []
    with pushd(workspace):
        params = parameters.get_params(str(teacher_task_id))
        score_obj = ComputeSELDResults(params)
        for name in sorted(os.listdir(induced_dir)):
            if not name.endswith('.csv'):
                continue
            file_id = os.path.splitext(name)[0]
            single_dir = os.path.join(induced_dir, '_single_eval', file_id)
            ensure_dir(single_dir)
            dst = os.path.join(single_dir, name)
            if not os.path.exists(dst):
                ensure_symlink(os.path.join(induced_dir, name), dst)
            ER, F, LE, DistE, RelDistE, LR, seld_scr, _ = score_obj.get_SELD_Results(single_dir)
            rows.append({
                'file_id': file_id,
                'SELD': float(seld_scr),
                'ER': float(ER),
                'F_score': float(F),
                'AngularError': float(LE),
                'DistanceError': float(DistE),
                'RelativeDistanceError': float(RelDistE),
                'LR': float(LR),
            })
    return rows


def build_overall_table(base_summary, task702_summary, planner_summary, lag_prev_teacher, task703_rows):
    rows = []
    base_hist = base_summary['imitation_metrics']['action_histogram']
    rows.append({
        'variant': 'task640v2_both',
        'induced_seld': float(base_summary['induced_seld']['SELD']),
        'override_rate': 0.0,
        'selector_false_override_rate': None,
        'action_entropy': entropy_from_hist(base_hist),
        'pred_action_entropy_mean': float(base_summary['imitation_metrics']['pred_action_entropy_mean']),
        'hold_ratio': float(base_summary['imitation_metrics']['hold_ratio']),
        'switch_rate': float(base_summary['imitation_metrics']['switch_rate']),
    })
    hist702 = task702_summary['imitation_metrics']['action_histogram']
    rows.append({
        'variant': 'task702_cls_h1_h256_selectorA',
        'induced_seld': float(task702_summary['induced_seld']['SELD']),
        'override_rate': float(task702_summary['override_rate']),
        'selector_false_override_rate': float(task702_summary['selector_false_override_rate']),
        'action_entropy': entropy_from_hist(hist702),
        'pred_action_entropy_mean': float(task702_summary['imitation_metrics']['pred_action_entropy_mean']),
        'hold_ratio': float(task702_summary['imitation_metrics']['hold_ratio']),
        'switch_rate': float(task702_summary['imitation_metrics']['switch_rate']),
    })
    rows.append({
        'variant': 'lag_prev_teacher',
        'induced_seld': float(lag_prev_teacher),
        'override_rate': None,
        'selector_false_override_rate': None,
        'action_entropy': None,
        'pred_action_entropy_mean': None,
        'hold_ratio': None,
        'switch_rate': None,
    })
    rows.append({
        'variant': 'task700_best_planner',
        'induced_seld': float(planner_summary['best_planner']['induced_seld']),
        'override_rate': float(planner_summary['best_planner']['override_rate']),
        'selector_false_override_rate': None,
        'action_entropy': None,
        'pred_action_entropy_mean': None,
        'hold_ratio': float(planner_summary['best_planner']['hold_ratio']),
        'switch_rate': float(planner_summary['best_planner']['switch_rate']),
    })
    for row in task703_rows:
        rows.append(row)
    return rows


def read_task703_rows(repo_root):
    rows = []
    sources = [
        ('task703C_rightgate', os.path.join(repo_root, 'results_l2/task703c_package/comparison.csv')),
        ('task703D_basecond', os.path.join(repo_root, 'results_l2/task703d_package/comparison.csv')),
        ('task703D_basecond_conf', os.path.join(repo_root, 'results_l2/task703d_package/comparison.csv')),
    ]
    for variant_name, path in sources:
        with open(path, newline='') as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row['split'] != 'smallval':
                    continue
                if row['variant'] != variant_name:
                    continue
                rows.append({
                    'variant': variant_name,
                    'induced_seld': float(row['induced_seld']),
                    'override_rate': float(row['override_rate']) if row.get('override_rate') else None,
                    'selector_false_override_rate': float(row['selector_false_override_rate']) if row.get('selector_false_override_rate') else None,
                    'action_entropy': None,
                    'pred_action_entropy_mean': None,
                    'hold_ratio': float(row['hold_ratio']) if row.get('hold_ratio') else None,
                    'switch_rate': float(row['switch_rate']) if row.get('switch_rate') else None,
                })
    return rows


def summarize_findings(state_rows, file_rows, base_rows, prev_rows, family_rows, selector_behavior, overall_local, threshold_rows, threshold_sweep_rows, overall_table):
    wins = sorted(file_rows, key=lambda r: (-r['override_improvement_rate'], -r['proxy_return']))
    noisy = sorted(file_rows, key=lambda r: (-r['false_override_rate'], r['override_count']))
    summary = {
        'task702_overall_position': {
            'smallval_seld': next(r['induced_seld'] for r in overall_table if r['variant'] == 'task702_cls_h1_h256_selectorA'),
            'gap_to_task640v2': next(r['induced_seld'] for r in overall_table if r['variant'] == 'task702_cls_h1_h256_selectorA') - next(r['induced_seld'] for r in overall_table if r['variant'] == 'task640v2_both'),
            'gap_to_task700_best_planner': next(r['induced_seld'] for r in overall_table if r['variant'] == 'task702_cls_h1_h256_selectorA') - next(r['induced_seld'] for r in overall_table if r['variant'] == 'task700_best_planner'),
        },
        'selector_behavior': selector_behavior,
        'overall_local_proxy_metrics': overall_local,
        'strongest_files_by_override_improvement': wins[:3],
        'noisiest_files_by_false_override': noisy[:3],
        'right_family_row': next((r for r in family_rows if r['family'] == 'right'), None),
        'threshold_label_sensitivity': threshold_rows,
        'decision_threshold_sweep': threshold_sweep_rows,
    }
    return summary


def main():
    parser = argparse.ArgumentParser(description='Analyze task702 selectorA branch')
    parser.add_argument('--repo-root', default='/home/hdavidkim/Audio/ATI_Audio_Prior')
    parser.add_argument('--output-root', default='results_l2/task702_analysis')
    parser.add_argument('--teacher-task-id', default='612')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--run-threshold-sweep', action='store_true')
    args = parser.parse_args()

    repo_root = os.path.abspath(args.repo_root)
    output_root = os.path.join(repo_root, args.output_root)
    ensure_dir(output_root)

    smallval_summary_path = os.path.join(repo_root, 'policy_eval/task702_cls_h1_h256_selectorA/smallval/summary.json')
    smoke_summary_path = os.path.join(repo_root, 'policy_eval/task702_cls_h1_h256_selectorA/smoke/summary.json')
    base_summary_path = os.path.join(repo_root, 'policy_eval/task640v2_both_full_t612_20260328_193846_smallval8/summary.json')
    planner_summary_path = os.path.join(repo_root, 'results_l2/task700_planner/task700_smallval_t612/summary.json')
    payload_path = os.path.join(repo_root, 'results_l2/task702_targets/task702_smallval_t612/target_payload.pt')
    checkpoint_path = os.path.join(repo_root, 'results_l2/task702_classifier/cls_h1_h256_selectorA/best.pt')

    smallval_summary = load_json(smallval_summary_path)
    smoke_summary = load_json(smoke_summary_path)
    base_summary = load_json(base_summary_path)
    planner_summary = load_json(planner_summary_path)
    target_payload = torch.load(payload_path, map_location='cpu')
    device = torch.device(args.device)
    model, feat_mean, feat_std, ckpt = load_model(checkpoint_path, device)

    state_rows = compute_state_rows(target_payload, smallval_summary, model, feat_mean, feat_std, device, horizon=1, selector_rule='argmax_selectorA')
    file_rows = aggregate_file(state_rows, smallval_summary['file_rows'])
    base_rows = aggregate_subset(state_rows, 'base_action')
    prev_rows = aggregate_subset(state_rows, 'prev_yaw_deg')
    family_rows = aggregate_family(state_rows)
    selector_behavior = aggregate_selector_behavior(state_rows)
    overall_local = compute_overall_local_metrics(state_rows)
    threshold_rows = compute_label_threshold_sensitivity(target_payload, 'smallval', 1, [0.005, 0.01, 0.02, 0.03])

    task703_rows = read_task703_rows(repo_root)
    overall_table = build_overall_table(
        base_summary=base_summary,
        task702_summary=smallval_summary,
        planner_summary=planner_summary,
        lag_prev_teacher=base_summary['comparison_refs']['lag_prev_teacher'],
        task703_rows=task703_rows,
    )

    selector_ablation_rows = []
    selector_rule_rows = {}
    selector_workspace = prepare_eval_workspace(repo_root, output_root)
    for rule_name in ['selectorA', 'max_planner_adv', 'max_good_prob', 'nearest_to_base', 'random_pred_good']:
        rows, local_metrics = compute_decision_rule_local_metrics(
            target_payload=target_payload,
            summary_json=smallval_summary,
            model=model,
            feat_mean=feat_mean,
            feat_std=feat_std,
            device=device,
            horizon=1,
            selector_rule=rule_name,
        )
        selector_rule_rows[rule_name] = rows
        variant_eval = evaluate_threshold_variant(
            target_payload=target_payload,
            model=model,
            feat_mean=feat_mean,
            feat_std=feat_std,
            device=device,
            horizon=1,
            selector_rule=rule_name,
            teacher_task_id=args.teacher_task_id,
            evaluator_job_id='oracle612',
            planner_best_seld=planner_summary['best_planner']['induced_seld'],
            output_root=os.path.join(output_root, 'selector_ablation_artifacts'),
            repo_root=repo_root,
        )
        selector_ablation_rows.append({
            'selector_rule': rule_name,
            **local_metrics,
            **variant_eval,
        })

    threshold_sweep_rows = []
    if args.run_threshold_sweep:
        for rule_name in ['argmax_selectorA', 'looser_p040', 'stricter_p055']:
            rows, local_metrics = compute_decision_rule_local_metrics(
                target_payload=target_payload,
                summary_json=smallval_summary,
                model=model,
                feat_mean=feat_mean,
                feat_std=feat_std,
                device=device,
                horizon=1,
                selector_rule=rule_name,
            )
            variant_row = dict(local_metrics)
            try:
                variant_eval = evaluate_threshold_variant(
                    target_payload=target_payload,
                    model=model,
                    feat_mean=feat_mean,
                    feat_std=feat_std,
                    device=device,
                    horizon=1,
                    selector_rule=rule_name,
                    teacher_task_id=args.teacher_task_id,
                    evaluator_job_id='oracle612',
                    planner_best_seld=planner_summary['best_planner']['induced_seld'],
                    output_root=os.path.join(output_root, 'threshold_sweep_artifacts'),
                    repo_root=repo_root,
                )
                variant_row.update(variant_eval)
                variant_row['induced_eval_available'] = 1
            except Exception as exc:
                variant_row.update({
                    'induced_seld': None,
                    'override_rate_rollout': None,
                    'selector_false_override_rate_rollout': None,
                    'hold_ratio': None,
                    'switch_rate': None,
                    'action_entropy': None,
                    'gap_to_task700_best_planner': None,
                    'induced_eval_available': 0,
                    'induced_eval_error': str(exc),
                })
            threshold_sweep_rows.append(variant_row)

    summary = summarize_findings(
        state_rows=state_rows,
        file_rows=file_rows,
        base_rows=base_rows,
        prev_rows=prev_rows,
        family_rows=family_rows,
        selector_behavior=selector_behavior,
        overall_local=overall_local,
        threshold_rows=threshold_rows,
        threshold_sweep_rows=threshold_sweep_rows,
        overall_table=overall_table,
    )

    write_csv(os.path.join(output_root, 'overall_comparison.csv'), overall_table)
    write_csv(os.path.join(output_root, 'selector_ablation.csv'), selector_ablation_rows)
    write_csv(os.path.join(output_root, 'file_breakdown.csv'), file_rows)
    write_csv(os.path.join(output_root, 'base_action_breakdown.csv'), base_rows)
    write_csv(os.path.join(output_root, 'prev_yaw_breakdown.csv'), prev_rows)
    write_csv(os.path.join(output_root, 'family_breakdown.csv'), family_rows)
    write_csv(os.path.join(output_root, 'state_rows.csv'), state_rows)
    write_csv(os.path.join(output_root, 'label_threshold_sensitivity.csv'), threshold_rows)
    if threshold_sweep_rows:
        write_csv(os.path.join(output_root, 'decision_threshold_sweep.csv'), threshold_sweep_rows)

    base_induced_dir = os.path.join(
        repo_root,
        'results_audio',
        'task640v2_both_full_t612_20260328_193846_smallval8_induced',
        'sc0p005',
    )
    task702_induced_dir = os.path.join(
        repo_root,
        'policy_eval',
        'task702_cls_h1_h256_selectorA',
        'smallval_artifacts',
        'induced',
    )
    base_file_seld = compute_per_file_actual_seld(base_induced_dir, args.teacher_task_id, selector_workspace)
    task702_file_seld = compute_per_file_actual_seld(task702_induced_dir, args.teacher_task_id, selector_workspace)
    base_by_file = {row['file_id']: row for row in base_file_seld}
    task702_by_file = {row['file_id']: row for row in task702_file_seld}
    actual_file_rows = []
    file_proxy_by_file = {row['file_id']: row for row in file_rows}
    for file_id in sorted(base_by_file):
        base_row = base_by_file[file_id]
        t702_row = task702_by_file[file_id]
        proxy_row = file_proxy_by_file[file_id]
        actual_file_rows.append({
            'file_id': file_id,
            'base_seld': base_row['SELD'],
            'task702_seld': t702_row['SELD'],
            'actual_delta_vs_base': t702_row['SELD'] - base_row['SELD'],
            'override_count': proxy_row['override_count'],
            'override_rate': proxy_row['override_rate'],
            'override_improvement_rate': proxy_row['override_improvement_rate'],
            'false_override_rate': proxy_row['false_override_rate'],
            'missed_opportunity_rate': proxy_row['missed_opportunity_rate'],
        })
    write_csv(os.path.join(output_root, 'file_actual_delta.csv'), actual_file_rows)
    with open(os.path.join(output_root, 'selector_behavior.json'), 'w') as f:
        json.dump(selector_behavior, f, indent=2)
    with open(os.path.join(output_root, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
