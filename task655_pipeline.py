#!/usr/bin/env python3
import argparse
import copy
import csv
import glob
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from eval_task63_policy import evaluate_induced_seld_from_rollout_dir
from eval_task640 import (
    build_gaps,
    compare_refs,
    load_subset_manifest,
    parse_float_sweep,
    pick_device,
    switch_cost_suffix,
)
from task63_policy import ensure_dir
from task640_model import (
    RolloutResult,
    Task640FlatDataset,
    Task640Model,
    action_meta_from_dataset,
    apply_absolute_action,
    build_context_vector,
    export_rollouts,
    previous_yaw_index,
    rollout_file,
    save_markdown_summary,
    split_file_ids,
    summarize_rollouts,
)
from task642_pipeline import subset_lists
from train_task640 import (
    compute_hold_tie_loss,
    compute_weighted_hold_aware_ranking_loss,
    compute_weighted_preference_loss,
    compute_weighted_subset_hold_refine_ranking_loss,
    compute_sample_weights,
    variant_defaults,
)

EPS = 1e-8
ACTION_NAMES = [
    'hold',
    'yaw_m90',
    'yaw_m60',
    'yaw_m30',
    'yaw_0',
    'yaw_p30',
    'yaw_p60',
    'yaw_p90',
]
ACTION_IDS = {name: idx for idx, name in enumerate(ACTION_NAMES)}

CASE_SUCCESS_FILES = [
    'results_l2/task654_package/true_positive_cases.csv',
    'results_l2/task652_analysis/hold_better_success_cases.csv',
]
CASE_FAILURE_FILES = [
    'results_l2/task654_package/false_positive_cases.csv',
    'results_l2/task652_analysis/hold_better_failure_cases.csv',
]

VARIANT_CONFIGS = {
    'base_reference': {
        'mode': 'reference',
        'description': 'Current task640v2_both base checkpoint reference with no task655 correction.',
    },
    'success_subset_ranking_w0p25': {
        'mode': 'ranking',
        'description': 'Base task640v2_both objective + extra hold/base ranking only on external-success subset.',
        'subset_extra_weight': 0.25,
        'subset_gap_weight': 0.05,
        'subset_gap_margin': 0.04,
        'lr': 5e-4,
    },
    'success_subset_ranking_w0p5': {
        'mode': 'ranking',
        'description': 'Same as above with a slightly stronger success-subset ranking weight.',
        'subset_extra_weight': 0.5,
        'subset_gap_weight': 0.05,
        'subset_gap_margin': 0.04,
        'lr': 5e-4,
    },
    'success_subset_aux': {
        'mode': 'aux',
        'description': 'Base task640v2_both policy + auxiliary success-subset confidence head with a tiny hold-score boost.',
        'aux_weight': 0.25,
        'aux_scale': 0.15,
        'freeze_base': True,
        'lr': 1e-3,
    },
}


def latest_matching_path(pattern):
    matches = sorted(glob.glob(pattern), key=os.path.getmtime, reverse=True)
    return matches[0] if matches else ''


def latest_full_checkpoint(teacher_task_id):
    pattern = os.path.join(
        os.getcwd(),
        'policy_models',
        f'task640v2_both_full_t{teacher_task_id}_*',
        'best.pt',
    )
    return latest_matching_path(pattern)


def latest_full_smallval_summary(teacher_task_id):
    pattern = os.path.join(
        os.getcwd(),
        'policy_eval',
        f'task640v2_both_full_t{teacher_task_id}_*_smallval8',
        'summary.json',
    )
    return latest_matching_path(pattern)


def default_paths(run_mode, teacher_task_id):
    run_mode = str(run_mode or 'smoke')
    teacher_task_id = str(teacher_task_id)
    latest_full_ckpt = latest_full_checkpoint(teacher_task_id)
    fallback_ckpt = (
        f'policy_models/task640v2_both_both_smallval_t{teacher_task_id}/best.pt'
        if run_mode == 'smallval'
        else f'policy_models/task640v2_both_both_smoke_t{teacher_task_id}/best.pt'
    )
    base_checkpoint = latest_full_ckpt or fallback_ckpt
    latest_smallval_summary = latest_full_smallval_summary(teacher_task_id)
    if run_mode == 'smallval':
        return {
            'dataset_path': '/tmp/task640_smalltrain2_smallval8.pt',
            'subset_manifest': 'policy_datasets/subsets/task636_smalltrain2_smallval8_subset.json',
            'eval_subset_manifest': 'policy_datasets/subsets/task63_smallval8_subset.json',
            'base_checkpoint': base_checkpoint,
            'task634_ref': 'policy_eval/task634_smoke634_smallval8_thr0p3_quick/summary_with_induced.json',
            'task635_ref': 'policy_eval/task635_smoke635_smallval8/summary_with_induced.json',
            'task636_ref': 'policy_eval/task636_smallval636v2/summary.json',
            'task639v3_ref': 'policy_eval/task639v3_task639v3_t612/summary.json',
            'task640v3_ref': 'policy_eval/task640v3_task640v3_smallval_t612/summary.json',
            'task640v2_ref': latest_smallval_summary or 'policy_eval/task640v2_both_both_smallval_t612_reval/summary.json',
        }
    return {
        'dataset_path': '/tmp/task640_smoke.pt',
        'subset_manifest': 'policy_datasets/subsets/task63_smoke_subset.json',
        'eval_subset_manifest': 'policy_datasets/subsets/task63_smoke_subset.json',
        'base_checkpoint': base_checkpoint,
        'task634_ref': 'policy_eval/task634_smoke634_smoke/summary.json',
        'task635_ref': 'policy_eval/task635_smoke635/summary.json',
        'task636_ref': 'policy_eval/task636_smoke636/summary.json',
        'task639v3_ref': 'policy_eval/task639v3_task639v3_t612/summary.json',
        'task640v3_ref': 'policy_eval/task640v3_task640v3_smoke_t612/summary.json',
        'task640v2_ref': 'policy_eval/task640v2_both_both_smoke_t612_reval/summary.json',
    }


def write_csv(path, rows, fieldnames):
    ensure_dir(os.path.dirname(path))
    with open(path, 'w', encoding='utf-8', newline='') as fid:
        writer = csv.DictWriter(fid, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def action_yaw_deg(action_name, prev_yaw_deg):
    if action_name == 'hold':
        return float(prev_yaw_deg)
    return {
        'yaw_m90': -90.0,
        'yaw_m60': -60.0,
        'yaw_m30': -30.0,
        'yaw_0': 0.0,
        'yaw_p30': 30.0,
        'yaw_p60': 60.0,
        'yaw_p90': 90.0,
    }[action_name]


def circular_deg_distance(a_deg, b_deg):
    return abs(((float(a_deg) - float(b_deg) + 180.0) % 360.0) - 180.0)


def success_rule(base_action, prev_vs_base_yaw_dist_deg, top1_hold_margin, ambiguity):
    base_action = str(base_action)
    dist = float(prev_vs_base_yaw_dist_deg)
    margin = float(top1_hold_margin)
    _ = float(ambiguity)
    if base_action == 'yaw_0':
        return 15.0 <= dist <= 45.0
    if base_action == 'yaw_m30':
        return 15.0 <= dist <= 75.0
    if base_action == 'yaw_m90':
        return 45.0 <= dist <= 120.0
    if base_action == 'yaw_p30':
        return 15.0 <= dist <= 75.0
    if base_action == 'yaw_p60':
        return 45.0 <= dist <= 75.0 and margin < 0.01
    return False


def failure_rule(base_action, prev_vs_base_yaw_dist_deg, top1_hold_margin, ambiguity):
    base_action = str(base_action)
    dist = float(prev_vs_base_yaw_dist_deg)
    _ = float(top1_hold_margin)
    _ = float(ambiguity)
    if base_action == 'yaw_p90':
        return True
    if base_action == 'yaw_m90' and (dist < 15.0 or dist >= 120.0):
        return True
    if base_action == 'yaw_p60' and (dist <= 45.0 or dist >= 120.0):
        return True
    if base_action == 'yaw_p30' and dist >= 120.0:
        return True
    return False


def case_key(subset_tag, file_id, segment_idx, base_action):
    return (str(subset_tag), str(file_id), int(segment_idx), str(base_action))


def load_case_rows(paths):
    rows = []
    for rel_path in paths:
        path = os.path.join(os.getcwd(), rel_path)
        if not os.path.isfile(path):
            continue
        with open(path, 'r', encoding='utf-8') as fid:
            rows.extend(list(csv.DictReader(fid)))
    return rows


def case_evidence():
    success_rows = load_case_rows(CASE_SUCCESS_FILES)
    failure_rows = load_case_rows(CASE_FAILURE_FILES)
    succ_keys = defaultdict(list)
    fail_keys = defaultdict(list)
    for row in success_rows:
        succ_keys[case_key(row['subset'], row['file_id'], row['segment_idx'], row['base_action'])].append(row)
    for row in failure_rows:
        fail_keys[case_key(row['subset'], row['file_id'], row['segment_idx'], row['base_action'])].append(row)

    all_rows = [('success', row) for row in success_rows] + [('failure', row) for row in failure_rows]
    succ_rule_hits = [lab for lab, row in all_rows if success_rule(row['base_action'], row['prev_vs_base_yaw_dist_deg'], row['top1_hold_margin'], row['ambiguity'])]
    fail_rule_hits = [lab for lab, row in all_rows if failure_rule(row['base_action'], row['prev_vs_base_yaw_dist_deg'], row['top1_hold_margin'], row['ambiguity'])]

    return {
        'success_rows': success_rows,
        'failure_rows': failure_rows,
        'success_keys': succ_keys,
        'failure_keys': fail_keys,
        'rule_stats': {
            'success_rule_match_count': len(succ_rule_hits),
            'success_rule_success_count': succ_rule_hits.count('success'),
            'success_rule_failure_count': succ_rule_hits.count('failure'),
            'success_rule_purity': float(succ_rule_hits.count('success') / max(len(succ_rule_hits), 1)),
            'failure_rule_match_count': len(fail_rule_hits),
            'failure_rule_failure_count': fail_rule_hits.count('failure'),
            'failure_rule_success_count': fail_rule_hits.count('success'),
            'failure_rule_purity': float(fail_rule_hits.count('failure') / max(len(fail_rule_hits), 1)),
        },
    }


class Task655Model(nn.Module):
    def __init__(self, context_dim, nb_actions, hidden_dim=128, dropout=0.1, with_aux=False):
        super().__init__()
        self.base = Task640Model(context_dim=context_dim, nb_actions=nb_actions, hidden_dim=hidden_dim, dropout=dropout)
        self.with_aux = bool(with_aux)
        if self.with_aux:
            self.aux_head = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1),
            )
        else:
            self.aux_head = None

    def fused_features(self, patch, context):
        patch_feat = self.base.patch_encoder(patch)
        context_feat = self.base.context_mlp(context)
        return torch.cat([patch_feat, context_feat], dim=-1)

    def forward(self, patch, context):
        fused = self.fused_features(patch, context)
        logits = self.base.head(fused)
        aux_logits = self.aux_head(fused) if self.with_aux else None
        return logits, aux_logits


class Task655Dataset(Dataset):
    def __init__(self, base_dataset, target_lookup):
        self.base_dataset = base_dataset
        self.target_lookup = target_lookup

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, index):
        item = dict(self.base_dataset[index])
        key = (str(item['file_id']), int(item['seg_idx']), int(item['prev_idx']))
        target = self.target_lookup.get(key, None)
        success_mask = 0.0
        failure_mask = 0.0
        success_weight = 0.0
        failure_weight = 0.0
        base_path_mask = 0.0
        base_action_id = -1
        prev_action_id = 0
        if target is not None:
            success_mask = float(target['success_mask'])
            failure_mask = float(target['failure_mask'])
            success_weight = float(target['success_weight'])
            failure_weight = float(target['failure_weight'])
            base_path_mask = 1.0
            base_action_id = int(target['base_action_id'])
            prev_action_id = int(target['prev_action_id'])
        item['success_subset'] = torch.tensor(success_mask, dtype=torch.float32)
        item['failure_subset'] = torch.tensor(failure_mask, dtype=torch.float32)
        item['success_weight'] = torch.tensor(success_weight, dtype=torch.float32)
        item['failure_weight'] = torch.tensor(failure_weight, dtype=torch.float32)
        item['base_path_mask'] = torch.tensor(base_path_mask, dtype=torch.float32)
        item['base_action_id_from_targets'] = torch.tensor(base_action_id, dtype=torch.long)
        item['prev_action_id_from_targets'] = torch.tensor(prev_action_id, dtype=torch.long)
        return item


def load_base_checkpoint(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    checkpoint = dict(checkpoint)
    checkpoint.setdefault('base_checkpoint', checkpoint_path)
    model = Task655Model(
        context_dim=int(checkpoint['context_dim']),
        nb_actions=int(checkpoint['nb_actions']),
        hidden_dim=int(checkpoint['hidden_dim']),
        dropout=float(checkpoint['dropout']),
        with_aux=False,
    ).to(device)
    model.base.load_state_dict(checkpoint['model_state'])
    model.eval()
    return checkpoint, model


def model_from_checkpoint(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    checkpoint = dict(checkpoint)
    checkpoint.setdefault('base_checkpoint', checkpoint_path)
    with_aux = bool(checkpoint.get('task655_variant_config', {}).get('mode') == 'aux')
    model = Task655Model(
        context_dim=int(checkpoint['context_dim']),
        nb_actions=int(checkpoint['nb_actions']),
        hidden_dim=int(checkpoint['hidden_dim']),
        dropout=float(checkpoint['dropout']),
        with_aux=with_aux,
    ).to(device)
    state = checkpoint['model_state']
    if any(key.startswith('base.') for key in state.keys()):
        model.load_state_dict(state)
    else:
        model.base.load_state_dict(state)
    model.eval()
    return checkpoint, model


def load_or_build_reference_summary(path):
    if not path or not os.path.isfile(path):
        return None
    with open(path, 'r', encoding='utf-8') as fid:
        return json.load(fid)


def build_target_payload(args):
    device = pick_device(args.device)
    checkpoint, base_model = load_base_checkpoint(args.base_checkpoint, device)
    dataset_payload = torch.load(args.dataset_path, map_location='cpu', weights_only=False)
    subset_info = subset_lists(dataset_payload, args.subset_manifest)
    evidence = case_evidence()
    subset_tag = 'smallval' if 'smallval' in subset_info['tag'] else 'smoke'
    target_rows = []
    target_lookup = {}
    success_stats = Counter()
    failure_stats = Counter()

    for file_id in sorted(set(subset_info['train_file_ids'] + subset_info['val_file_ids'])):
        file_entry = dataset_payload['files'][file_id]
        rollout = rollout_file(
            base_model.base,
            file_id,
            file_entry,
            dataset_payload['meta'],
            device,
            switch_cost=float(args.switch_cost),
            objective_name=checkpoint.get('objective', 'both'),
            objective_config=checkpoint.get('objective_config', {}),
            state_variant=checkpoint.get('state_variant', 'task640_base'),
            state_config=checkpoint.get('state_config', {}),
        )
        prev_action_id = 0
        prev_yaw_candidates_rad = np.asarray(file_entry['task640_prev_yaw_rad'], dtype=np.float32)
        for seg_pos, row in enumerate(rollout.rows):
            prev_yaw_deg = float(row['prev_yaw_deg'])
            prev_idx = previous_yaw_index(np.deg2rad(prev_yaw_deg), prev_yaw_candidates_rad)
            base_action = str(row['chosen_action'])
            base_action_id = int(row['chosen_action_id'])
            dist_deg = circular_deg_distance(action_yaw_deg(base_action, prev_yaw_deg), prev_yaw_deg)
            exact_key = case_key(subset_tag, file_id, row['segment_idx'], base_action)
            exact_success_votes = len(evidence['success_keys'].get(exact_key, []))
            exact_failure_votes = len(evidence['failure_keys'].get(exact_key, []))
            rule_success = success_rule(base_action, dist_deg, row['top1_hold_margin'], file_entry['ambiguity'][seg_pos])
            rule_failure = failure_rule(base_action, dist_deg, row['top1_hold_margin'], file_entry['ambiguity'][seg_pos])
            success_mask = 0
            failure_mask = 0
            success_weight = 0.0
            failure_weight = 0.0
            if exact_success_votes > exact_failure_votes and exact_success_votes > 0:
                success_mask = 1
                success_weight = 1.0
            elif exact_failure_votes > exact_success_votes and exact_failure_votes > 0:
                failure_mask = 1
                failure_weight = 1.0
            elif rule_success and not rule_failure:
                success_mask = 1
                success_weight = 0.75
            elif rule_failure and not rule_success:
                failure_mask = 1
                failure_weight = 0.75

            out_row = {
                'subset': subset_tag,
                'split': file_entry['split'],
                'file_id': file_id,
                'segment_idx': int(row['segment_idx']),
                'seg_pos': int(seg_pos),
                'prev_idx': int(prev_idx),
                'prev_action_id': int(prev_action_id),
                'previous_yaw_deg': prev_yaw_deg,
                'base_action': base_action,
                'base_action_id': base_action_id,
                'prev_vs_base_yaw_dist_deg': float(dist_deg),
                'top1_hold_margin': float(row['top1_hold_margin']),
                'top1_top2_margin': float(row['top1_top2_margin']),
                'ambiguity': float(file_entry['ambiguity'][seg_pos]),
                'exact_success_votes': int(exact_success_votes),
                'exact_failure_votes': int(exact_failure_votes),
                'rule_success': int(rule_success),
                'rule_failure': int(rule_failure),
                'success_mask': int(success_mask),
                'failure_mask': int(failure_mask),
                'success_weight': float(success_weight),
                'failure_weight': float(failure_weight),
            }
            target_rows.append(out_row)
            target_lookup[(str(file_id), int(seg_pos), int(prev_idx))] = {
                'success_mask': int(success_mask),
                'failure_mask': int(failure_mask),
                'success_weight': float(success_weight),
                'failure_weight': float(failure_weight),
                'base_action_id': int(base_action_id),
                'prev_action_id': int(prev_action_id),
                'segment_idx': int(row['segment_idx']),
                'base_action': base_action,
                'split': file_entry['split'],
            }
            if success_mask:
                success_stats[(file_entry['split'], base_action)] += 1
            if failure_mask:
                failure_stats[(file_entry['split'], base_action)] += 1
            prev_action_id = base_action_id

    success_rows = []
    for (split_name, base_action), count in sorted(success_stats.items()):
        success_rows.append({'split': split_name, 'base_action': base_action, 'count': int(count)})
    failure_rows = []
    for (split_name, base_action), count in sorted(failure_stats.items()):
        failure_rows.append({'split': split_name, 'base_action': base_action, 'count': int(count)})

    summary = {
        'task': 'task655',
        'purpose': 'External success/failure subset target build from task652/task654 analysis cases.',
        'subset_tag': subset_info['tag'],
        'dataset_path': args.dataset_path,
        'base_checkpoint': args.base_checkpoint,
        'switch_cost': float(args.switch_cost),
        'success_subset_definition': {
            'exact_success': 'Exact external success cases from task652/task654 case CSVs.',
            'rule_success': 'yaw_0 in 15-45deg, yaw_m30 in 15-75deg, yaw_m90 in 45-120deg, yaw_p30 in 15-75deg, yaw_p60 in 45-75deg with top1_hold_margin < 0.01.',
        },
        'failure_subset_definition': {
            'exact_failure': 'Exact external failure cases from task652/task654 case CSVs.',
            'rule_failure': 'yaw_p90 always; yaw_m90 at <15deg or >=120deg; yaw_p60 at <=45deg or >=120deg; yaw_p30 at >=120deg.',
        },
        'case_rule_stats': evidence['rule_stats'],
        'num_target_rows': len(target_rows),
        'success_subset_count': int(sum(int(row['success_mask']) for row in target_rows)),
        'failure_subset_count': int(sum(int(row['failure_mask']) for row in target_rows)),
        'neutral_count': int(sum(int((not row['success_mask']) and (not row['failure_mask'])) for row in target_rows)),
        'success_subset_positive_ratio': float(np.mean([int(row['success_mask']) for row in target_rows])) if target_rows else 0.0,
        'failure_subset_positive_ratio': float(np.mean([int(row['failure_mask']) for row in target_rows])) if target_rows else 0.0,
        'train_success_count': int(sum(int(row['success_mask']) for row in target_rows if row['split'] == 'train')),
        'val_success_count': int(sum(int(row['success_mask']) for row in target_rows if row['split'] == 'val')),
        'train_failure_count': int(sum(int(row['failure_mask']) for row in target_rows if row['split'] == 'train')),
        'val_failure_count': int(sum(int(row['failure_mask']) for row in target_rows if row['split'] == 'val')),
    }

    ensure_dir(os.path.dirname(args.output_path))
    torch.save({
        'task': 'task655',
        'subset_tag': subset_info['tag'],
        'dataset_path': args.dataset_path,
        'base_checkpoint': args.base_checkpoint,
        'switch_cost': float(args.switch_cost),
        'target_rows': target_rows,
        'target_lookup': target_lookup,
        'summary': summary,
    }, args.output_path)
    with open(args.summary_json, 'w', encoding='utf-8') as fid:
        json.dump(summary, fid, indent=2)
    with open(args.summary_md, 'w', encoding='utf-8') as fid:
        fid.write('# Task655 Target Build\n\n')
        for key in ['subset_tag', 'dataset_path', 'base_checkpoint', 'switch_cost', 'success_subset_count', 'failure_subset_count', 'train_success_count', 'val_success_count', 'train_failure_count', 'val_failure_count']:
            fid.write(f'- {key}: `{summary[key]}`\n')
        fid.write(f'- success_rule_purity: `{summary["case_rule_stats"]["success_rule_purity"]:.6f}`\n')
        fid.write(f'- failure_rule_purity: `{summary["case_rule_stats"]["failure_rule_purity"]:.6f}`\n')
        fid.write(f'- success_subset_definition: `{summary["success_subset_definition"]["rule_success"]}`\n')
        fid.write(f'- failure_subset_definition: `{summary["failure_subset_definition"]["rule_failure"]}`\n')
    write_csv(args.target_rows_csv, target_rows, list(target_rows[0].keys()) if target_rows else ['subset'])
    write_csv(args.success_stats_csv, success_rows, ['split', 'base_action', 'count'])
    write_csv(args.failure_stats_csv, failure_rows, ['split', 'base_action', 'count'])
    print(json.dumps(summary, indent=2))


class MetricTracker:
    def __init__(self):
        self.best_seld = None
        self.best_state = None
        self.best_epoch = 0
        self.best_summary = None


def make_model_from_base_checkpoint(base_checkpoint, with_aux, device):
    checkpoint = torch.load(base_checkpoint, map_location='cpu')
    model = Task655Model(
        context_dim=int(checkpoint['context_dim']),
        nb_actions=int(checkpoint['nb_actions']),
        hidden_dim=int(checkpoint['hidden_dim']),
        dropout=float(checkpoint['dropout']),
        with_aux=with_aux,
    ).to(device)
    model.base.load_state_dict(checkpoint['model_state'])
    return checkpoint, model


def local_adjusted_scores(model, patch, context, aux_scale):
    logits, aux_logits = model(patch, context)
    score = logits[0].detach().cpu().numpy().astype(np.float32)
    aux_prob = None
    if aux_logits is not None:
        aux_prob = float(torch.sigmoid(aux_logits[0, 0]).item())
        score = np.array(score, copy=True)
        score[0] += float(aux_scale) * max(aux_prob - 0.5, 0.0) * 2.0
    return score, aux_prob


def rollout_file_task655(model, file_id, file_entry, meta, device, switch_cost, objective_name, objective_config, state_variant, state_config, variant_cfg):
    model.eval()
    action_meta = action_meta_from_dataset(meta)
    prev_yaw_candidates_rad = np.asarray(file_entry['task640_prev_yaw_rad'], dtype=np.float32)
    nb_bins = int(meta['nb_bins'])
    bin_step_deg = float(meta['bin_step_deg'])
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
    aux_probs = []

    for seg_idx in range(int(file_entry['task640_patch'].shape[0])):
        prev_idx = previous_yaw_index(prev_yaw_rad, prev_yaw_candidates_rad)
        patch = torch.from_numpy(np.asarray(file_entry['task640_patch'][seg_idx], dtype=np.float32)).unsqueeze(0).to(device)
        context_np = build_context_vector(
            file_entry,
            seg_idx,
            prev_idx,
            meta,
            state_variant=state_variant,
            state_config=state_config,
        )
        context = torch.from_numpy(context_np).unsqueeze(0).to(device)
        with torch.no_grad():
            score, aux_prob = local_adjusted_scores(model, patch, context, float(variant_cfg.get('aux_scale', 0.0)))
        penalized = np.array(score, copy=True)
        for action_id in range(len(action_meta['names'])):
            if action_id != prev_action_id:
                penalized[action_id] -= float(switch_cost)
        action_id = int(np.argmax(penalized))
        yaw_rad, yaw_deg, yaw_bin = apply_absolute_action(action_id, prev_yaw_rad, action_meta, bin_step_deg, nb_bins)
        target_action = int(file_entry['task640_teacher_top1_action'][seg_idx, prev_idx])
        teacher_top1_margin = float(file_entry['task640_teacher_top1_margin'][seg_idx, prev_idx])
        teacher_top1_hold_margin = float(file_entry['task640_teacher_top1_hold_margin'][seg_idx, prev_idx])
        teacher_hold_nb = int(file_entry['task640_hold_near_best'][seg_idx, prev_idx])
        teacher_ambiguity_now = float(file_entry['ambiguity'][seg_idx])
        target_yaw_ref, _, target_yaw_bin_ref = apply_absolute_action(
            target_action,
            float(file_entry['task640_prev_yaw_rad'][prev_idx]),
            action_meta,
            bin_step_deg,
            nb_bins,
        )
        prob = np.exp(score - float(np.max(score)))
        prob = prob / (float(np.sum(prob)) + EPS)
        entropy = float(-(prob * np.log2(prob + EPS)).sum())
        row = {
            'file_id': file_id,
            'segment_idx': int(file_entry['segment_idx'][seg_idx]),
            'start_label_frame': int(file_entry['start_label_frame'][seg_idx]),
            'start_time_s': float(file_entry['start_time_s'][seg_idx]),
            'duration_frames': int(file_entry['duration_frames'][seg_idx]),
            'prev_yaw_deg': float(np.rad2deg(prev_yaw_rad)),
            'prev_yaw_bin': int(file_entry['task640_prev_yaw_bin'][prev_idx]),
            'chosen_action_id': int(action_id),
            'chosen_action': action_meta['names'][action_id],
            'target_action_id': int(target_action),
            'target_action': action_meta['names'][target_action],
            'yaw_rad': float(yaw_rad),
            'yaw_deg': float(yaw_deg),
            'yaw_bin': int(yaw_bin),
            'target_yaw_rad': float(target_yaw_ref),
            'target_yaw_deg': float(np.rad2deg(target_yaw_ref)),
            'target_yaw_bin': int(target_yaw_bin_ref),
            'top1_top2_margin': teacher_top1_margin,
            'top1_hold_margin': teacher_top1_hold_margin,
            'hold_near_best': teacher_hold_nb,
            'conditional_hold_activation': 0,
            'pred_entropy': entropy,
            'aux_prob': aux_prob,
        }
        for action_name, action_score in zip(action_meta['names'], score.tolist()):
            row[f'score_{action_name}'] = float(action_score)
        rows.append(row)
        pred_action_ids.append(action_id)
        target_action_ids.append(target_action)
        pred_yaw_rad.append(float(yaw_rad))
        target_yaw_rad.append(float(file_entry['teacher_yaw_rad'][seg_idx]))
        pred_yaw_bins.append(int(yaw_bin))
        target_yaw_bins.append(int(file_entry['teacher_yaw_bin'][seg_idx]))
        pred_entropy.append(entropy)
        pred_scores.append(np.asarray(score, dtype=np.float32))
        teacher_utility_raw.append(np.asarray(file_entry['task640_action_utilities_raw'][seg_idx, prev_idx], dtype=np.float32))
        teacher_margin.append(teacher_top1_margin)
        teacher_hold_margin.append(teacher_top1_hold_margin)
        teacher_hold_near_best.append(teacher_hold_nb)
        teacher_hold_activation.append(0)
        teacher_top2_action_ids.append(int(file_entry['task640_teacher_top2_action'][seg_idx, prev_idx]))
        teacher_best_gain.append(float(file_entry['task640_best_gain'][seg_idx, prev_idx]))
        teacher_ambiguity.append(teacher_ambiguity_now)
        teacher_prev_yaw_distance_bins.append(0.0)
        aux_probs.append(aux_prob if aux_prob is not None else 0.0)
        prev_action_id = action_id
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
    result.aux_probs = aux_probs
    return result


def activation_metrics(model, dataset_payload, target_payload, device, switch_cost, variant_cfg, state_variant, state_config):
    model.eval()
    target_rows = target_payload['target_rows']
    files = dataset_payload['files']
    rows = []
    succ_total = succ_hit = fail_total = fail_hit = 0
    file_agg = defaultdict(lambda: {'success_total': 0, 'success_hit': 0, 'failure_total': 0, 'failure_hit': 0})
    for row in target_rows:
        file_id = row['file_id']
        file_entry = files[file_id]
        seg_pos = int(row['seg_pos'])
        prev_idx = int(row['prev_idx'])
        prev_action_id = int(row['prev_action_id'])
        patch = torch.from_numpy(np.asarray(file_entry['task640_patch'][seg_pos], dtype=np.float32)).unsqueeze(0).to(device)
        context_np = build_context_vector(file_entry, seg_pos, prev_idx, dataset_payload['meta'], state_variant=state_variant, state_config=state_config)
        context = torch.from_numpy(context_np).unsqueeze(0).to(device)
        with torch.no_grad():
            score, aux_prob = local_adjusted_scores(model, patch, context, float(variant_cfg.get('aux_scale', 0.0)))
        penalized = np.array(score, copy=True)
        for action_id in range(len(ACTION_NAMES)):
            if action_id != prev_action_id:
                penalized[action_id] -= float(switch_cost)
        chosen_action = int(np.argmax(penalized))
        chose_hold = int(chosen_action == 0)
        out = dict(row)
        out['aux_prob'] = '' if aux_prob is None else float(aux_prob)
        out['locally_chosen_action_id'] = chosen_action
        out['locally_chosen_action'] = ACTION_NAMES[chosen_action]
        out['locally_chose_hold'] = chose_hold
        rows.append(out)
        if int(row['success_mask']) == 1:
            succ_total += 1
            succ_hit += chose_hold
            file_agg[file_id]['success_total'] += 1
            file_agg[file_id]['success_hit'] += chose_hold
        if int(row['failure_mask']) == 1:
            fail_total += 1
            fail_hit += chose_hold
            file_agg[file_id]['failure_total'] += 1
            file_agg[file_id]['failure_hit'] += chose_hold
    return {
        'success_subset_hit_rate': float(succ_hit / max(succ_total, 1)),
        'failure_subset_false_activation_rate': float(fail_hit / max(fail_total, 1)),
        'success_subset_count': int(succ_total),
        'failure_subset_count': int(fail_total),
        'activation_rows': rows,
        'file_agg': file_agg,
    }


def train_or_eval_variant(args, evaluate_only=False):
    variant_cfg = dict(VARIANT_CONFIGS[args.variant])
    device = pick_device(args.device)
    target_payload = torch.load(args.target_payload_path, map_location='cpu', weights_only=False)
    dataset_payload = torch.load(args.dataset_path, map_location='cpu', weights_only=False)
    objective_cfg = variant_defaults('both')
    objective_cfg['objective_name'] = 'both'
    objective_cfg['utility_temperature'] = float(args.utility_temperature)
    state_variant = 'task640_base'
    state_cfg = {'description': 'task640v2_both baseline state', 'feature_groups': ['patch', 'obs', 'dir_hist', 'current_delta', 'prev_context'], 'feature_notes': ['State kept identical to task640v2_both.']}

    if evaluate_only or variant_cfg['mode'] == 'reference':
        checkpoint_path = args.base_checkpoint
        ckpt, model = model_from_checkpoint(checkpoint_path, device) if checkpoint_path.endswith('.pt') and 'task655_' in checkpoint_path else load_base_checkpoint(checkpoint_path, device)
        if not isinstance(model, Task655Model):
            raise RuntimeError('unexpected model type')
        train_history = []
    else:
        base_ckpt, model = make_model_from_base_checkpoint(args.base_checkpoint, with_aux=(variant_cfg['mode'] == 'aux'), device=device)
        if variant_cfg.get('freeze_base', False):
            for param in model.base.parameters():
                param.requires_grad = False
        train_dataset = Task655Dataset(
            Task640FlatDataset(
                dataset_payload,
                split_name='train',
                utility_temperature=args.utility_temperature,
                objective_name='both',
                objective_config=objective_cfg,
                state_variant=state_variant,
                state_config=state_cfg,
            ),
            target_payload['target_lookup'],
        )
        val_dataset = Task655Dataset(
            Task640FlatDataset(
                dataset_payload,
                split_name='val',
                utility_temperature=args.utility_temperature,
                objective_name='both',
                objective_config=objective_cfg,
                state_variant=state_variant,
                state_config=state_cfg,
            ),
            target_payload['target_lookup'],
        )
        train_loader = DataLoader(train_dataset, batch_size=int(args.batch_size), shuffle=True, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=int(args.batch_size), shuffle=False, num_workers=0) if len(val_dataset) > 0 else None
        optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=float(variant_cfg.get('lr', args.lr)), weight_decay=float(args.weight_decay))
        tracker = MetricTracker()
        train_history = []
        for epoch in range(1, int(args.max_epochs) + 1):
            model.train()
            epoch_stats = defaultdict(float)
            n_items = 0
            for batch in train_loader:
                patch = batch['patch'].to(device).float()
                context = batch['context'].to(device).float()
                target_prob = batch['target_prob'].to(device).float()
                target_top1 = batch['target_top1'].to(device)
                utility_raw = batch['utility_raw'].to(device).float()
                hold_activation = batch['hold_activation'].to(device).float()
                success_subset = batch['success_subset'].to(device).float()
                success_weight = batch['success_weight'].to(device).float()
                failure_subset = batch['failure_subset'].to(device).float()
                failure_weight = batch['failure_weight'].to(device).float()
                optimizer.zero_grad()
                logits, aux_logits = model(patch, context)
                base_weights = compute_sample_weights(hold_near_best=hold_activation, hold_near_best_weight=1.0).to(device)
                loss_pref = compute_weighted_preference_loss(logits, target_prob, base_weights)
                loss_rank, _ = compute_weighted_hold_aware_ranking_loss(
                    logits=logits,
                    utility_raw=utility_raw,
                    hold_near_best=hold_activation,
                    sample_weights=base_weights,
                    ranking_margin=float(objective_cfg['ranking_margin']),
                    hold_bad_gap=float(objective_cfg['hold_bad_gap']),
                    bad_gap=float(objective_cfg['bad_gap']),
                ) if float(objective_cfg['ranking_weight']) > 0.0 else (logits.new_tensor(0.0), {})
                subset_weight = float(variant_cfg.get('subset_extra_weight', 0.0))
                subset_gap_weight = float(variant_cfg.get('subset_gap_weight', 0.0))
                subset_sample_weights = success_subset * torch.clamp(success_weight, min=0.0)
                loss_subset_rank, _ = compute_weighted_subset_hold_refine_ranking_loss(
                    logits=logits,
                    utility_raw=utility_raw,
                    subset_mask=success_subset,
                    sample_weights=subset_sample_weights,
                    ranking_margin=float(objective_cfg['ranking_margin']),
                    hold_bad_gap=float(objective_cfg['hold_bad_gap']),
                    bad_gap=float(objective_cfg['bad_gap']),
                ) if subset_weight > 0.0 else (logits.new_tensor(0.0), {})
                loss_subset_gap, _ = compute_hold_tie_loss(
                    logits=logits,
                    target_top1=target_top1,
                    hold_near_best=success_subset,
                    sample_weights=subset_sample_weights,
                    tie_margin=float(variant_cfg.get('subset_gap_margin', 0.04)),
                ) if subset_gap_weight > 0.0 else (logits.new_tensor(0.0), {})
                loss_aux = logits.new_tensor(0.0)
                if aux_logits is not None:
                    labels = success_subset
                    label_mask = ((success_subset + failure_subset) > 0.5).float()
                    aux_weights = torch.where(success_subset > 0.5, torch.clamp(success_weight, min=0.0), torch.clamp(failure_weight, min=0.0))
                    raw = F.binary_cross_entropy_with_logits(aux_logits.squeeze(-1), labels, reduction='none')
                    denom = torch.clamp((label_mask * aux_weights).sum(), min=1.0)
                    loss_aux = torch.sum(raw * label_mask * aux_weights) / denom
                loss = (
                    loss_pref
                    + float(objective_cfg['ranking_weight']) * loss_rank
                    + subset_weight * loss_subset_rank
                    + subset_gap_weight * loss_subset_gap
                    + float(variant_cfg.get('aux_weight', 0.0)) * loss_aux
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                bs = int(patch.shape[0])
                n_items += bs
                epoch_stats['loss'] += float(loss.item()) * bs
                epoch_stats['loss_pref'] += float(loss_pref.item()) * bs
                epoch_stats['loss_rank'] += float(loss_rank.item()) * bs
                epoch_stats['loss_subset_rank'] += float(loss_subset_rank.item()) * bs
                epoch_stats['loss_subset_gap'] += float(loss_subset_gap.item()) * bs
                epoch_stats['loss_aux'] += float(loss_aux.item()) * bs
            denom = max(n_items, 1)
            for key in list(epoch_stats.keys()):
                epoch_stats[key] /= denom
            selection = evaluate_variant(
                model=model,
                checkpoint_meta=base_ckpt,
                dataset_payload=dataset_payload,
                target_payload=target_payload,
                device=device,
                switch_cost_sweep=args.switch_cost_sweep,
                teacher_task_id=args.teacher_task_id,
                variant_tag=f'task655_{args.variant}',
                job_id=f'{args.job_id}_ep{epoch}',
                eval_dir_root=args.eval_dir,
                refs=compare_refs(
                    'smallval8' if 'smallval' in target_payload['subset_tag'] else 'smoke',
                    args.task634_ref_summary,
                    args.task635_ref_summary,
                    args.task636_ref_summary,
                    args.task639v3_ref_summary,
                    args.task640v3_ref_summary,
                    args.task640v2_ref_summary,
                ),
                objective_cfg=objective_cfg,
                state_variant=state_variant,
                state_config=state_cfg,
                variant_cfg=variant_cfg,
            )
            train_history.append({'epoch': epoch, 'train': dict(epoch_stats), 'selection': selection})
            seld = float(selection['induced_seld']['SELD'])
            if tracker.best_seld is None or seld < tracker.best_seld:
                tracker.best_seld = seld
                tracker.best_epoch = epoch
                tracker.best_state = copy.deepcopy(model.state_dict())
                tracker.best_summary = selection
            print(f'epoch {epoch} selection_seld={seld:.6f}')
        ckpt = base_ckpt
        model.load_state_dict(tracker.best_state)
        checkpoint_path = os.path.join(args.model_dir, 'best.pt')
        ensure_dir(args.model_dir)
        torch.save({
            'variant': f'task655_{args.variant}',
            'objective': 'both',
            'job_id': args.job_id,
            'teacher_task_id': str(args.teacher_task_id),
            'dataset_path': args.dataset_path,
            'hidden_dim': int(ckpt['hidden_dim']),
            'dropout': float(ckpt['dropout']),
            'context_dim': int(ckpt['context_dim']),
            'nb_actions': int(ckpt['nb_actions']),
            'utility_temperature': float(args.utility_temperature),
            'objective_config': objective_cfg,
            'state_variant': state_variant,
            'state_config': state_cfg,
            'state_description': state_cfg['description'],
            'state_feature_groups': list(state_cfg['feature_groups']),
            'state_feature_notes': list(state_cfg['feature_notes']),
            'loss_description': 'task640v2_both objective + task655 subset-specific correction target',
            'best_epoch': int(tracker.best_epoch),
            'base_checkpoint': args.base_checkpoint,
            'task655_variant': args.variant,
            'task655_variant_config': variant_cfg,
            'model_state': model.state_dict(),
        }, checkpoint_path)
        with open(os.path.join(args.model_dir, 'history.json'), 'w', encoding='utf-8') as fid:
            json.dump(train_history, fid, indent=2)

    checkpoint, model = model_from_checkpoint(checkpoint_path if not evaluate_only and variant_cfg['mode'] != 'reference' else args.base_checkpoint, device)
    final_summary = evaluate_variant(
        model=model,
        checkpoint_meta=checkpoint,
        dataset_payload=dataset_payload,
        target_payload=target_payload,
        device=device,
        switch_cost_sweep=args.switch_cost_sweep,
        teacher_task_id=args.teacher_task_id,
        variant_tag=f'task655_{args.variant}',
        job_id=args.job_id,
        eval_dir_root=args.eval_dir,
        refs=compare_refs(
            'smallval8' if 'smallval' in target_payload['subset_tag'] else 'smoke',
            args.task634_ref_summary,
            args.task635_ref_summary,
            args.task636_ref_summary,
            args.task639v3_ref_summary,
            args.task640v3_ref_summary,
            args.task640v2_ref_summary,
        ),
        objective_cfg=objective_cfg,
        state_variant=state_variant,
        state_config=state_cfg,
        variant_cfg=variant_cfg,
    )
    with open(args.summary_json, 'w', encoding='utf-8') as fid:
        json.dump(final_summary, fid, indent=2)
    save_markdown_summary(args.summary_md, final_summary)
    return final_summary


def evaluate_variant(model, checkpoint_meta, dataset_payload, target_payload, device, switch_cost_sweep, teacher_task_id, variant_tag, job_id, eval_dir_root, refs, objective_cfg, state_variant, state_config, variant_cfg):
    subset_info = load_subset_manifest('policy_datasets/subsets/task63_smallval8_subset.json' if 'smallval' in target_payload['subset_tag'] else 'policy_datasets/subsets/task63_smoke_subset.json')
    subset_file_ids = subset_info['all_file_ids'] if subset_info else split_file_ids(dataset_payload, split_name='val')
    action_set = list(dataset_payload['meta']['task640_action_names'])
    best = None
    best_seld = None
    best_switch = None
    eval_dir = os.path.join(eval_dir_root, f'{variant_tag}_{job_id}')
    rollout_root = os.path.join(os.getcwd(), 'teacher_actions', 'policy_rollouts', f'{variant_tag}_{job_id}')
    ensure_dir(eval_dir)
    ensure_dir(rollout_root)

    for sc in parse_float_sweep(0.005, switch_cost_sweep):
        suffix = switch_cost_suffix(sc)
        rollout_dir = os.path.join(rollout_root, suffix)
        ensure_dir(rollout_dir)
        for name in glob.glob(os.path.join(rollout_dir, '*.csv')):
            os.remove(name)
        rollout_results = []
        for file_id in subset_file_ids:
            rollout_results.append(rollout_file_task655(
                model,
                file_id,
                dataset_payload['files'][file_id],
                dataset_payload['meta'],
                device,
                switch_cost=float(sc),
                objective_name='both',
                objective_config=objective_cfg,
                state_variant=state_variant,
                state_config=state_config,
                variant_cfg=variant_cfg,
            ))
        export_rollouts(rollout_dir, rollout_results)
        induced_output_dir = os.path.join(os.getcwd(), 'results_audio', f'{variant_tag}_{job_id}_induced', suffix)
        induced = evaluate_induced_seld_from_rollout_dir(
            rollout_dir=rollout_dir,
            evaluator_task_id=str(teacher_task_id),
            evaluator_job_id='oracle612',
            device=device,
            subset_file_ids=subset_file_ids,
            subset_tag='smallval8' if 'smallval' in target_payload['subset_tag'] else 'smoke',
            oracle_suffix_tag=f'{variant_tag}_{job_id}_{suffix}',
            force_rebuild=True,
            induced_output_dir=induced_output_dir,
        )
        imitation_metrics = summarize_rollouts(
            rollout_results,
            dataset_payload['meta'],
            objective_name='both',
            objective_config=objective_cfg,
            utility_temperature=float(objective_cfg.get('utility_temperature', 0.25)),
        )
        target_metrics = activation_metrics(
            model,
            dataset_payload,
            target_payload,
            device,
            switch_cost=float(sc),
            variant_cfg=variant_cfg,
            state_variant=state_variant,
            state_config=state_config,
        )
        comparison_gaps = build_gaps(induced, refs)
        payload = {
            'variant': variant_tag,
            'checkpoint': checkpoint_meta.get('base_checkpoint', ''),
            'dataset_path': target_payload['dataset_path'],
            'teacher_task_id': str(teacher_task_id),
            'subset_manifest': target_payload['subset_tag'],
            'subset_tag': target_payload['subset_tag'],
            'rollout_dir': rollout_dir,
            'rollout_dir_root': rollout_root,
            'action_set': action_set,
            'state_variant': state_variant,
            'state_description': state_config['description'],
            'state_feature_groups': list(state_config['feature_groups']),
            'state_feature_notes': list(state_config['feature_notes']),
            'loss_description': 'task640v2_both + task655 subset-specific correction target',
            'objective': 'both',
            'objective_config': objective_cfg,
            'imitation_metrics': imitation_metrics,
            'induced_seld': induced,
            'comparison_refs': refs,
            'comparison_gaps': comparison_gaps,
            'task655_variant': variant_tag,
            'task655_variant_config': variant_cfg,
            'success_subset_hit_rate': target_metrics['success_subset_hit_rate'],
            'failure_subset_false_activation_rate': target_metrics['failure_subset_false_activation_rate'],
            'success_subset_count': target_metrics['success_subset_count'],
            'failure_subset_count': target_metrics['failure_subset_count'],
            'activation_breakdown_rows': target_metrics['activation_rows'],
            'activation_breakdown_by_file': {
                file_id: {
                    'success_total': int(values['success_total']),
                    'success_hit': int(values['success_hit']),
                    'failure_total': int(values['failure_total']),
                    'failure_hit': int(values['failure_hit']),
                }
                for file_id, values in target_metrics['file_agg'].items()
            },
            'switch_cost': float(sc),
            'best_switch_cost_by_induced_seld': None,
            'hold_selection_diagnosis': 'task655 subset-specific correction evaluation',
            'recommended_for_task64': False,
            'candidate_for_task64': False,
            'deprecated': False,
            'experiment_purpose': 'task655 subset-specific external-success target refinement on top of task640v2_both',
            'current_hypothesis': 'Directly targeting external-success subset may recover useful hold decisions without global hold boost.',
            'interpretation': variant_cfg['description'],
        }
        seld = float(induced['SELD'])
        if best_seld is None or seld < best_seld:
            best_seld = seld
            best_switch = float(sc)
            best = payload
    best['best_switch_cost_by_induced_seld'] = switch_cost_suffix(best_switch)
    return best


def package_results(args):
    variants = [token.strip() for token in str(args.variants).split() if token.strip()]
    smoke_rows = []
    comparison_rows = []
    activation_rows = []
    file_rows = []
    promoted_variant = None
    base_ref_path = default_paths('smoke', args.teacher_task_id)['task640v2_ref']
    base_ref = load_or_build_reference_summary(base_ref_path)
    smoke_gate = float(base_ref['induced_seld']['SELD']) if base_ref else None
    lag_gate = float(base_ref['comparison_gaps']['gap_to_lag_prev_teacher_SELD']) if base_ref else None

    for variant in variants:
        smoke_summary_path = os.path.join(os.getcwd(), 'policy_eval', f'task655_{variant}_{variant}_smoke_t{args.teacher_task_id}', 'summary.json')
        if not os.path.isfile(smoke_summary_path):
            continue
        with open(smoke_summary_path, 'r', encoding='utf-8') as fid:
            summary = json.load(fid)
        row = {
            'variant': variant,
            'split': 'smoke',
            'induced_seld': float(summary['induced_seld']['SELD']),
            'hold_ratio': float(summary['imitation_metrics']['hold_ratio']),
            'switch_rate': float(summary['imitation_metrics']['switch_rate']),
            'final_absolute_yaw_mae': float(summary['imitation_metrics']['final_absolute_yaw_sequence_mae']),
            'gap_to_lag_prev_teacher': float(summary['comparison_gaps'].get('gap_to_lag_prev_teacher_SELD', 0.0)),
            'gap_to_task640v2_both': float(summary['comparison_gaps'].get('gap_to_task640v2_SELD', 0.0)),
            'hold_near_best_hold_chosen_ratio': float(summary['imitation_metrics'].get('hold_near_best_hold_chosen_ratio') or 0.0),
            'success_subset_hit_rate': float(summary.get('success_subset_hit_rate', 0.0)),
            'failure_subset_false_activation_rate': float(summary.get('failure_subset_false_activation_rate', 0.0)),
        }
        smoke_rows.append(row)
        comparison_rows.append(dict(row))
        for file_id, per_file in summary['imitation_metrics']['per_file'].items():
            act = summary.get('activation_breakdown_by_file', {}).get(file_id, {})
            file_rows.append({
                'variant': variant,
                'split': 'smoke',
                'file_id': file_id,
                'induced_seld': float(summary['induced_seld']['SELD']),
                'hold_ratio': float(per_file['hold_ratio']),
                'switch_rate': float(per_file['switch_rate']),
                'final_absolute_yaw_mae': float(per_file['final_absolute_yaw_sequence_mae']),
                'success_total': int(act.get('success_total', 0)),
                'success_hit': int(act.get('success_hit', 0)),
                'failure_total': int(act.get('failure_total', 0)),
                'failure_hit': int(act.get('failure_hit', 0)),
            })
        for item in summary.get('activation_breakdown_rows', []):
            item = dict(item)
            item['variant'] = variant
            activation_rows.append(item)

    smoke_rows.sort(key=lambda row: row['induced_seld'])
    write_csv(os.path.join(os.getcwd(), 'policy_eval', 'task655_sweep', 'smoke_results.csv'), smoke_rows, list(smoke_rows[0].keys()) if smoke_rows else ['variant'])

    eligible = []
    for row in smoke_rows:
        if row['variant'] == 'base_reference':
            continue
        if smoke_gate is None:
            continue
        if row['induced_seld'] <= smoke_gate and row['gap_to_lag_prev_teacher'] <= lag_gate and row['hold_ratio'] > 0.0 and row['hold_ratio'] < 0.4 and row['success_subset_hit_rate'] > 0.0 and row['failure_subset_false_activation_rate'] <= 0.35:
            eligible.append(row)
    if eligible:
        promoted_variant = eligible[0]['variant']
    promo_payload = {
        'base_smoke_seld': smoke_gate,
        'base_gap_to_lag_prev_teacher': lag_gate,
        'eligible_variants': eligible,
        'promoted_variant': promoted_variant,
    }
    ensure_dir(os.path.join(os.getcwd(), 'policy_eval', 'task655_sweep'))
    with open(os.path.join(os.getcwd(), 'policy_eval', 'task655_sweep', 'promotion_decision.json'), 'w', encoding='utf-8') as fid:
        json.dump(promo_payload, fid, indent=2)

    smallval_rows = []
    if promoted_variant:
        smallval_summary_path = os.path.join(os.getcwd(), 'policy_eval', f'task655_{promoted_variant}_{promoted_variant}_smallval_t{args.teacher_task_id}', 'summary.json')
        if os.path.isfile(smallval_summary_path):
            with open(smallval_summary_path, 'r', encoding='utf-8') as fid:
                summary = json.load(fid)
            row = {
                'variant': promoted_variant,
                'split': 'smallval',
                'induced_seld': float(summary['induced_seld']['SELD']),
                'hold_ratio': float(summary['imitation_metrics']['hold_ratio']),
                'switch_rate': float(summary['imitation_metrics']['switch_rate']),
                'final_absolute_yaw_mae': float(summary['imitation_metrics']['final_absolute_yaw_sequence_mae']),
                'gap_to_lag_prev_teacher': float(summary['comparison_gaps'].get('gap_to_lag_prev_teacher_SELD', 0.0)),
                'gap_to_task640v2_both': float(summary['comparison_gaps'].get('gap_to_task640v2_SELD', 0.0)),
                'success_subset_hit_rate': float(summary.get('success_subset_hit_rate', 0.0)),
                'failure_subset_false_activation_rate': float(summary.get('failure_subset_false_activation_rate', 0.0)),
            }
            smallval_rows.append(row)
            comparison_rows.append(dict(row))
            for item in summary.get('activation_breakdown_rows', []):
                item = dict(item)
                item['variant'] = promoted_variant
                activation_rows.append(item)
        write_csv(os.path.join(os.getcwd(), 'policy_eval', 'task655_sweep', 'smallval_results.csv'), smallval_rows, list(smallval_rows[0].keys()) if smallval_rows else ['variant'])
    else:
        with open(os.path.join(os.getcwd(), 'policy_eval', 'task655_sweep', 'smallval_results.csv'), 'w', encoding='utf-8') as fid:
            fid.write('variant,status,reason\n<none>,skipped,no candidate satisfied smoke promotion rule\n')

    # target stats
    target_smoke_path = os.path.join(os.getcwd(), 'results_l2', 'task655_subset_targets', f'smoke_t{args.teacher_task_id}', 'summary.json')
    target_smallval_path = os.path.join(os.getcwd(), 'results_l2', 'task655_subset_targets', f'smallval_t{args.teacher_task_id}', 'summary.json')
    target_smoke = load_or_build_reference_summary(target_smoke_path)
    target_smallval = load_or_build_reference_summary(target_smallval_path)
    smoke_success_csv = os.path.join(os.getcwd(), 'results_l2', 'task655_subset_targets', f'smoke_t{args.teacher_task_id}', 'success_subset_stats.csv')
    smoke_failure_csv = os.path.join(os.getcwd(), 'results_l2', 'task655_subset_targets', f'smoke_t{args.teacher_task_id}', 'failure_subset_stats.csv')
    package_dir = os.path.join(os.getcwd(), 'results_l2', 'task655_package')
    ensure_dir(package_dir)
    if os.path.isfile(smoke_success_csv):
        os.system(f'cp {smoke_success_csv} {os.path.join(package_dir, "success_subset_stats.csv")}')
    if os.path.isfile(smoke_failure_csv):
        os.system(f'cp {smoke_failure_csv} {os.path.join(package_dir, "failure_subset_stats.csv")}')
    write_csv(os.path.join(package_dir, 'comparison.csv'), comparison_rows, list(comparison_rows[0].keys()) if comparison_rows else ['variant'])
    write_csv(os.path.join(package_dir, 'activation_breakdown.csv'), activation_rows, list(activation_rows[0].keys()) if activation_rows else ['variant'])
    write_csv(os.path.join(package_dir, 'file_level_leaderboard.csv'), file_rows, list(file_rows[0].keys()) if file_rows else ['variant'])

    base_hold_ratio = float(base_ref['imitation_metrics']['hold_ratio']) if base_ref else 0.0
    best_smoke = smoke_rows[0] if smoke_rows else None
    summary = {
        'task': 'task655',
        'purpose': 'Subset-specific correction target based on external success/failure cases from task652/task654.',
        'variants': variants,
        'smoke_results': smoke_rows,
        'smallval_results': smallval_rows,
        'promotion_decision': promo_payload,
        'success_subset_definition': target_smoke['success_subset_definition'] if target_smoke else {},
        'failure_subset_definition': target_smoke['failure_subset_definition'] if target_smoke else {},
        'smoke_target_summary': target_smoke,
        'smallval_target_summary': target_smallval,
        'base_reference_smoke_seld': smoke_gate,
        'base_reference_smoke_hold_ratio': base_hold_ratio,
        'best_smoke_variant': best_smoke['variant'] if best_smoke else None,
        'best_smoke_induced_seld': best_smoke['induced_seld'] if best_smoke else None,
        'best_smoke_success_subset_hit_rate': best_smoke['success_subset_hit_rate'] if best_smoke else None,
        'best_smoke_failure_subset_false_activation_rate': best_smoke['failure_subset_false_activation_rate'] if best_smoke else None,
        'rl_worth_revisiting': False,
        'mainline_policy': 'task640v2_both',
    }
    with open(os.path.join(package_dir, 'summary.json'), 'w', encoding='utf-8') as fid:
        json.dump(summary, fid, indent=2)
    with open(os.path.join(package_dir, 'summary.md'), 'w', encoding='utf-8') as fid:
        fid.write('# Task655 Package\n\n')
        fid.write('- purpose: subset-specific correction target based on external success/failure cases\n')
        fid.write(f'- base_reference_smoke_seld: `{smoke_gate}`\n')
        fid.write(f'- base_reference_smoke_hold_ratio: `{base_hold_ratio}`\n')
        fid.write(f'- best_smoke_variant: `{summary["best_smoke_variant"]}`\n')
        fid.write(f'- best_smoke_induced_seld: `{summary["best_smoke_induced_seld"]}`\n')
        fid.write(f'- promoted_variant: `{promoted_variant}`\n')
        fid.write(f'- rl_worth_revisiting: `{summary["rl_worth_revisiting"]}`\n')
        fid.write(f'- mainline_policy: `{summary["mainline_policy"]}`\n')
        if target_smoke:
            fid.write(f'- success_subset_count_smoke: `{target_smoke.get("success_subset_count")}`\n')
            fid.write(f'- failure_subset_count_smoke: `{target_smoke.get("failure_subset_count")}`\n')
            fid.write(f'- success_rule_purity: `{target_smoke["case_rule_stats"].get("success_rule_purity")}`\n')
            fid.write(f'- failure_rule_purity: `{target_smoke["case_rule_stats"].get("failure_rule_purity")}`\n')
    print(json.dumps(summary, indent=2))



def build_parser():
    parser = argparse.ArgumentParser(description='Task655 subset-specific correction target pipeline')
    sub = parser.add_subparsers(dest='cmd', required=True)

    p = sub.add_parser('build_targets')
    p.add_argument('--run-mode', default='smoke')
    p.add_argument('--teacher-task-id', default='612')
    p.add_argument('--dataset-path', required=True)
    p.add_argument('--base-checkpoint', required=True)
    p.add_argument('--subset-manifest', required=True)
    p.add_argument('--switch-cost', type=float, default=0.005)
    p.add_argument('--device', default='cpu')
    p.add_argument('--output-path', required=True)
    p.add_argument('--summary-json', required=True)
    p.add_argument('--summary-md', required=True)
    p.add_argument('--target-rows-csv', required=True)
    p.add_argument('--success-stats-csv', required=True)
    p.add_argument('--failure-stats-csv', required=True)

    p = sub.add_parser('train')
    p.add_argument('--run-mode', default='smoke')
    p.add_argument('--teacher-task-id', default='612')
    p.add_argument('--variant', required=True, choices=list(VARIANT_CONFIGS.keys()))
    p.add_argument('--dataset-path', required=True)
    p.add_argument('--base-checkpoint', required=True)
    p.add_argument('--target-payload-path', required=True)
    p.add_argument('--device', default='cpu')
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--max-epochs', type=int, default=2)
    p.add_argument('--lr', type=float, default=5e-4)
    p.add_argument('--weight-decay', type=float, default=1e-4)
    p.add_argument('--utility-temperature', type=float, default=0.25)
    p.add_argument('--switch-cost-sweep', default='0.0,0.001,0.005')
    p.add_argument('--job-id', required=True)
    p.add_argument('--model-dir', required=True)
    p.add_argument('--eval-dir', required=True)
    p.add_argument('--summary-json', required=True)
    p.add_argument('--summary-md', required=True)
    p.add_argument('--task634-ref-summary', default='')
    p.add_argument('--task635-ref-summary', default='')
    p.add_argument('--task636-ref-summary', default='')
    p.add_argument('--task639v3-ref-summary', default='')
    p.add_argument('--task640v3-ref-summary', default='')
    p.add_argument('--task640v2-ref-summary', default='')

    p = sub.add_parser('package')
    p.add_argument('--teacher-task-id', default='612')
    p.add_argument('--variants', required=True)

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.cmd == 'build_targets':
        build_target_payload(args)
    elif args.cmd == 'train':
        train_or_eval_variant(args, evaluate_only=(args.variant == 'base_reference'))
    elif args.cmd == 'package':
        package_results(args)


if __name__ == '__main__':
    main()
