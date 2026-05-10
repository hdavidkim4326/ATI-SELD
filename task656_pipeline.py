#!/usr/bin/env python3
import argparse
import csv
import glob
import json
import os
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from task63_policy import ensure_dir
from task640_model import build_context_vector, previous_yaw_index, rollout_file
from task642_pipeline import subset_lists
from task655_pipeline import (
    ACTION_NAMES,
    action_yaw_deg,
    case_evidence,
    circular_deg_distance,
    default_paths,
    failure_rule,
    load_base_checkpoint,
    success_rule,
)

EPS = 1e-8
TARGET_VARIANTS = ['strict_success', 'relaxed_success_w1', 'relaxed_success_w2', 'soft_success_score']
WEAK_SUCCESS_ACTIONS = {'yaw_m90', 'yaw_p60', 'yaw_0', 'yaw_m30', 'yaw_p30'}
FAILURE_ACTIONS = {'yaw_p90', 'yaw_m90', 'yaw_p60'}


def pick_device(name):
    if str(name).startswith('cuda') and torch.cuda.is_available():
        return torch.device(name)
    return torch.device('cpu')


def latest_matching_path(pattern):
    matches = sorted(glob.glob(pattern), key=os.path.getmtime, reverse=True)
    return matches[0] if matches else ''


def write_csv(path, rows, fieldnames):
    ensure_dir(os.path.dirname(path))
    with open(path, 'w', encoding='utf-8', newline='') as fid:
        writer = csv.DictWriter(fid, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def dist_bucket(dist_deg):
    dist_deg = float(dist_deg)
    if dist_deg < 15.0:
        return '0-15'
    if dist_deg < 45.0:
        return '15-45'
    if dist_deg < 75.0:
        return '45-75'
    if dist_deg < 120.0:
        return '75-120'
    return '120+'


def margin_bucket(margin):
    margin = float(margin)
    if margin < 0.005:
        return '<0.005'
    if margin < 0.01:
        return '0.005-0.01'
    if margin < 0.02:
        return '0.01-0.02'
    return '>=0.02'


def ambiguity_bucket(ambiguity):
    ambiguity = float(ambiguity)
    if ambiguity < 0.99:
        return '<0.99'
    if ambiguity < 1.005:
        return '0.99-1.005'
    if ambiguity < 1.02:
        return '1.005-1.02'
    return '>=1.02'


def case_key(subset_tag, file_id, segment_idx, base_action):
    return (str(subset_tag), str(file_id), int(segment_idx), str(base_action))


def load_reward_rows():
    rows = []
    for rel_path in [
        'results_l2/task654_package/reward_application_table.csv',
        'results_l2/task652_analysis/hold_better_success_cases.csv',
        'results_l2/task652_analysis/hold_better_failure_cases.csv',
    ]:
        path = os.path.join(os.getcwd(), rel_path)
        if not os.path.isfile(path):
            continue
        with open(path, 'r', encoding='utf-8') as fid:
            rows.extend(list(csv.DictReader(fid)))
    return rows


def build_priors():
    rows = load_reward_rows()
    triple = defaultdict(lambda: [0, 0])
    pair = defaultdict(lambda: [0, 0])
    action_only = defaultdict(lambda: [0, 0])
    for row in rows:
        success = int(row.get('external_success_label', '0') == '1')
        failure = int(row.get('external_failure_label', '0') == '1')
        if success == 0 and failure == 0:
            success = int('success' in os.path.basename(row.get('source_file', '')))
            failure = int('failure' in os.path.basename(row.get('source_file', '')))
        action = row['base_action']
        db = dist_bucket(row['prev_vs_base_yaw_dist_deg'])
        mb = margin_bucket(row['top1_hold_margin'])
        triple[(action, db, mb)][0] += success
        triple[(action, db, mb)][1] += failure
        pair[(action, db)][0] += success
        pair[(action, db)][1] += failure
        action_only[action][0] += success
        action_only[action][1] += failure
    return {'triple': triple, 'pair': pair, 'action': action_only}


def prior_stats(priors, action, dist_deg, margin):
    db = dist_bucket(dist_deg)
    mb = margin_bucket(margin)
    s, f = priors['triple'][(action, db, mb)]
    support = s + f
    if support > 0:
        succ_prob = float((s + 1.0) / (support + 2.0))
        fail_prob = float((f + 1.0) / (support + 2.0))
        source = 'triple'
        return succ_prob, fail_prob, support, source
    s, f = priors['pair'][(action, db)]
    support = s + f
    if support > 0:
        succ_prob = float((s + 1.0) / (support + 2.0))
        fail_prob = float((f + 1.0) / (support + 2.0))
        source = 'pair'
        return succ_prob, fail_prob, support, source
    s, f = priors['action'][action]
    support = s + f
    succ_prob = float((s + 1.0) / (support + 2.0)) if support > 0 else 0.0
    fail_prob = float((f + 1.0) / (support + 2.0)) if support > 0 else 0.0
    return succ_prob, fail_prob, support, 'action'


def collect_base_rows(dataset_payload, subset_manifest, base_checkpoint, switch_cost, device):
    subset_info = subset_lists(dataset_payload, subset_manifest)
    subset_tag = 'smallval' if 'smallval' in subset_info['tag'] else 'smoke'
    checkpoint, base_wrapper = load_base_checkpoint(base_checkpoint, device)
    rows = []
    evidence = case_evidence()
    for file_id in sorted(set(subset_info['train_file_ids'] + subset_info['val_file_ids'])):
        file_entry = dataset_payload['files'][file_id]
        rollout = rollout_file(
            base_wrapper.base,
            file_id,
            file_entry,
            dataset_payload['meta'],
            device,
            switch_cost=float(switch_cost),
            objective_name=checkpoint.get('objective', 'both'),
            objective_config=checkpoint.get('objective_config', {}),
            state_variant=checkpoint.get('state_variant', 'task640_base'),
            state_config=checkpoint.get('state_config', {}),
        )
        prev_yaw_candidates_rad = np.asarray(file_entry['task640_prev_yaw_rad'], dtype=np.float32)
        for seg_pos, row in enumerate(rollout.rows):
            prev_yaw_deg = float(row['prev_yaw_deg'])
            prev_idx = int(previous_yaw_index(np.deg2rad(prev_yaw_deg), prev_yaw_candidates_rad))
            base_action = str(row['chosen_action'])
            dist_deg = circular_deg_distance(action_yaw_deg(base_action, prev_yaw_deg), prev_yaw_deg)
            exact_key = case_key(subset_tag, file_id, row['segment_idx'], base_action)
            exact_success_votes = len(evidence['success_keys'].get(exact_key, []))
            exact_failure_votes = len(evidence['failure_keys'].get(exact_key, []))
            strict_success = 0
            strict_failure = 0
            rule_success = int(success_rule(base_action, dist_deg, row['top1_hold_margin'], file_entry['ambiguity'][seg_pos]))
            rule_failure = int(failure_rule(base_action, dist_deg, row['top1_hold_margin'], file_entry['ambiguity'][seg_pos]))
            if exact_success_votes > exact_failure_votes and exact_success_votes > 0:
                strict_success = 1
            elif exact_failure_votes > exact_success_votes and exact_failure_votes > 0:
                strict_failure = 1
            elif rule_success and not rule_failure:
                strict_success = 1
            elif rule_failure and not rule_success:
                strict_failure = 1
            rows.append({
                'subset': subset_tag,
                'split': str(file_entry['split']),
                'file_id': str(file_id),
                'seg_pos': int(seg_pos),
                'segment_idx': int(row['segment_idx']),
                'prev_idx': int(prev_idx),
                'base_action': base_action,
                'base_action_id': int(row['chosen_action_id']),
                'previous_yaw_deg': prev_yaw_deg,
                'prev_vs_base_yaw_dist_deg': float(dist_deg),
                'top1_hold_margin': float(row['top1_hold_margin']),
                'top1_top2_margin': float(row['top1_top2_margin']),
                'ambiguity': float(file_entry['ambiguity'][seg_pos]),
                'exact_success_votes': int(exact_success_votes),
                'exact_failure_votes': int(exact_failure_votes),
                'rule_success': int(rule_success),
                'rule_failure': int(rule_failure),
                'strict_success': int(strict_success),
                'strict_failure': int(strict_failure),
            })
    return rows, subset_info['tag']


def add_relaxed_and_soft_labels(rows, priors):
    by_file = defaultdict(list)
    for row in rows:
        by_file[row['file_id']].append(row)
    for file_rows in by_file.values():
        file_rows.sort(key=lambda row: row['seg_pos'])
        strict_success_idx = [row['seg_pos'] for row in file_rows if int(row['strict_success']) == 1]
        strict_failure_idx = [row['seg_pos'] for row in file_rows if int(row['strict_failure']) == 1]
        for row in file_rows:
            seg_pos = int(row['seg_pos'])
            row['relaxed_success_w1'] = int(any(abs(seg_pos - idx) <= 1 for idx in strict_success_idx))
            row['relaxed_success_w2'] = int(any(abs(seg_pos - idx) <= 2 for idx in strict_success_idx))
            row['relaxed_failure_w1'] = int(any(abs(seg_pos - idx) <= 1 for idx in strict_failure_idx))
            row['relaxed_failure_w2'] = int(any(abs(seg_pos - idx) <= 2 for idx in strict_failure_idx))
            succ_prob, fail_prob, support, prior_source = prior_stats(
                priors,
                row['base_action'],
                row['prev_vs_base_yaw_dist_deg'],
                row['top1_hold_margin'],
            )
            row['prior_success_prob'] = float(succ_prob)
            row['prior_failure_prob'] = float(fail_prob)
            row['prior_support'] = int(support)
            row['prior_source'] = str(prior_source)
            soft_success = 0.0
            if int(row['strict_success']) == 1:
                soft_success = 1.0
            elif int(row['relaxed_success_w1']) == 1:
                soft_success = 0.5
            elif support > 0 and succ_prob >= 0.7:
                soft_success = 0.5
            elif support > 0 and succ_prob > 0.0 and float(row['top1_hold_margin']) >= 0.02 and row['base_action'] in WEAK_SUCCESS_ACTIONS:
                soft_success = 0.25
            soft_failure = 0.0
            if int(row['strict_failure']) == 1:
                soft_failure = 1.0
            elif int(row['relaxed_failure_w1']) == 1:
                soft_failure = 0.5
            elif support > 0 and fail_prob >= 0.8:
                soft_failure = 0.5
            elif support > 0 and fail_prob > 0.0 and float(row['top1_hold_margin']) < 0.01 and row['base_action'] in FAILURE_ACTIONS:
                soft_failure = 0.25

            if row['base_action'] == 'yaw_p90':
                soft_success = 0.0
                soft_failure = max(soft_failure, 1.0)

            row['soft_success_score'] = float(soft_success)
            row['soft_failure_score'] = float(soft_failure)


def label_values(row, variant):
    if variant == 'strict_success':
        return float(row['strict_success']), float(row['strict_failure'])
    if variant == 'relaxed_success_w1':
        return float(row['relaxed_success_w1']), float(row['relaxed_failure_w1'])
    if variant == 'relaxed_success_w2':
        return float(row['relaxed_success_w2']), float(row['relaxed_failure_w2'])
    if variant == 'soft_success_score':
        return float(row['soft_success_score']), float(row['soft_failure_score'])
    raise KeyError(variant)


def collect_stats(rows, run_mode, variant):
    split_stats = []
    action_rows = []
    file_rows = []
    overlap_rows = []
    variant_rows = [dict(row) for row in rows]
    for split_name in ['train', 'val']:
        split_rows = [row for row in variant_rows if row['split'] == split_name]
        success_vals = [label_values(row, variant)[0] for row in split_rows]
        failure_vals = [label_values(row, variant)[1] for row in split_rows]
        positive_count = int(sum(val > 0.0 for val in success_vals))
        strong_count = int(sum(val >= 0.5 for val in success_vals))
        failure_count = int(sum(val > 0.0 for val in failure_vals))
        strong_failure = int(sum(val >= 0.5 for val in failure_vals))
        overlap_count = int(sum((label_values(row, variant)[0] > 0.0) and (label_values(row, variant)[1] > 0.0) for row in split_rows))
        split_stats.append({
            'run_mode': run_mode,
            'variant': variant,
            'split': split_name,
            'total_count': int(len(split_rows)),
            'success_count': positive_count,
            'strong_success_count': strong_count,
            'failure_count': failure_count,
            'strong_failure_count': strong_failure,
            'success_ratio': float(positive_count / max(len(split_rows), 1)),
            'strong_success_ratio': float(strong_count / max(len(split_rows), 1)),
            'failure_ratio': float(failure_count / max(len(split_rows), 1)),
            'overlap_count': overlap_count,
            'overlap_ratio': float(overlap_count / max(len(split_rows), 1)),
            'mean_success_label': float(np.mean(success_vals)) if success_vals else 0.0,
            'mean_failure_label': float(np.mean(failure_vals)) if failure_vals else 0.0,
            'avg_positive_prior_success_prob': float(np.mean([float(row['prior_success_prob']) for row in split_rows if label_values(row, variant)[0] > 0.0])) if any(label_values(row, variant)[0] > 0.0 for row in split_rows) else 0.0,
            'avg_positive_prior_failure_prob': float(np.mean([float(row['prior_failure_prob']) for row in split_rows if label_values(row, variant)[0] > 0.0])) if any(label_values(row, variant)[0] > 0.0 for row in split_rows) else 0.0,
        })
        success_counter = Counter(row['base_action'] for row in split_rows if label_values(row, variant)[0] > 0.0)
        failure_counter = Counter(row['base_action'] for row in split_rows if label_values(row, variant)[1] > 0.0)
        for action_name in ACTION_NAMES:
            action_rows.append({
                'run_mode': run_mode,
                'variant': variant,
                'split': split_name,
                'base_action': action_name,
                'success_count': int(success_counter.get(action_name, 0)),
                'failure_count': int(failure_counter.get(action_name, 0)),
            })
        file_success = Counter(row['file_id'] for row in split_rows if label_values(row, variant)[0] > 0.0)
        file_failure = Counter(row['file_id'] for row in split_rows if label_values(row, variant)[1] > 0.0)
        for file_id in sorted(set(row['file_id'] for row in split_rows)):
            file_rows.append({
                'run_mode': run_mode,
                'variant': variant,
                'split': split_name,
                'file_id': file_id,
                'success_count': int(file_success.get(file_id, 0)),
                'failure_count': int(file_failure.get(file_id, 0)),
            })
        overlap_rows.append({
            'run_mode': run_mode,
            'variant': variant,
            'split': split_name,
            'overlap_count': overlap_count,
            'overlap_ratio': float(overlap_count / max(len(split_rows), 1)),
        })
    return split_stats, action_rows, file_rows, overlap_rows


def build_targets(args):
    device = pick_device(args.device)
    dataset_payload = torch.load(args.dataset_path, map_location='cpu', weights_only=False)
    rows, subset_tag = collect_base_rows(
        dataset_payload=dataset_payload,
        subset_manifest=args.subset_manifest,
        base_checkpoint=args.base_checkpoint,
        switch_cost=float(args.switch_cost),
        device=device,
    )
    priors = build_priors()
    add_relaxed_and_soft_labels(rows, priors)

    variant_stats = []
    coverage_rows = []
    action_rows = []
    file_rows = []
    overlap_rows = []
    example_rows = []
    for variant in TARGET_VARIANTS:
        split_stats, act_rows, f_rows, ov_rows = collect_stats(rows, args.run_mode, variant)
        coverage_rows.extend(split_stats)
        action_rows.extend(act_rows)
        file_rows.extend(f_rows)
        overlap_rows.extend(ov_rows)
        train_stats = next(row for row in split_stats if row['split'] == 'train')
        val_stats = next(row for row in split_stats if row['split'] == 'val')
        variant_stats.append({
            'run_mode': args.run_mode,
            'variant': variant,
            'train_success_count': int(train_stats['success_count']),
            'val_success_count': int(val_stats['success_count']),
            'train_failure_count': int(train_stats['failure_count']),
            'val_failure_count': int(val_stats['failure_count']),
            'train_success_ratio': float(train_stats['success_ratio']),
            'val_success_ratio': float(val_stats['success_ratio']),
            'train_failure_ratio': float(train_stats['failure_ratio']),
            'val_failure_ratio': float(val_stats['failure_ratio']),
            'train_strong_success_count': int(train_stats['strong_success_count']),
            'val_strong_success_count': int(val_stats['strong_success_count']),
            'train_overlap_ratio': float(train_stats['overlap_ratio']),
            'val_overlap_ratio': float(val_stats['overlap_ratio']),
            'train_mean_success_label': float(train_stats['mean_success_label']),
            'val_mean_success_label': float(val_stats['mean_success_label']),
            'avg_positive_prior_success_prob': float((train_stats['avg_positive_prior_success_prob'] + val_stats['avg_positive_prior_success_prob']) / 2.0),
            'avg_positive_prior_failure_prob': float((train_stats['avg_positive_prior_failure_prob'] + val_stats['avg_positive_prior_failure_prob']) / 2.0),
        })
        for row in rows:
            success_val, failure_val = label_values(row, variant)
            if success_val > 0.0 or failure_val > 0.0:
                example_rows.append({
                    'run_mode': args.run_mode,
                    'variant': variant,
                    'split': row['split'],
                    'file_id': row['file_id'],
                    'seg_pos': row['seg_pos'],
                    'segment_idx': row['segment_idx'],
                    'base_action': row['base_action'],
                    'prev_vs_base_yaw_dist_deg': row['prev_vs_base_yaw_dist_deg'],
                    'top1_hold_margin': row['top1_hold_margin'],
                    'top1_top2_margin': row['top1_top2_margin'],
                    'ambiguity': row['ambiguity'],
                    'strict_success': row['strict_success'],
                    'strict_failure': row['strict_failure'],
                    'relaxed_success_w1': row['relaxed_success_w1'],
                    'relaxed_success_w2': row['relaxed_success_w2'],
                    'soft_success_score': row['soft_success_score'],
                    'soft_failure_score': row['soft_failure_score'],
                    'prior_success_prob': row['prior_success_prob'],
                    'prior_failure_prob': row['prior_failure_prob'],
                    'prior_support': row['prior_support'],
                    'prior_source': row['prior_source'],
                    'label_success_value': success_val,
                    'label_failure_value': failure_val,
                })
    example_rows = sorted(
        example_rows,
        key=lambda row: (
            row['run_mode'],
            row['variant'],
            -float(row['label_success_value']),
            float(row['label_failure_value']),
            row['file_id'],
            int(row['seg_pos']),
        ),
    )[:400]

    payload = {
        'task': 'task656',
        'run_mode': args.run_mode,
        'dataset_path': args.dataset_path,
        'base_checkpoint': args.base_checkpoint,
        'subset_manifest': args.subset_manifest,
        'subset_tag': subset_tag,
        'switch_cost': float(args.switch_cost),
        'rows': rows,
        'variant_stats': variant_stats,
    }
    ensure_dir(os.path.dirname(args.output_path))
    torch.save(payload, args.output_path)

    summary = {
        'task': 'task656',
        'purpose': 'Relabeling / split / target build redesign so train-side success positives can be checked directly before any correction learning.',
        'why_task655_failed': 'Smoke split had train_success_count = 0, so external-success supervision never appeared in train.',
        'run_mode': args.run_mode,
        'dataset_path': args.dataset_path,
        'base_checkpoint': args.base_checkpoint,
        'subset_manifest': args.subset_manifest,
        'subset_tag': subset_tag,
        'target_variants': {
            'strict_success': 'task655-style strict exact success + rule success; strict failure unchanged.',
            'relaxed_success_w1': 'strict success expanded by +-1 segment window; strict failure expanded by +-1.',
            'relaxed_success_w2': 'strict success expanded by +-2 segment window; strict failure expanded by +-2.',
            'soft_success_score': 'exact success=1.0, nearby success window=0.5, weak success-like prior=0.25, failure tracked separately via soft failure score.',
        },
        'variant_stats': variant_stats,
    }
    with open(args.summary_json, 'w', encoding='utf-8') as fid:
        json.dump(summary, fid, indent=2)
    with open(args.summary_md, 'w', encoding='utf-8') as fid:
        fid.write('# Task656 Target Build\n\n')
        fid.write(f'- run_mode: `{args.run_mode}`\n')
        fid.write(f'- subset_tag: `{subset_tag}`\n')
        fid.write(f'- dataset_path: `{args.dataset_path}`\n')
        fid.write(f'- base_checkpoint: `{args.base_checkpoint}`\n')
        fid.write(f'- why_task655_failed: `{summary["why_task655_failed"]}`\n')
        for row in variant_stats:
            fid.write(
                f'- {row["variant"]}: train_success_count=`{row["train_success_count"]}`, '
                f'val_success_count=`{row["val_success_count"]}`, '
                f'train_failure_count=`{row["train_failure_count"]}`, '
                f'val_failure_count=`{row["val_failure_count"]}`\n'
            )
    write_csv(args.variant_stats_csv, variant_stats, list(variant_stats[0].keys()))
    write_csv(args.coverage_csv, coverage_rows, list(coverage_rows[0].keys()))
    write_csv(args.action_distribution_csv, action_rows, list(action_rows[0].keys()))
    write_csv(args.file_distribution_csv, file_rows, list(file_rows[0].keys()))
    write_csv(args.overlap_csv, overlap_rows, list(overlap_rows[0].keys()))
    write_csv(args.example_cases_csv, example_rows, list(example_rows[0].keys()) if example_rows else ['run_mode'])
    print(json.dumps(summary, indent=2))


class Task656SanityDataset(Dataset):
    def __init__(self, dataset_payload, rows, variant_name, device, base_model):
        self.examples = []
        self.device = device
        self.base_model = base_model
        for row in rows:
            label = float(label_values(row, variant_name)[0])
            failure = float(label_values(row, variant_name)[1])
            self.examples.append({
                'file_id': row['file_id'],
                'seg_pos': int(row['seg_pos']),
                'prev_idx': int(row['prev_idx']),
                'split': row['split'],
                'label': label,
                'failure_label': failure,
                'strict_success': float(row['strict_success']),
                'strict_failure': float(row['strict_failure']),
            })
        self.dataset_payload = dataset_payload

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        ex = self.examples[index]
        file_entry = self.dataset_payload['files'][ex['file_id']]
        patch = torch.from_numpy(np.asarray(file_entry['task640_patch'][ex['seg_pos']], dtype=np.float32)).unsqueeze(0).to(self.device)
        context_np = build_context_vector(
            file_entry,
            ex['seg_pos'],
            ex['prev_idx'],
            self.dataset_payload['meta'],
            state_variant='task640_base',
            state_config={'description': 'task640v2_both baseline state'},
        )
        context = torch.from_numpy(context_np).unsqueeze(0).to(self.device)
        with torch.no_grad():
            feat = torch.cat([self.base_model.patch_encoder(patch), self.base_model.context_mlp(context)], dim=-1)[0].cpu()
        return {
            'feature': feat,
            'label': torch.tensor(ex['label'], dtype=torch.float32),
            'failure_label': torch.tensor(ex['failure_label'], dtype=torch.float32),
            'strict_success': torch.tensor(ex['strict_success'], dtype=torch.float32),
            'strict_failure': torch.tensor(ex['strict_failure'], dtype=torch.float32),
        }


class TinyHead(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def precision_recall(preds, labels):
    tp = sum(int(p == 1 and y == 1) for p, y in zip(preds, labels))
    fp = sum(int(p == 1 and y == 0) for p, y in zip(preds, labels))
    fn = sum(int(p == 0 and y == 1) for p, y in zip(preds, labels))
    precision = float(tp / max(tp + fp, 1))
    recall = float(tp / max(tp + fn, 1))
    return precision, recall


def run_sanity(args):
    device = pick_device(args.device)
    target_payload = torch.load(args.target_payload_path, map_location='cpu', weights_only=False)
    dataset_payload = torch.load(target_payload['dataset_path'], map_location='cpu', weights_only=False)
    checkpoint, base_wrapper = load_base_checkpoint(args.base_checkpoint, device)
    base_model = base_wrapper.base.to(device)
    base_model.eval()
    rows = target_payload['rows']
    train_rows = [row for row in rows if row['split'] == 'train']
    val_rows = [row for row in rows if row['split'] == 'val']
    train_dataset = Task656SanityDataset(dataset_payload, train_rows, args.variant, device, base_model)
    val_dataset = Task656SanityDataset(dataset_payload, val_rows, args.variant, device, base_model)
    if len(train_dataset) == 0 or len(val_dataset) == 0:
        raise RuntimeError('sanity dataset missing train or val examples')
    train_loader = DataLoader(train_dataset, batch_size=int(args.batch_size), shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=int(args.batch_size), shuffle=False, num_workers=0)
    head = TinyHead(int(train_dataset[0]['feature'].numel())).to(device)
    optimizer = torch.optim.Adam(head.parameters(), lr=float(args.lr))
    for _epoch in range(int(args.max_epochs)):
        head.train()
        for batch in train_loader:
            feat = batch['feature'].to(device).float()
            label = batch['label'].to(device).float()
            logits = head(feat)
            loss = F.binary_cross_entropy_with_logits(logits, label)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    def collect(loader):
        head.eval()
        probs = []
        labels = []
        strict_success = []
        strict_failure = []
        with torch.no_grad():
            for batch in loader:
                feat = batch['feature'].to(device).float()
                prob = torch.sigmoid(head(feat)).cpu().numpy().tolist()
                probs.extend(prob)
                labels.extend(batch['label'].numpy().tolist())
                strict_success.extend(batch['strict_success'].numpy().tolist())
                strict_failure.extend(batch['strict_failure'].numpy().tolist())
        return probs, labels, strict_success, strict_failure

    train_probs, train_labels, _, _ = collect(train_loader)
    val_probs, val_labels, val_strict_success, val_strict_failure = collect(val_loader)
    threshold = float(args.threshold)
    val_pred_bin = [1 if p >= threshold else 0 for p in val_probs]
    val_true_bin = [1 if y >= threshold else 0 for y in val_labels]
    precision, recall = precision_recall(val_pred_bin, val_true_bin)
    strict_success_hit = float(sum(int(p >= threshold) for p, y in zip(val_probs, val_strict_success) if y >= 1.0) / max(sum(int(y >= 1.0) for y in val_strict_success), 1))
    strict_failure_false = float(sum(int(p >= threshold) for p, y in zip(val_probs, val_strict_failure) if y >= 1.0) / max(sum(int(y >= 1.0) for y in val_strict_failure), 1))
    summary = {
        'task': 'task656',
        'variant': args.variant,
        'threshold': threshold,
        'train_positive_ratio': float(sum(y > 0.0 for y in train_labels) / max(len(train_labels), 1)),
        'val_positive_ratio': float(sum(y > 0.0 for y in val_labels) / max(len(val_labels), 1)),
        'train_prediction_mean': float(np.mean(train_probs)) if train_probs else 0.0,
        'val_prediction_mean': float(np.mean(val_probs)) if val_probs else 0.0,
        'val_label_mean': float(np.mean(val_labels)) if val_labels else 0.0,
        'val_precision': precision,
        'val_recall': recall,
        'strict_success_subset_hit_rate': strict_success_hit,
        'strict_failure_subset_false_activation_rate': strict_failure_false,
    }
    ensure_dir(os.path.dirname(args.summary_json))
    with open(args.summary_json, 'w', encoding='utf-8') as fid:
        json.dump(summary, fid, indent=2)
    with open(args.summary_md, 'w', encoding='utf-8') as fid:
        fid.write('# Task656 Sanity Check\n\n')
        for key, value in summary.items():
            fid.write(f'- {key}: `{value}`\n')
    print(json.dumps(summary, indent=2))


def package(args):
    package_dir = os.path.join(os.getcwd(), 'results_l2', 'task656_package')
    ensure_dir(package_dir)
    target_variant_stats = []
    coverage_rows = []
    action_rows = []
    file_rows = []
    overlap_rows = []
    example_rows = []
    mode_summaries = {}
    for run_mode in ['smoke', 'smallval']:
        summary_path = os.path.join(os.getcwd(), 'results_l2', 'task656_targets', f'{run_mode}_t{args.teacher_task_id}', 'summary.json')
        if not os.path.isfile(summary_path):
            continue
        with open(summary_path, 'r', encoding='utf-8') as fid:
            mode_summaries[run_mode] = json.load(fid)
        for rel_name, bucket in [
            ('target_variant_stats.csv', target_variant_stats),
            ('train_val_coverage.csv', coverage_rows),
            ('action_distribution.csv', action_rows),
            ('file_distribution.csv', file_rows),
            ('success_failure_overlap.csv', overlap_rows),
            ('example_cases.csv', example_rows),
        ]:
            path = os.path.join(os.getcwd(), 'results_l2', 'task656_targets', f'{run_mode}_t{args.teacher_task_id}', rel_name)
            if os.path.isfile(path):
                with open(path, 'r', encoding='utf-8') as fid:
                    bucket.extend(list(csv.DictReader(fid)))

    sanity_rows = []
    best_variant = None
    best_tuple = None
    for variant in TARGET_VARIANTS:
        sanity_path = os.path.join(os.getcwd(), 'policy_eval', f'task656_{variant}', 'summary.json')
        if os.path.isfile(sanity_path):
            with open(sanity_path, 'r', encoding='utf-8') as fid:
                sanity_rows.append(json.load(fid))
    smoke_variant_rows = [row for row in target_variant_stats if row.get('run_mode') == 'smoke']
    for row in smoke_variant_rows:
        variant = row['variant']
        train_s = int(row['train_success_count'])
        val_s = int(row['val_success_count'])
        overlap = float(row['train_overlap_ratio'])
        mean_label = float(row['train_mean_success_label'])
        rank = (train_s > 0, train_s + val_s, mean_label, -overlap)
        if best_tuple is None or rank > best_tuple:
            best_tuple = rank
            best_variant = variant
    summary = {
        'task': 'task656',
        'purpose': 'Relabeling / split / target build redesign to make external-success supervision trainable before any correction learning.',
        'why_task655_failed': 'task655 strict target left smoke train_success_count at 0, so no success-positive supervision reached train.',
        'target_variants': {
            'strict_success': 'task655-equivalent strict success/failure reference',
            'relaxed_success_w1': 'strict labels expanded by +-1',
            'relaxed_success_w2': 'strict labels expanded by +-2',
            'soft_success_score': 'soft confidence target with exact/nearby positives plus weak prior-based success-like mass',
        },
        'smoke_summary': mode_summaries.get('smoke'),
        'smallval_summary': mode_summaries.get('smallval'),
        'best_trainable_variant': best_variant,
        'sanity_results': sanity_rows,
        'rl_worth_revisiting': False,
        'mainline_policy': 'task640v2_both',
    }
    with open(os.path.join(package_dir, 'summary.json'), 'w', encoding='utf-8') as fid:
        json.dump(summary, fid, indent=2)
    with open(os.path.join(package_dir, 'summary.md'), 'w', encoding='utf-8') as fid:
        fid.write('# Task656 Package\n\n')
        fid.write(f'- why_task655_failed: `{summary["why_task655_failed"]}`\n')
        fid.write(f'- best_trainable_variant: `{best_variant}`\n')
        fid.write(f'- rl_worth_revisiting: `{summary["rl_worth_revisiting"]}`\n')
        fid.write(f'- mainline_policy: `{summary["mainline_policy"]}`\n')
        if mode_summaries.get('smoke'):
            for row in mode_summaries['smoke']['variant_stats']:
                fid.write(
                    f'- smoke {row["variant"]}: train_success_count=`{row["train_success_count"]}`, '
                    f'val_success_count=`{row["val_success_count"]}`, '
                    f'train_failure_count=`{row["train_failure_count"]}`, '
                    f'val_failure_count=`{row["val_failure_count"]}`\n'
                )
    write_csv(os.path.join(package_dir, 'target_variant_stats.csv'), target_variant_stats, list(target_variant_stats[0].keys()) if target_variant_stats else ['variant'])
    write_csv(os.path.join(package_dir, 'train_val_coverage.csv'), coverage_rows, list(coverage_rows[0].keys()) if coverage_rows else ['variant'])
    write_csv(os.path.join(package_dir, 'action_distribution.csv'), action_rows, list(action_rows[0].keys()) if action_rows else ['variant'])
    write_csv(os.path.join(package_dir, 'file_distribution.csv'), file_rows, list(file_rows[0].keys()) if file_rows else ['variant'])
    write_csv(os.path.join(package_dir, 'success_failure_overlap.csv'), overlap_rows, list(overlap_rows[0].keys()) if overlap_rows else ['variant'])
    write_csv(os.path.join(package_dir, 'example_cases.csv'), example_rows, list(example_rows[0].keys()) if example_rows else ['variant'])

    smoke_results = []
    for row in sanity_rows:
        smoke_results.append({
            'variant': row['variant'],
            'train_positive_ratio': row['train_positive_ratio'],
            'val_positive_ratio': row['val_positive_ratio'],
            'train_prediction_mean': row['train_prediction_mean'],
            'val_prediction_mean': row['val_prediction_mean'],
            'val_precision': row['val_precision'],
            'val_recall': row['val_recall'],
            'strict_success_subset_hit_rate': row['strict_success_subset_hit_rate'],
            'strict_failure_subset_false_activation_rate': row['strict_failure_subset_false_activation_rate'],
        })
    ensure_dir(os.path.join(os.getcwd(), 'policy_eval', 'task656_sweep'))
    if smoke_results:
        write_csv(os.path.join(os.getcwd(), 'policy_eval', 'task656_sweep', 'smoke_results.csv'), smoke_results, list(smoke_results[0].keys()))
    else:
        with open(os.path.join(os.getcwd(), 'policy_eval', 'task656_sweep', 'smoke_results.csv'), 'w', encoding='utf-8') as fid:
            fid.write('variant,status,reason\n<none>,skipped,no sanity check run\n')
    print(json.dumps(summary, indent=2))


def build_parser():
    parser = argparse.ArgumentParser(description='Task656 target redesign / viability pipeline')
    sub = parser.add_subparsers(dest='cmd', required=True)

    p = sub.add_parser('build_targets')
    p.add_argument('--run-mode', required=True)
    p.add_argument('--teacher-task-id', default='612')
    p.add_argument('--dataset-path', required=True)
    p.add_argument('--base-checkpoint', required=True)
    p.add_argument('--subset-manifest', required=True)
    p.add_argument('--switch-cost', type=float, default=0.005)
    p.add_argument('--device', default='cpu')
    p.add_argument('--output-path', required=True)
    p.add_argument('--summary-json', required=True)
    p.add_argument('--summary-md', required=True)
    p.add_argument('--variant-stats-csv', required=True)
    p.add_argument('--coverage-csv', required=True)
    p.add_argument('--action-distribution-csv', required=True)
    p.add_argument('--file-distribution-csv', required=True)
    p.add_argument('--overlap-csv', required=True)
    p.add_argument('--example-cases-csv', required=True)

    p = sub.add_parser('sanity_train')
    p.add_argument('--variant', required=True, choices=TARGET_VARIANTS)
    p.add_argument('--target-payload-path', required=True)
    p.add_argument('--base-checkpoint', required=True)
    p.add_argument('--device', default='cpu')
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--max-epochs', type=int, default=1)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--threshold', type=float, default=0.25)
    p.add_argument('--summary-json', required=True)
    p.add_argument('--summary-md', required=True)

    p = sub.add_parser('package')
    p.add_argument('--teacher-task-id', default='612')

    return parser


def main():
    args = build_parser().parse_args()
    if args.cmd == 'build_targets':
        build_targets(args)
    elif args.cmd == 'sanity_train':
        run_sanity(args)
    elif args.cmd == 'package':
        package(args)


if __name__ == '__main__':
    main()
