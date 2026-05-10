#!/usr/bin/env python3
import argparse
import csv
import json
import os
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from task63_policy import ensure_dir
from task640_model import build_context_vector
from task655_pipeline import default_paths, load_base_checkpoint

EPS = 1e-8
ACTIVE_THRESHOLD = 0.2
TARGET_VARIANTS = [
    'soft_baseline',
    'soft_action_refined',
    'soft_action_distance_refined',
    'soft_full_refined',
]
ACTION_NAMES = ['hold', 'yaw_m90', 'yaw_m60', 'yaw_m30', 'yaw_0', 'yaw_p30', 'yaw_p60', 'yaw_p90']


def pick_device(name):
    if str(name).startswith('cuda') and torch.cuda.is_available():
        return torch.device(name)
    return torch.device('cpu')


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


def latest_existing(*paths):
    for path in paths:
        if path and os.path.isfile(path):
            return path
    return ''


def load_task656_payload(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    return torch.load(path, map_location='cpu', weights_only=False)


def reference_payload_paths(teacher_task_id):
    root = os.getcwd()
    return {
        'smoke': os.path.join(root, 'results_l2', 'task656_targets', f'smoke_t{teacher_task_id}', 'targets.pt'),
        'smallval': os.path.join(root, 'results_l2', 'task656_targets', f'smallval_t{teacher_task_id}', 'targets.pt'),
    }


def scale_from_purity(purity, support, level):
    if support <= 0:
        return 0.0
    purity = float(purity)
    if level == 'action':
        if purity >= 0.75:
            return 1.0
        if purity >= 0.5:
            return 0.75
        if purity >= 0.25:
            return 0.5
        if purity >= 0.1:
            return 0.25
        return 0.0
    if level == 'distance':
        if purity >= 0.75:
            return 1.0
        if purity >= 0.5:
            return 0.75
        if purity >= 0.2:
            return 0.5
        return 0.0
    if level == 'margin':
        if purity >= 0.8:
            return 1.0
        if purity >= 0.6:
            return 0.75
        if purity >= 0.3:
            return 0.5
        if purity > 0.0:
            return 0.25
        return 0.0
    raise KeyError(level)


def build_scaling_tables(teacher_task_id):
    ref_paths = reference_payload_paths(teacher_task_id)
    payloads = []
    for run_mode, path in ref_paths.items():
        if os.path.isfile(path):
            payloads.append((run_mode, load_task656_payload(path)))
    if not payloads:
        raise RuntimeError('task656 reference payloads are missing')

    action_stats = defaultdict(lambda: {'success': 0, 'failure': 0, 'train_soft_support': 0, 'train_soft_mass': 0.0})
    dist_stats = defaultdict(lambda: {'success': 0, 'failure': 0})
    margin_stats = defaultdict(lambda: {'success': 0, 'failure': 0})

    for _run_mode, payload in payloads:
        for row in payload['rows']:
            action = str(row['base_action'])
            db = dist_bucket(row['prev_vs_base_yaw_dist_deg'])
            mb = margin_bucket(row['top1_hold_margin'])
            if row['split'] == 'val':
                action_stats[action]['success'] += int(int(row['strict_success']) > 0)
                action_stats[action]['failure'] += int(int(row['strict_failure']) > 0)
                dist_stats[db]['success'] += int(int(row['strict_success']) > 0)
                dist_stats[db]['failure'] += int(int(row['strict_failure']) > 0)
                margin_stats[mb]['success'] += int(int(row['strict_success']) > 0)
                margin_stats[mb]['failure'] += int(int(row['strict_failure']) > 0)
            if row['split'] == 'train':
                action_stats[action]['train_soft_support'] += int(float(row['soft_success_score']) > 0.0)
                action_stats[action]['train_soft_mass'] += float(row['soft_success_score'])

    action_rows = []
    action_scales = {}
    for action in ACTION_NAMES:
        stats = action_stats[action]
        support = int(stats['success'] + stats['failure'])
        purity = float((stats['success'] + 1.0) / (support + 2.0)) if support > 0 else 0.0
        scale = scale_from_purity(purity, support, 'action')
        action_scales[action] = float(scale)
        action_rows.append({
            'level': 'action',
            'key': action,
            'success_count': int(stats['success']),
            'failure_count': int(stats['failure']),
            'support': support,
            'purity': purity,
            'train_soft_support': int(stats['train_soft_support']),
            'train_soft_mass': float(stats['train_soft_mass']),
            'scale': float(scale),
        })

    dist_rows = []
    dist_scales = {}
    for bucket in ['0-15', '15-45', '45-75', '75-120', '120+']:
        stats = dist_stats[bucket]
        support = int(stats['success'] + stats['failure'])
        purity = float((stats['success'] + 1.0) / (support + 2.0)) if support > 0 else 0.0
        scale = scale_from_purity(purity, support, 'distance')
        dist_scales[bucket] = float(scale)
        dist_rows.append({
            'level': 'distance',
            'key': bucket,
            'success_count': int(stats['success']),
            'failure_count': int(stats['failure']),
            'support': support,
            'purity': purity,
            'train_soft_support': 0,
            'train_soft_mass': 0.0,
            'scale': float(scale),
        })

    margin_rows = []
    margin_scales = {}
    for bucket in ['<0.005', '0.005-0.01', '0.01-0.02', '>=0.02']:
        stats = margin_stats[bucket]
        support = int(stats['success'] + stats['failure'])
        purity = float((stats['success'] + 1.0) / (support + 2.0)) if support > 0 else 0.0
        scale = scale_from_purity(purity, support, 'margin')
        margin_scales[bucket] = float(scale)
        margin_rows.append({
            'level': 'margin',
            'key': bucket,
            'success_count': int(stats['success']),
            'failure_count': int(stats['failure']),
            'support': support,
            'purity': purity,
            'train_soft_support': 0,
            'train_soft_mass': 0.0,
            'scale': float(scale),
        })

    return {
        'action_scales': action_scales,
        'distance_scales': dist_scales,
        'margin_scales': margin_scales,
        'rows': action_rows + dist_rows + margin_rows,
    }


def apply_variant_scores(rows, scaling):
    for row in rows:
        action_scale = float(scaling['action_scales'].get(row['base_action'], 0.0))
        distance_scale = float(scaling['distance_scales'][dist_bucket(row['prev_vs_base_yaw_dist_deg'])])
        margin_scale = float(scaling['margin_scales'][margin_bucket(row['top1_hold_margin'])])
        baseline = float(row['soft_success_score'])
        row['action_scale'] = action_scale
        row['distance_scale'] = distance_scale
        row['margin_scale'] = margin_scale
        row['soft_baseline'] = baseline
        row['soft_action_refined'] = float(baseline * action_scale)
        row['soft_action_distance_refined'] = float(baseline * action_scale * distance_scale)
        row['soft_full_refined'] = float(baseline * action_scale * distance_scale * margin_scale)
        row['dist_bucket'] = dist_bucket(row['prev_vs_base_yaw_dist_deg'])
        row['margin_bucket'] = margin_bucket(row['top1_hold_margin'])
        row['ambiguity_bucket'] = ambiguity_bucket(row['ambiguity'])


def label_values(row, variant):
    return float(row[variant]), float(row['soft_failure_score'])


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
        active_count = int(sum(val >= ACTIVE_THRESHOLD for val in success_vals))
        failure_count = int(sum(val > 0.0 for val in failure_vals))
        overlap_count = int(sum((label_values(row, variant)[0] > 0.0) and (label_values(row, variant)[1] > 0.0) for row in split_rows))
        success_mass = float(np.sum(success_vals)) if success_vals else 0.0
        weighted_overlap = float(np.sum([min(label_values(row, variant)[0], label_values(row, variant)[1]) for row in split_rows]) / max(success_mass, EPS)) if success_mass > 0 else 0.0
        avg_positive_prior_failure = float(np.mean([float(row['prior_failure_prob']) for row in split_rows if label_values(row, variant)[0] > 0.0])) if any(label_values(row, variant)[0] > 0.0 for row in split_rows) else 0.0
        avg_positive_failure_label = float(np.mean([label_values(row, variant)[1] for row in split_rows if label_values(row, variant)[0] > 0.0])) if any(label_values(row, variant)[0] > 0.0 for row in split_rows) else 0.0
        split_stats.append({
            'run_mode': run_mode,
            'variant': variant,
            'split': split_name,
            'total_count': int(len(split_rows)),
            'success_count': positive_count,
            'active_success_count': active_count,
            'failure_count': failure_count,
            'success_ratio': float(positive_count / max(len(split_rows), 1)),
            'active_success_ratio': float(active_count / max(len(split_rows), 1)),
            'failure_ratio': float(failure_count / max(len(split_rows), 1)),
            'overlap_count': overlap_count,
            'overlap_ratio': float(overlap_count / max(len(split_rows), 1)),
            'mean_success_label': float(np.mean(success_vals)) if success_vals else 0.0,
            'mean_failure_label': float(np.mean(failure_vals)) if failure_vals else 0.0,
            'success_mass': success_mass,
            'weighted_failure_overlap': weighted_overlap,
            'avg_positive_prior_failure_prob': avg_positive_prior_failure,
            'avg_positive_failure_label': avg_positive_failure_label,
        })
        success_counter = Counter(row['base_action'] for row in split_rows if label_values(row, variant)[0] > 0.0)
        active_counter = Counter(row['base_action'] for row in split_rows if label_values(row, variant)[0] >= ACTIVE_THRESHOLD)
        success_mass_by_action = defaultdict(float)
        for row in split_rows:
            success_mass_by_action[row['base_action']] += label_values(row, variant)[0]
        failure_counter = Counter(row['base_action'] for row in split_rows if label_values(row, variant)[1] > 0.0)
        for action_name in ACTION_NAMES:
            action_rows.append({
                'run_mode': run_mode,
                'variant': variant,
                'split': split_name,
                'base_action': action_name,
                'success_count': int(success_counter.get(action_name, 0)),
                'active_success_count': int(active_counter.get(action_name, 0)),
                'success_mass': float(success_mass_by_action.get(action_name, 0.0)),
                'failure_count': int(failure_counter.get(action_name, 0)),
            })
        file_success = Counter(row['file_id'] for row in split_rows if label_values(row, variant)[0] > 0.0)
        file_active = Counter(row['file_id'] for row in split_rows if label_values(row, variant)[0] >= ACTIVE_THRESHOLD)
        file_failure = Counter(row['file_id'] for row in split_rows if label_values(row, variant)[1] > 0.0)
        file_success_mass = defaultdict(float)
        for row in split_rows:
            file_success_mass[row['file_id']] += label_values(row, variant)[0]
        for file_id in sorted(set(row['file_id'] for row in split_rows)):
            file_rows.append({
                'run_mode': run_mode,
                'variant': variant,
                'split': split_name,
                'file_id': file_id,
                'success_count': int(file_success.get(file_id, 0)),
                'active_success_count': int(file_active.get(file_id, 0)),
                'success_mass': float(file_success_mass.get(file_id, 0.0)),
                'failure_count': int(file_failure.get(file_id, 0)),
            })
        overlap_rows.append({
            'run_mode': run_mode,
            'variant': variant,
            'split': split_name,
            'overlap_count': overlap_count,
            'overlap_ratio': float(overlap_count / max(len(split_rows), 1)),
            'weighted_failure_overlap': weighted_overlap,
        })
    return split_stats, action_rows, file_rows, overlap_rows


def build_targets(args):
    source_payload = load_task656_payload(args.source_payload_path)
    rows = [dict(row) for row in source_payload['rows']]
    scaling = build_scaling_tables(args.teacher_task_id)
    apply_variant_scores(rows, scaling)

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
            'train_active_success_count': int(train_stats['active_success_count']),
            'val_active_success_count': int(val_stats['active_success_count']),
            'train_failure_count': int(train_stats['failure_count']),
            'val_failure_count': int(val_stats['failure_count']),
            'train_success_ratio': float(train_stats['success_ratio']),
            'val_success_ratio': float(val_stats['success_ratio']),
            'train_active_success_ratio': float(train_stats['active_success_ratio']),
            'val_active_success_ratio': float(val_stats['active_success_ratio']),
            'train_overlap_ratio': float(train_stats['overlap_ratio']),
            'val_overlap_ratio': float(val_stats['overlap_ratio']),
            'train_weighted_failure_overlap': float(train_stats['weighted_failure_overlap']),
            'val_weighted_failure_overlap': float(val_stats['weighted_failure_overlap']),
            'train_mean_success_label': float(train_stats['mean_success_label']),
            'val_mean_success_label': float(val_stats['mean_success_label']),
            'train_success_mass': float(train_stats['success_mass']),
            'val_success_mass': float(val_stats['success_mass']),
            'train_avg_positive_prior_failure_prob': float(train_stats['avg_positive_prior_failure_prob']),
            'val_avg_positive_prior_failure_prob': float(val_stats['avg_positive_prior_failure_prob']),
            'train_avg_positive_failure_label': float(train_stats['avg_positive_failure_label']),
            'val_avg_positive_failure_label': float(val_stats['avg_positive_failure_label']),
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
                    'previous_yaw_deg': row['previous_yaw_deg'],
                    'prev_vs_base_yaw_dist_deg': row['prev_vs_base_yaw_dist_deg'],
                    'dist_bucket': row['dist_bucket'],
                    'top1_hold_margin': row['top1_hold_margin'],
                    'margin_bucket': row['margin_bucket'],
                    'ambiguity': row['ambiguity'],
                    'ambiguity_bucket': row['ambiguity_bucket'],
                    'soft_baseline': row['soft_baseline'],
                    'soft_failure_score': row['soft_failure_score'],
                    'action_scale': row['action_scale'],
                    'distance_scale': row['distance_scale'],
                    'margin_scale': row['margin_scale'],
                    'strict_success': row['strict_success'],
                    'strict_failure': row['strict_failure'],
                    'prior_success_prob': row['prior_success_prob'],
                    'prior_failure_prob': row['prior_failure_prob'],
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
    )[:600]

    payload = {
        'task': 'task657',
        'run_mode': args.run_mode,
        'teacher_task_id': str(args.teacher_task_id),
        'source_payload_path': args.source_payload_path,
        'subset_tag': source_payload.get('subset_tag', args.run_mode),
        'dataset_path': source_payload.get('dataset_path', ''),
        'base_checkpoint': source_payload.get('base_checkpoint', ''),
        'rows': rows,
        'variant_stats': variant_stats,
        'scaling': scaling,
    }
    ensure_dir(os.path.dirname(args.output_path))
    torch.save(payload, args.output_path)

    summary = {
        'task': 'task657',
        'purpose': 'Action-conditional refinement of task656 soft_success_score so it stays trainable but reduces contamination.',
        'why_drop_strict_relaxed': 'task656 strict/relaxed variants left smoke train_success_count at 0, so they are not viable learning targets.',
        'why_soft_trainable': 'task656 soft_success_score was the only target that produced non-zero train positives on smoke and small-val.',
        'why_action_refinement': 'task656 positives concentrated on a few actions and overlapped heavily with failure patterns, so refinement uses action/distance/margin-specific downweighting instead of global soft positives.',
        'run_mode': args.run_mode,
        'target_variants': {
            'soft_baseline': 'task656 soft_success_score 그대로',
            'soft_action_refined': 'soft baseline x stats-derived action scale',
            'soft_action_distance_refined': 'action-refined x distance-bucket scale',
            'soft_full_refined': 'action+distance refined x margin-bucket scale',
        },
        'variant_stats': variant_stats,
    }
    with open(args.summary_json, 'w', encoding='utf-8') as fid:
        json.dump(summary, fid, indent=2)
    with open(args.summary_md, 'w', encoding='utf-8') as fid:
        fid.write('# Task657 Target Build\n\n')
        fid.write(f'- run_mode: `{args.run_mode}`\n')
        fid.write(f'- source_payload_path: `{args.source_payload_path}`\n')
        fid.write(f'- why_drop_strict_relaxed: `{summary["why_drop_strict_relaxed"]}`\n')
        fid.write(f'- why_soft_trainable: `{summary["why_soft_trainable"]}`\n')
        fid.write(f'- why_action_refinement: `{summary["why_action_refinement"]}`\n')
        for row in variant_stats:
            fid.write(
                f'- {row["variant"]}: train_success_count=`{row["train_success_count"]}`, '
                f'val_success_count=`{row["val_success_count"]}`, '
                f'train_weighted_failure_overlap=`{row["train_weighted_failure_overlap"]:.4f}`, '
                f'val_weighted_failure_overlap=`{row["val_weighted_failure_overlap"]:.4f}`\n'
            )
    write_csv(args.variant_stats_csv, variant_stats, list(variant_stats[0].keys()))
    write_csv(args.coverage_csv, coverage_rows, list(coverage_rows[0].keys()))
    write_csv(args.action_distribution_csv, action_rows, list(action_rows[0].keys()))
    write_csv(args.file_distribution_csv, file_rows, list(file_rows[0].keys()))
    write_csv(args.overlap_csv, overlap_rows, list(overlap_rows[0].keys()))
    write_csv(args.example_cases_csv, example_rows, list(example_rows[0].keys()) if example_rows else ['run_mode'])
    write_csv(args.scaling_csv, scaling['rows'], list(scaling['rows'][0].keys()))
    print(json.dumps(summary, indent=2))


class Task657SanityDataset(Dataset):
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
    _checkpoint, base_wrapper = load_base_checkpoint(args.base_checkpoint, device)
    base_model = base_wrapper.base.to(device)
    base_model.eval()
    rows = target_payload['rows']
    train_rows = [row for row in rows if row['split'] == 'train']
    val_rows = [row for row in rows if row['split'] == 'val']
    train_dataset = Task657SanityDataset(dataset_payload, train_rows, args.variant, device, base_model)
    val_dataset = Task657SanityDataset(dataset_payload, val_rows, args.variant, device, base_model)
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
        'task': 'task657',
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
        fid.write('# Task657 Sanity Check\n\n')
        for key, value in summary.items():
            fid.write(f'- {key}: `{value}`\n')
    print(json.dumps(summary, indent=2))


def package(args):
    package_dir = os.path.join(os.getcwd(), 'results_l2', 'task657_package')
    ensure_dir(package_dir)
    target_variant_stats = []
    coverage_rows = []
    action_rows = []
    file_rows = []
    overlap_rows = []
    example_rows = []
    scaling_rows = []
    mode_summaries = {}
    for run_mode in ['smoke', 'smallval']:
        summary_path = os.path.join(os.getcwd(), 'results_l2', 'task657_targets', f'{run_mode}_t{args.teacher_task_id}', 'summary.json')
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
            ('action_conditional_scaling.csv', scaling_rows),
        ]:
            path = os.path.join(os.getcwd(), 'results_l2', 'task657_targets', f'{run_mode}_t{args.teacher_task_id}', rel_name)
            if os.path.isfile(path):
                with open(path, 'r', encoding='utf-8') as fid:
                    bucket.extend(list(csv.DictReader(fid)))

    sanity_rows = []
    for variant in TARGET_VARIANTS:
        sanity_path = os.path.join(os.getcwd(), 'policy_eval', f'task657_{variant}', 'summary.json')
        if os.path.isfile(sanity_path):
            with open(sanity_path, 'r', encoding='utf-8') as fid:
                sanity_rows.append(json.load(fid))

    smoke_rows = [row for row in target_variant_stats if row.get('run_mode') == 'smoke']
    baseline_row = next((row for row in smoke_rows if row['variant'] == 'soft_baseline'), None)
    best_variant = None
    best_rank = None
    for row in smoke_rows:
        if row['variant'] == 'soft_baseline':
            continue
        if int(row['train_success_count']) <= 0 or int(row['val_success_count']) <= 0:
            continue
        rank = (
            -float(row['train_weighted_failure_overlap']),
            -float(row['val_weighted_failure_overlap']),
            float(row['train_success_ratio']),
            float(row['train_mean_success_label']),
        )
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best_variant = row['variant']

    summary = {
        'task': 'task657',
        'purpose': 'Action-conditional refinement of task656 soft_success_score to preserve trainability while lowering contamination.',
        'why_drop_strict_relaxed': 'task656 strict/relaxed targets still had zero train positives on smoke, so they are no longer viable main targets.',
        'why_soft_trainable': 'soft_success_score was the only task656 target with non-zero smoke and small-val train positives.',
        'why_action_refinement': 'task656 soft positives were concentrated in a few actions and overlapped with failure-heavy patterns, so action/distance/margin-specific downweighting was added.',
        'smoke_summary': mode_summaries.get('smoke'),
        'smallval_summary': mode_summaries.get('smallval'),
        'best_trainable_variant': best_variant,
        'baseline_variant': baseline_row,
        'sanity_results': sanity_rows,
        'rl_worth_revisiting': False,
        'mainline_policy': 'task640v2_both',
    }
    with open(os.path.join(package_dir, 'summary.json'), 'w', encoding='utf-8') as fid:
        json.dump(summary, fid, indent=2)
    with open(os.path.join(package_dir, 'summary.md'), 'w', encoding='utf-8') as fid:
        fid.write('# Task657 Package\n\n')
        fid.write(f'- why_drop_strict_relaxed: `{summary["why_drop_strict_relaxed"]}`\n')
        fid.write(f'- why_soft_trainable: `{summary["why_soft_trainable"]}`\n')
        fid.write(f'- why_action_refinement: `{summary["why_action_refinement"]}`\n')
        fid.write(f'- best_trainable_variant: `{best_variant}`\n')
        fid.write(f'- rl_worth_revisiting: `{summary["rl_worth_revisiting"]}`\n')
        fid.write(f'- mainline_policy: `{summary["mainline_policy"]}`\n')
        if mode_summaries.get('smoke'):
            for row in mode_summaries['smoke']['variant_stats']:
                fid.write(
                    f'- smoke {row["variant"]}: train_success_count=`{row["train_success_count"]}`, '
                    f'val_success_count=`{row["val_success_count"]}`, '
                    f'train_weighted_failure_overlap=`{row["train_weighted_failure_overlap"]:.4f}`, '
                    f'val_weighted_failure_overlap=`{row["val_weighted_failure_overlap"]:.4f}`\n'
                )
        if mode_summaries.get('smallval'):
            for row in mode_summaries['smallval']['variant_stats']:
                fid.write(
                    f'- smallval {row["variant"]}: train_success_count=`{row["train_success_count"]}`, '
                    f'val_success_count=`{row["val_success_count"]}`, '
                    f'train_weighted_failure_overlap=`{row["train_weighted_failure_overlap"]:.4f}`, '
                    f'val_weighted_failure_overlap=`{row["val_weighted_failure_overlap"]:.4f}`\n'
                )
    write_csv(os.path.join(package_dir, 'target_variant_stats.csv'), target_variant_stats, list(target_variant_stats[0].keys()) if target_variant_stats else ['variant'])
    write_csv(os.path.join(package_dir, 'train_val_coverage.csv'), coverage_rows, list(coverage_rows[0].keys()) if coverage_rows else ['variant'])
    write_csv(os.path.join(package_dir, 'action_distribution.csv'), action_rows, list(action_rows[0].keys()) if action_rows else ['variant'])
    write_csv(os.path.join(package_dir, 'file_distribution.csv'), file_rows, list(file_rows[0].keys()) if file_rows else ['variant'])
    write_csv(os.path.join(package_dir, 'success_failure_overlap.csv'), overlap_rows, list(overlap_rows[0].keys()) if overlap_rows else ['variant'])
    write_csv(os.path.join(package_dir, 'example_cases.csv'), example_rows, list(example_rows[0].keys()) if example_rows else ['variant'])
    scaling_unique = []
    seen = set()
    for row in scaling_rows:
        key = (row.get('level'), row.get('key'))
        if key in seen:
            continue
        seen.add(key)
        scaling_unique.append(row)
    write_csv(os.path.join(package_dir, 'action_conditional_scaling.csv'), scaling_unique, list(scaling_unique[0].keys()) if scaling_unique else ['level'])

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
    ensure_dir(os.path.join(os.getcwd(), 'policy_eval', 'task657_sweep'))
    if smoke_results:
        write_csv(os.path.join(os.getcwd(), 'policy_eval', 'task657_sweep', 'smoke_results.csv'), smoke_results, list(smoke_results[0].keys()))
    else:
        with open(os.path.join(os.getcwd(), 'policy_eval', 'task657_sweep', 'smoke_results.csv'), 'w', encoding='utf-8') as fid:
            fid.write('variant,status,reason\n<none>,skipped,no sanity check run\n')
    print(json.dumps(summary, indent=2))


def build_parser():
    parser = argparse.ArgumentParser(description='Task657 action-conditional soft target refinement')
    sub = parser.add_subparsers(dest='cmd', required=True)

    p = sub.add_parser('build_targets')
    p.add_argument('--run-mode', required=True)
    p.add_argument('--teacher-task-id', default='612')
    p.add_argument('--source-payload-path', required=True)
    p.add_argument('--output-path', required=True)
    p.add_argument('--summary-json', required=True)
    p.add_argument('--summary-md', required=True)
    p.add_argument('--variant-stats-csv', required=True)
    p.add_argument('--coverage-csv', required=True)
    p.add_argument('--action-distribution-csv', required=True)
    p.add_argument('--file-distribution-csv', required=True)
    p.add_argument('--overlap-csv', required=True)
    p.add_argument('--example-cases-csv', required=True)
    p.add_argument('--scaling-csv', required=True)

    p = sub.add_parser('sanity_train')
    p.add_argument('--variant', required=True, choices=TARGET_VARIANTS)
    p.add_argument('--target-payload-path', required=True)
    p.add_argument('--base-checkpoint', required=True)
    p.add_argument('--device', default='cpu')
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--max-epochs', type=int, default=1)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--threshold', type=float, default=0.2)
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
