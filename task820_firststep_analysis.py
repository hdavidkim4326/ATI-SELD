import argparse
import csv
import json
import math
import os
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from task820_pipeline import (
    DenseSeldReward,
    build_state_vector,
    clip_angle_rad_to_range,
    default_paths,
    ensure_dir,
    load_policy,
    load_simulator,
    parse_float_tuple,
    pick_device,
    softmax_np,
    summarize_scalar_list,
)

EPS = 1e-8


def action_label(delta_deg):
    delta_deg = float(delta_deg)
    if abs(delta_deg - round(delta_deg)) < 1e-6:
        return f'{int(round(delta_deg)):+d}'
    return f'{delta_deg:+.3f}'


def write_csv(path, rows, fieldnames):
    ensure_dir(os.path.dirname(path))
    with open(path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def scalar_corr(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    if np.sum(mask) < 2:
        return None
    xv = x[mask]
    yv = y[mask]
    if float(np.std(xv)) < EPS or float(np.std(yv)) < EPS:
        return None
    return float(np.corrcoef(xv, yv)[0, 1])


def accuracy(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if y_true.size == 0:
        return 0.0
    return float(np.mean(y_true == y_pred))


def balanced_accuracy(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if y_true.size == 0:
        return 0.0
    classes = sorted(np.unique(y_true).tolist())
    recalls = []
    for cls in classes:
        mask = y_true == cls
        if not np.any(mask):
            continue
        recalls.append(float(np.mean(y_pred[mask] == cls)))
    return float(np.mean(recalls)) if recalls else 0.0


class LinearProbe(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        return self.linear(x)


class TinyMLPProbe(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        return self.net(x)


def standardize_train_test(x_train, x_test):
    mean = np.mean(x_train, axis=0, keepdims=True)
    std = np.std(x_train, axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    return (x_train - mean) / std, (x_test - mean) / std, mean.squeeze(0), std.squeeze(0)


def fit_probe_model(model, x_train, y_train, output_dim, epochs=200, lr=1e-2, weight_decay=1e-4):
    device = torch.device('cpu')
    model = model.to(device)
    x_train_t = torch.from_numpy(x_train).float().to(device)
    y_train_t = torch.from_numpy(y_train).long().to(device)
    class_counts = np.bincount(y_train, minlength=output_dim).astype(np.float32)
    class_weights = np.ones((output_dim,), dtype=np.float32)
    nonzero = class_counts > 0
    if np.any(nonzero):
        class_weights[nonzero] = float(y_train.shape[0]) / np.clip(class_counts[nonzero] * float(np.sum(nonzero)), 1.0, None)
    weight_t = torch.from_numpy(class_weights).float().to(device)
    criterion = nn.CrossEntropyLoss(weight=weight_t)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    for _ in range(int(epochs)):
        logits = model(x_train_t)
        loss = criterion(logits, y_train_t)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.eval()
    return model


def predict_probe(model, x):
    with torch.no_grad():
        logits = model(torch.from_numpy(x).float())
        pred = torch.argmax(logits, dim=-1).cpu().numpy().astype(np.int64, copy=False)
    return pred


def make_group_folds(groups, n_folds=4):
    unique_groups = sorted(set(groups))
    if len(unique_groups) <= 1:
        return []
    n_folds = min(int(n_folds), len(unique_groups))
    chunks = np.array_split(np.asarray(unique_groups, dtype=object), n_folds)
    return [set(chunk.tolist()) for chunk in chunks if len(chunk) > 0]


def run_group_probe(x, y, groups, model_kind='linear', n_folds=4, epochs=200, lr=1e-2):
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)
    groups = np.asarray(groups)
    classes = sorted(np.unique(y).tolist())
    class_to_idx = {cls: idx for idx, cls in enumerate(classes)}
    y_idx = np.asarray([class_to_idx[int(v)] for v in y], dtype=np.int64)
    folds = make_group_folds(groups.tolist(), n_folds=n_folds)
    if not folds:
        return {
            'n_samples': int(x.shape[0]),
            'n_classes': int(len(classes)),
            'accuracy_mean': None,
            'balanced_accuracy_mean': None,
            'folds': [],
            'class_values': classes,
        }
    fold_rows = []
    for test_groups in folds:
        test_mask = np.asarray([g in test_groups for g in groups], dtype=bool)
        train_mask = ~test_mask
        if np.sum(test_mask) == 0 or np.sum(train_mask) == 0:
            continue
        x_train, x_test, _, _ = standardize_train_test(x[train_mask], x[test_mask])
        y_train, y_test = y_idx[train_mask], y_idx[test_mask]
        output_dim = int(len(classes))
        if model_kind == 'mlp':
            model = TinyMLPProbe(x.shape[1], output_dim)
            model = fit_probe_model(model, x_train, y_train, output_dim, epochs=max(epochs, 250), lr=min(lr, 5e-3))
        else:
            model = LinearProbe(x.shape[1], output_dim)
            model = fit_probe_model(model, x_train, y_train, output_dim, epochs=epochs, lr=lr)
        pred_idx = predict_probe(model, x_test)
        pred = np.asarray([classes[int(v)] for v in pred_idx], dtype=np.int64)
        truth = np.asarray([classes[int(v)] for v in y_test], dtype=np.int64)
        fold_rows.append({
            'test_groups': sorted(list(test_groups)),
            'n_test': int(np.sum(test_mask)),
            'accuracy': accuracy(truth, pred),
            'balanced_accuracy': balanced_accuracy(truth, pred),
        })
    return {
        'n_samples': int(x.shape[0]),
        'n_classes': int(len(classes)),
        'accuracy_mean': float(np.mean([row['accuracy'] for row in fold_rows])) if fold_rows else None,
        'balanced_accuracy_mean': float(np.mean([row['balanced_accuracy'] for row in fold_rows])) if fold_rows else None,
        'folds': fold_rows,
        'class_values': classes,
    }


def fit_full_linear_probe_with_importance(x, y, groups, feature_names):
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)
    feature_names = list(feature_names)
    classes = sorted(np.unique(y).tolist())
    class_to_idx = {cls: idx for idx, cls in enumerate(classes)}
    y_idx = np.asarray([class_to_idx[int(v)] for v in y], dtype=np.int64)
    x_std, _, _, _ = standardize_train_test(x, x)
    model = LinearProbe(x.shape[1], len(classes))
    model = fit_probe_model(model, x_std, y_idx, len(classes), epochs=250, lr=1e-2)
    weight = model.linear.weight.detach().cpu().numpy().astype(np.float32, copy=False)
    group_slices = {
        'context': slice(0, 104),
        'score': slice(104, 112),
        'prob': slice(112, 120),
        'extras': slice(120, 127),
        'prev_action': slice(127, 130),
    }
    group_importance = {}
    for name, sl in group_slices.items():
        group_importance[name] = float(np.mean(np.abs(weight[:, sl])))
    top_binary = []
    if weight.shape[0] == 2:
        diff = np.abs(weight[1] - weight[0])
        top_idx = np.argsort(diff)[::-1][:10]
        top_binary = [{'feature': feature_names[int(i)], 'importance': float(diff[int(i)])} for i in top_idx]
    else:
        abs_weight = np.max(np.abs(weight), axis=0)
        top_idx = np.argsort(abs_weight)[::-1][:10]
        top_binary = [{'feature': feature_names[int(i)], 'importance': float(abs_weight[int(i)])} for i in top_idx]
    return {
        'class_values': classes,
        'group_importance_mean_abs_weight': group_importance,
        'top_features': top_binary,
    }


def feature_names_from_dim():
    names = []
    names.extend([f'context_{i:03d}' for i in range(104)])
    names.extend([f'score_{i}' for i in range(8)])
    names.extend([f'prob_{i}' for i in range(8)])
    names.extend([
        'curr_yaw_sin',
        'curr_yaw_cos',
        'prev_yaw_sin',
        'prev_yaw_cos',
        'yaw_distance_norm',
        'ambiguity',
        'l3_conf',
    ])
    names.extend(['prev_action_m15', 'prev_action_0', 'prev_action_p15'])
    return names


def best_action_summary(rows, margin_thresholds, high_margin_threshold=None):
    if not rows:
        return {}
    best_vals = [row['true_best_action_value'] for row in rows]
    counts = {}
    for val in best_vals:
        counts[val] = counts.get(val, 0) + 1
    margins = [row['reward_margin'] for row in rows]
    out = {
        'count': int(len(rows)),
        'true_best_distribution': counts,
        'p15_true_best_rate': float(np.mean([row['true_best_action_value'] == '+15' for row in rows])),
        'reward_margin_summary': summarize_scalar_list(margins),
        'reward_range_summary': summarize_scalar_list([row['reward_range'] for row in rows]),
        'reward_std_summary': summarize_scalar_list([row['reward_std'] for row in rows]),
        'greedy_accuracy': float(np.mean([row['greedy_correct'] for row in rows])),
        'always_p15_accuracy': float(np.mean([row['always_p15_correct'] for row in rows])),
    }
    out['tie_rate'] = {}
    for tau in margin_thresholds:
        key = f'margin_le_{tau:.4f}'.replace('.', 'p')
        out['tie_rate'][key] = float(np.mean([row['reward_margin'] <= tau for row in rows]))
    if high_margin_threshold is not None:
        out['high_margin_rate'] = float(np.mean([row['reward_margin'] >= high_margin_threshold for row in rows]))
    return out


def median_bucket(rows, field):
    arr = np.asarray([row[field] for row in rows], dtype=np.float32)
    threshold = float(np.median(arr)) if arr.size else 0.0
    bucketed = {'low': [], 'high': []}
    for row in rows:
        bucketed['high' if float(row[field]) >= threshold else 'low'].append(row)
    return threshold, bucketed


def analyze_split(split_name, sim_payload, model, reward_env, delta_actions_deg, initial_yaw_choices_deg, device, sample_temperature):
    zero_idx = int(np.argmin(np.abs(np.asarray(delta_actions_deg, dtype=np.float32))))
    task640_action_names = list(sim_payload['meta'].get('task640_action_names', [f'action_{i}' for i in range(8)]))
    rows = []
    counterfactual = defaultdict(list)
    file_rows = defaultdict(list)
    feature_cache = []
    for file_id in list(sim_payload.get('val_file_ids', [])):
        file_payload = sim_payload['files'][file_id]
        nseg = int(np.asarray(file_payload['segment_idx']).shape[0])
        for seg_idx in range(nseg):
            start_label_frame = int(file_payload['start_label_frame'][seg_idx])
            duration_frames = int(file_payload['duration_frames'][seg_idx])
            for initial_yaw_deg in tuple(float(v) for v in initial_yaw_choices_deg):
                state_np, prev_idx = build_state_vector(file_payload, seg_idx, math.radians(float(initial_yaw_deg)), zero_idx, delta_actions_deg)
                state = torch.from_numpy(state_np).unsqueeze(0).to(device)
                with torch.no_grad():
                    logits, _ = model(state)
                logits = logits.squeeze(0)
                raw_probs = torch.softmax(logits, dim=-1).cpu().numpy().astype(np.float32, copy=False)
                sample_probs = torch.softmax(logits / max(float(sample_temperature), EPS), dim=-1).cpu().numpy().astype(np.float32, copy=False)
                greedy_action_id = int(torch.argmax(logits).item())
                order_prob = np.argsort(raw_probs)[::-1]
                top1_id = int(order_prob[0])
                top2_id = int(order_prob[1])
                current_yaw_rad = math.radians(float(initial_yaw_deg))
                rewards = []
                after_losses = []
                loss_before = None
                for action_id, delta_deg in enumerate(delta_actions_deg):
                    next_yaw_rad = clip_angle_rad_to_range(current_yaw_rad + math.radians(float(delta_deg)), -90.0, 90.0)
                    reward, before, after = reward_env.segment_improvement(
                        file_id,
                        seg_idx,
                        start_label_frame,
                        duration_frames,
                        current_yaw_rad,
                        next_yaw_rad,
                    )
                    rewards.append(float(reward))
                    after_losses.append(float(after))
                    if loss_before is None:
                        loss_before = float(before)
                rewards = np.asarray(rewards, dtype=np.float32)
                reward_order = np.argsort(rewards)[::-1]
                true_best_action_id = int(reward_order[0])
                second_best_action_id = int(reward_order[1])
                reward_margin = float(rewards[true_best_action_id] - rewards[second_best_action_id])
                base_scores = np.asarray(file_payload['score_table'][seg_idx, prev_idx], dtype=np.float32)
                base_probs = softmax_np(base_scores)
                base_order = np.argsort(base_probs)[::-1]
                row = {
                    'state_id': f'{split_name}:{file_id}:{int(seg_idx)}:{int(round(initial_yaw_deg)):+d}',
                    'split': split_name,
                    'file': file_id,
                    'seg_idx': int(seg_idx),
                    'start_label_frame': int(start_label_frame),
                    'initial_yaw_deg': float(initial_yaw_deg),
                    'prev_yaw_bucket_deg': float(file_payload['task640_prev_yaw_deg'][prev_idx]),
                    'prev_yaw_bucket_idx': int(prev_idx),
                    'yaw_distance_norm': float(state_np[124]),
                    'ambiguity': float(state_np[125]),
                    'l3_conf': float(state_np[126]),
                    'base_action_id': int(base_order[0]),
                    'base_action_name': str(task640_action_names[int(base_order[0])]),
                    'base_top1_prob': float(base_probs[int(base_order[0])]),
                    'base_top2_prob': float(base_probs[int(base_order[1])]),
                    'base_prob_margin': float(base_probs[int(base_order[0])] - base_probs[int(base_order[1])]),
                    'r_m15': float(rewards[0]),
                    'r_0': float(rewards[1]),
                    'r_p15': float(rewards[2]),
                    'loss_before': float(loss_before),
                    'loss_after_m15': float(after_losses[0]),
                    'loss_after_0': float(after_losses[1]),
                    'loss_after_p15': float(after_losses[2]),
                    'true_best_action_id': int(true_best_action_id),
                    'true_best_action_value': action_label(delta_actions_deg[true_best_action_id]),
                    'second_best_action_id': int(second_best_action_id),
                    'second_best_action_value': action_label(delta_actions_deg[second_best_action_id]),
                    'reward_margin': float(reward_margin),
                    'reward_std': float(np.std(rewards)),
                    'reward_range': float(np.max(rewards) - np.min(rewards)),
                    'greedy_action_id': int(greedy_action_id),
                    'greedy_action_value': action_label(delta_actions_deg[greedy_action_id]),
                    'greedy_correct': int(greedy_action_id == true_best_action_id),
                    'always_p15_correct': int(true_best_action_id == 2),
                    'policy_prob_m15': float(raw_probs[0]),
                    'policy_prob_0': float(raw_probs[1]),
                    'policy_prob_p15': float(raw_probs[2]),
                    'sample_prob_m15': float(sample_probs[0]),
                    'sample_prob_0': float(sample_probs[1]),
                    'sample_prob_p15': float(sample_probs[2]),
                    'top1_prob': float(raw_probs[top1_id]),
                    'top2_prob': float(raw_probs[top2_id]),
                    'prob_margin': float(raw_probs[top1_id] - raw_probs[top2_id]),
                    'logit_margin': float(logits[top1_id].item() - logits[top2_id].item()),
                    'policy_entropy': float((-raw_probs * np.log(np.clip(raw_probs, EPS, None))).sum()),
                }
                rows.append(row)
                file_rows[file_id].append(row)
                counterfactual[(split_name, file_id, int(seg_idx))].append(row)
                feature_cache.append((state_np.astype(np.float32, copy=False), row))
    return rows, counterfactual, file_rows, feature_cache


def build_subset_summary(rows, high_margin_threshold):
    tie_thresholds = [1e-4, 1e-3, 1e-2]
    out = {'overall': best_action_summary(rows, tie_thresholds, high_margin_threshold)}
    initial_yaw = defaultdict(list)
    base_action = defaultdict(list)
    prev_yaw = defaultdict(list)
    file_map = defaultdict(list)
    for row in rows:
        initial_yaw[str(int(round(row['initial_yaw_deg'])))] .append(row)
        base_action[row['base_action_name']].append(row)
        prev_yaw[str(int(round(row['prev_yaw_bucket_deg'])))] .append(row)
        file_map[row['file']].append(row)
    out['by_initial_yaw'] = {k: best_action_summary(v, tie_thresholds, high_margin_threshold) for k, v in sorted(initial_yaw.items())}
    out['by_base_action'] = {k: best_action_summary(v, tie_thresholds, high_margin_threshold) for k, v in sorted(base_action.items())}
    out['by_prev_yaw_bucket'] = {k: best_action_summary(v, tie_thresholds, high_margin_threshold) for k, v in sorted(prev_yaw.items())}
    out['by_file'] = {k: best_action_summary(v, tie_thresholds, high_margin_threshold) for k, v in sorted(file_map.items())}
    for field, name in [('ambiguity', 'by_ambiguity_bucket'), ('l3_conf', 'by_l3_conf_bucket'), ('yaw_distance_norm', 'by_yaw_distance_bucket'), ('base_top1_prob', 'by_base_prob_bucket')]:
        threshold, buckets = median_bucket(rows, field)
        out[name] = {
            'threshold': float(threshold),
            'buckets': {bucket: best_action_summary(bucket_rows, tie_thresholds, high_margin_threshold) for bucket, bucket_rows in buckets.items()}
        }
    return out


def build_counterfactual_summary(counterfactual_rows):
    per_split = {}
    overall_true_same = []
    overall_greedy_same = []
    overall_true_unique = []
    overall_greedy_unique = []
    for split_name in sorted(set(k[0] for k in counterfactual_rows.keys())):
        split_groups = [rows for key, rows in counterfactual_rows.items() if key[0] == split_name]
        true_same = [len({row['true_best_action_value'] for row in rows}) == 1 for rows in split_groups]
        greedy_same = [len({row['greedy_action_value'] for row in rows}) == 1 for rows in split_groups]
        true_unique = [len({row['true_best_action_value'] for row in rows}) for rows in split_groups]
        greedy_unique = [len({row['greedy_action_value'] for row in rows}) for rows in split_groups]
        per_split[split_name] = {
            'state_groups': int(len(split_groups)),
            'same_true_best_across_init_yaws_rate': float(np.mean(true_same)) if true_same else 0.0,
            'same_greedy_across_init_yaws_rate': float(np.mean(greedy_same)) if greedy_same else 0.0,
            'mean_unique_true_best_actions_per_state': float(np.mean(true_unique)) if true_unique else 0.0,
            'mean_unique_greedy_actions_per_state': float(np.mean(greedy_unique)) if greedy_unique else 0.0,
        }
        overall_true_same.extend(true_same)
        overall_greedy_same.extend(greedy_same)
        overall_true_unique.extend(true_unique)
        overall_greedy_unique.extend(greedy_unique)
    return {
        'overall': {
            'state_groups': int(len(counterfactual_rows)),
            'same_true_best_across_init_yaws_rate': float(np.mean(overall_true_same)) if overall_true_same else 0.0,
            'same_greedy_across_init_yaws_rate': float(np.mean(overall_greedy_same)) if overall_greedy_same else 0.0,
            'mean_unique_true_best_actions_per_file': float(np.mean(overall_true_unique)) if overall_true_unique else 0.0,
            'mean_unique_greedy_actions_per_file': float(np.mean(overall_greedy_unique)) if overall_greedy_unique else 0.0,
        },
        'per_split': per_split,
    }


def build_file_shortcut_rows(file_rows):
    rows = []
    for file_id, vals in sorted(file_rows.items()):
        greedy_plus15_rate = float(np.mean([row['greedy_action_value'] == '+15' for row in vals]))
        same_greedy = []
        grouped = defaultdict(list)
        for row in vals:
            grouped[int(row['seg_idx'])].append(row)
        for _, group in grouped.items():
            same_greedy.append(len({row['greedy_action_value'] for row in group}) == 1)
        rows.append({
            'file': file_id,
            'states': int(len(vals)),
            'greedy_plus15_rate': greedy_plus15_rate,
            'true_best_plus15_rate': float(np.mean([row['true_best_action_value'] == '+15' for row in vals])),
            'greedy_accuracy': float(np.mean([row['greedy_correct'] for row in vals])),
            'always_p15_accuracy': float(np.mean([row['always_p15_correct'] for row in vals])),
            'mean_reward_margin': float(np.mean([row['reward_margin'] for row in vals])),
            'mean_prob_margin': float(np.mean([row['prob_margin'] for row in vals])),
            'mean_entropy': float(np.mean([row['policy_entropy'] for row in vals])),
            'same_greedy_across_init_yaws_rate': float(np.mean(same_greedy)) if same_greedy else 0.0,
            'shortcut_severity_proxy': float(greedy_plus15_rate * (1.0 - float(np.mean([row['greedy_correct'] for row in vals])))),
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description='Task820 first-step separability analysis')
    parser.add_argument('--teacher-task-id', default='612')
    parser.add_argument('--checkpoint-path', default='/home/hdavidkim/Audio/ATI_Audio_Prior/results_l2/task820_rl/task820_smoke_t612/best.pt')
    parser.add_argument('--evaluator-job-id', default='oracle612')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--initial-yaw-choices-deg', default='-30,0,30')
    parser.add_argument('--sample-temperature', type=float, default=1.25)
    parser.add_argument('--output-root', default='/home/hdavidkim/Audio/ATI_Audio_Prior/results_l2/task820_firststep_analysis')
    parser.add_argument('--splits', default='smoke,smallval')
    parser.add_argument('--probe-folds', type=int, default=4)
    args = parser.parse_args()

    set_seed = lambda seed: (np.random.seed(int(seed)), torch.manual_seed(int(seed)))
    set_seed(7)
    ensure_dir(args.output_root)

    ckpt, model = load_policy(args.checkpoint_path, device=pick_device(args.device))
    device = pick_device(args.device)
    model = model.to(device)
    model.eval()
    reward_env = DenseSeldReward(teacher_task_id=args.teacher_task_id, evaluator_job_id=args.evaluator_job_id, device=args.device)
    delta_actions_deg = tuple(float(v) for v in ckpt['delta_actions_deg'])
    initial_yaw_choices_deg = parse_float_tuple(args.initial_yaw_choices_deg)

    all_rows = []
    all_counterfactual = {}
    all_file_rows = defaultdict(list)
    split_feature_cache = {}
    requested_splits = [s.strip() for s in str(args.splits).split(',') if s.strip()]
    for split_name in requested_splits:
        sim_payload = load_simulator(default_paths(split_name, args.teacher_task_id)['simulator_path'])
        rows, counterfactual, file_rows, feature_cache = analyze_split(
            split_name=split_name,
            sim_payload=sim_payload,
            model=model,
            reward_env=reward_env,
            delta_actions_deg=delta_actions_deg,
            initial_yaw_choices_deg=initial_yaw_choices_deg,
            device=device,
            sample_temperature=args.sample_temperature,
        )
        all_rows.extend(rows)
        all_counterfactual.update(counterfactual)
        for file_id, vals in file_rows.items():
            all_file_rows[file_id].extend(vals)
        split_feature_cache[split_name] = feature_cache

    reward_margins = np.asarray([row['reward_margin'] for row in all_rows], dtype=np.float32)
    high_margin_threshold = float(np.percentile(reward_margins, 75)) if reward_margins.size else 0.0

    reward_table_path = os.path.join(args.output_root, 'first_step_reward_table.csv')
    reward_fieldnames = [
        'state_id', 'split', 'file', 'seg_idx', 'start_label_frame', 'initial_yaw_deg',
        'prev_yaw_bucket_deg', 'prev_yaw_bucket_idx', 'yaw_distance_norm', 'ambiguity', 'l3_conf',
        'base_action_id', 'base_action_name', 'base_top1_prob', 'base_top2_prob', 'base_prob_margin',
        'r_m15', 'r_0', 'r_p15', 'loss_before', 'loss_after_m15', 'loss_after_0', 'loss_after_p15',
        'true_best_action_id', 'true_best_action_value', 'second_best_action_id', 'second_best_action_value',
        'reward_margin', 'reward_std', 'reward_range',
    ]
    write_csv(reward_table_path, [{k: row[k] for k in reward_fieldnames} for row in all_rows], reward_fieldnames)

    greedy_vs_truebest_path = os.path.join(args.output_root, 'greedy_vs_truebest.csv')
    greedy_fieldnames = [
        'state_id', 'split', 'file', 'seg_idx', 'initial_yaw_deg',
        'greedy_action_id', 'greedy_action_value', 'true_best_action_id', 'true_best_action_value',
        'greedy_correct', 'always_p15_correct',
        'sample_prob_m15', 'sample_prob_0', 'sample_prob_p15',
        'policy_prob_m15', 'policy_prob_0', 'policy_prob_p15',
        'reward_margin', 'base_action_name', 'base_top1_prob',
    ]
    write_csv(greedy_vs_truebest_path, [{k: row[k] for k in greedy_fieldnames} for row in all_rows], greedy_fieldnames)

    flatness_vs_reward_path = os.path.join(args.output_root, 'flatness_vs_reward.csv')
    flatness_fieldnames = [
        'state_id', 'split', 'file', 'seg_idx', 'initial_yaw_deg',
        'policy_entropy', 'top1_prob', 'top2_prob', 'prob_margin', 'logit_margin',
        'reward_margin', 'reward_std', 'reward_range', 'greedy_action_value', 'true_best_action_value',
        'base_action_name', 'base_top1_prob', 'ambiguity', 'l3_conf', 'yaw_distance_norm',
    ]
    write_csv(flatness_vs_reward_path, [{k: row[k] for k in flatness_fieldnames} for row in all_rows], flatness_fieldnames)

    file_shortcut_path = os.path.join(args.output_root, 'file_shortcut_breakdown.csv')
    file_shortcut_rows = build_file_shortcut_rows(all_file_rows)
    file_fieldnames = list(file_shortcut_rows[0].keys()) if file_shortcut_rows else ['file']
    write_csv(file_shortcut_path, file_shortcut_rows, file_fieldnames)

    separability_summary = {
        'high_margin_threshold_p75': float(high_margin_threshold),
        'overall': build_subset_summary(all_rows, high_margin_threshold),
        'per_split': {},
    }
    for split_name in requested_splits:
        split_rows = [row for row in all_rows if row['split'] == split_name]
        separability_summary['per_split'][split_name] = build_subset_summary(split_rows, high_margin_threshold)
    with open(os.path.join(args.output_root, 'first_step_separability_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(separability_summary, f, indent=2)

    counterfactual_summary = build_counterfactual_summary(all_counterfactual)
    with open(os.path.join(args.output_root, 'counterfactual_yaw_sensitivity.json'), 'w', encoding='utf-8') as f:
        json.dump(counterfactual_summary, f, indent=2)

    overall_shortcut = {
        'n_states': int(len(all_rows)),
        'reward_margin_summary': summarize_scalar_list([row['reward_margin'] for row in all_rows]),
        'prob_margin_summary': summarize_scalar_list([row['prob_margin'] for row in all_rows]),
        'logit_margin_summary': summarize_scalar_list([row['logit_margin'] for row in all_rows]),
        'entropy_summary': summarize_scalar_list([row['policy_entropy'] for row in all_rows]),
        'greedy_accuracy': float(np.mean([row['greedy_correct'] for row in all_rows])) if all_rows else 0.0,
        'always_p15_accuracy': float(np.mean([row['always_p15_correct'] for row in all_rows])) if all_rows else 0.0,
        'reward_prob_margin_corr': scalar_corr([row['reward_margin'] for row in all_rows], [row['prob_margin'] for row in all_rows]),
        'reward_logit_margin_corr': scalar_corr([row['reward_margin'] for row in all_rows], [row['logit_margin'] for row in all_rows]),
        'reward_entropy_corr': scalar_corr([row['reward_margin'] for row in all_rows], [row['policy_entropy'] for row in all_rows]),
        'counterfactual': counterfactual_summary,
    }
    with open(os.path.join(args.output_root, 'overall_shortcut_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(overall_shortcut, f, indent=2)

    probe_results = {'split_used': 'smallval', 'feature_dim': 130, 'feature_names': feature_names_from_dim()}
    if 'smallval' in split_feature_cache:
        feats = split_feature_cache['smallval']
        x = np.stack([item[0] for item in feats], axis=0).astype(np.float32)
        rows_small = [item[1] for item in feats]
        groups = np.asarray([row['file'] for row in rows_small])
        y_3way = np.asarray([row['true_best_action_id'] for row in rows_small], dtype=np.int64)
        y_bin = np.asarray([1 if row['true_best_action_id'] == 2 else 0 for row in rows_small], dtype=np.int64)
        high_mask = np.asarray([row['reward_margin'] >= high_margin_threshold for row in rows_small], dtype=bool)

        probe_results['three_way_linear'] = run_group_probe(x, y_3way, groups, model_kind='linear', n_folds=args.probe_folds, epochs=200, lr=1e-2)
        probe_results['three_way_mlp'] = run_group_probe(x, y_3way, groups, model_kind='mlp', n_folds=args.probe_folds, epochs=250, lr=5e-3)
        probe_results['binary_p15best_linear'] = run_group_probe(x, y_bin, groups, model_kind='linear', n_folds=args.probe_folds, epochs=200, lr=1e-2)
        probe_results['binary_p15best_mlp'] = run_group_probe(x, y_bin, groups, model_kind='mlp', n_folds=args.probe_folds, epochs=250, lr=5e-3)
        probe_results['high_margin_threshold'] = float(high_margin_threshold)
        if np.sum(high_mask) >= 100 and len(set(groups[high_mask].tolist())) > 1:
            probe_results['three_way_high_margin_linear'] = run_group_probe(
                x[high_mask], y_3way[high_mask], groups[high_mask], model_kind='linear', n_folds=args.probe_folds, epochs=250, lr=1e-2
            )
            probe_results['three_way_high_margin_mlp'] = run_group_probe(
                x[high_mask], y_3way[high_mask], groups[high_mask], model_kind='mlp', n_folds=args.probe_folds, epochs=300, lr=5e-3
            )
        else:
            probe_results['three_way_high_margin_linear'] = None
            probe_results['three_way_high_margin_mlp'] = None
        probe_results['linear_importance_three_way'] = fit_full_linear_probe_with_importance(x, y_3way, groups, feature_names_from_dim())
        probe_results['linear_importance_binary'] = fit_full_linear_probe_with_importance(x, y_bin, groups, feature_names_from_dim())
    with open(os.path.join(args.output_root, 'probe_results.json'), 'w', encoding='utf-8') as f:
        json.dump(probe_results, f, indent=2)

    print(json.dumps({
        'output_root': args.output_root,
        'n_rows': len(all_rows),
        'high_margin_threshold': high_margin_threshold,
        'greedy_accuracy': overall_shortcut['greedy_accuracy'],
        'always_p15_accuracy': overall_shortcut['always_p15_accuracy'],
    }, indent=2))


if __name__ == '__main__':
    main()
