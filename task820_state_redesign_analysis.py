import argparse
import csv
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from task820_firststep_analysis import (
    accuracy,
    balanced_accuracy,
    fit_full_linear_probe_with_importance,
    run_group_probe,
    scalar_corr,
)
from task820_pipeline import DenseSeldReward, default_paths, load_simulator, pick_device
from task820_state_features import build_state_vector_variant, feature_names_for_variant


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


class LinearRegressor(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, x):
        return self.linear(x).squeeze(-1)


class TinyMLPRegressor(nn.Module):
    def __init__(self, input_dim, hidden_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def standardize_train_test(x_train, x_test):
    mean = np.mean(x_train, axis=0, keepdims=True)
    std = np.std(x_train, axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    return (x_train - mean) / std, (x_test - mean) / std


def fit_regressor(model, x_train, y_train, epochs=200, lr=1e-2, weight_decay=1e-4):
    x_t = torch.from_numpy(x_train).float()
    y_t = torch.from_numpy(y_train).float()
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    for _ in range(int(epochs)):
        pred = model(x_t)
        loss = criterion(pred, y_t)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.eval()
    return model


def predict_regressor(model, x_test):
    with torch.no_grad():
        return model(torch.from_numpy(x_test).float()).cpu().numpy().astype(np.float32, copy=False)


def make_group_folds(groups, n_folds=4):
    uniq = sorted(set(groups))
    if len(uniq) <= 1:
        return []
    n_folds = min(int(n_folds), len(uniq))
    chunks = np.array_split(np.asarray(uniq, dtype=object), n_folds)
    return [set(chunk.tolist()) for chunk in chunks if len(chunk) > 0]


def run_group_regression_probe(x, y, groups, model_kind='linear', n_folds=4):
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    groups = np.asarray(groups)
    folds = make_group_folds(groups.tolist(), n_folds=n_folds)
    rows = []
    for test_groups in folds:
        test_mask = np.asarray([g in test_groups for g in groups], dtype=bool)
        train_mask = ~test_mask
        if np.sum(train_mask) == 0 or np.sum(test_mask) == 0:
            continue
        x_train, x_test = standardize_train_test(x[train_mask], x[test_mask])
        y_train, y_test = y[train_mask], y[test_mask]
        if model_kind == 'mlp':
            model = TinyMLPRegressor(x.shape[1], hidden_dim=32)
            model = fit_regressor(model, x_train, y_train, epochs=300, lr=5e-3)
        else:
            model = LinearRegressor(x.shape[1])
            model = fit_regressor(model, x_train, y_train, epochs=200, lr=1e-2)
        pred = predict_regressor(model, x_test)
        rows.append({
            'test_groups': sorted(list(test_groups)),
            'n_test': int(np.sum(test_mask)),
            'corr': scalar_corr(pred, y_test),
            'mae': float(np.mean(np.abs(pred - y_test))),
        })
    return {
        'n_samples': int(x.shape[0]),
        'corr_mean': float(np.mean([row['corr'] for row in rows if row['corr'] is not None])) if rows else None,
        'mae_mean': float(np.mean([row['mae'] for row in rows])) if rows else None,
        'folds': rows,
    }


def load_reward_rows(csv_path):
    with open(csv_path, 'r', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    out = []
    for row in rows:
        out.append({
            'state_id': row['state_id'],
            'split': row['split'],
            'file': row['file'],
            'seg_idx': int(row['seg_idx']),
            'initial_yaw_deg': float(row['initial_yaw_deg']),
            'true_best_action_id': int(row['true_best_action_id']),
            'true_best_action_value': row['true_best_action_value'],
            'reward_margin': float(row['reward_margin']),
        })
    return out


def build_variant_dataset(variant_name, reward_env, sim_payload, rows, delta_actions_deg):
    zero_idx = int(np.argmin(np.abs(np.asarray(delta_actions_deg, dtype=np.float32))))
    x = []
    y3 = []
    ybin = []
    margin = []
    files = []
    feature_rows = []
    for row in rows:
        file_payload = sim_payload['files'][row['file']]
        state_vec, _ = build_state_vector_variant(
            variant_name,
            reward_env,
            file_payload,
            row['seg_idx'],
            math.radians(float(row['initial_yaw_deg'])),
            zero_idx,
            delta_actions_deg,
        )
        x.append(state_vec)
        y3.append(int(row['true_best_action_id']))
        ybin.append(1 if int(row['true_best_action_id']) == 2 else 0)
        margin.append(float(row['reward_margin']))
        files.append(str(row['file']))
        feature_rows.append(row)
    return {
        'x': np.stack(x, axis=0).astype(np.float32),
        'y3': np.asarray(y3, dtype=np.int64),
        'ybin': np.asarray(ybin, dtype=np.int64),
        'margin': np.asarray(margin, dtype=np.float32),
        'groups': np.asarray(files),
        'rows': feature_rows,
    }


def main():
    parser = argparse.ArgumentParser(description='Task820 state redesign offline probe bake-off')
    parser.add_argument('--teacher-task-id', default='612')
    parser.add_argument('--reward-table-csv', default='/home/hdavidkim/Audio/ATI_Audio_Prior/results_l2/task820_firststep_analysis/first_step_reward_table.csv')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--output-root', default='/home/hdavidkim/Audio/ATI_Audio_Prior/results_l2/task820_state_redesign')
    parser.add_argument('--probe-folds', type=int, default=4)
    args = parser.parse_args()

    ensure_dir(args.output_root)
    rows = load_reward_rows(args.reward_table_csv)
    smallval_rows = [row for row in rows if row['split'] == 'smallval']
    high_margin_threshold = float(np.percentile(np.asarray([row['reward_margin'] for row in smallval_rows], dtype=np.float32), 75))

    sim_payload = load_simulator(default_paths('smallval', args.teacher_task_id)['simulator_path'])
    reward_env = DenseSeldReward(teacher_task_id=args.teacher_task_id, evaluator_job_id='oracle612', device=args.device)
    delta_actions_deg = (-15.0, 0.0, 15.0)

    variants = [
        ('baseline', 'Baseline current state'),
        ('state_a', 'State-A candidate-relative directional evidence'),
        ('state_aplus', 'State-A+ candidate contrasts and current-yaw improvements'),
    ]
    comparison_rows = []
    detailed = {}
    for variant_name, description in variants:
        dataset = build_variant_dataset(variant_name, reward_env, sim_payload, smallval_rows, delta_actions_deg)
        high_mask = dataset['margin'] >= high_margin_threshold
        three_way = run_group_probe(dataset['x'], dataset['y3'], dataset['groups'], model_kind='mlp', n_folds=args.probe_folds, epochs=250, lr=5e-3)
        binary = run_group_probe(dataset['x'], dataset['ybin'], dataset['groups'], model_kind='mlp', n_folds=args.probe_folds, epochs=250, lr=5e-3)
        high_three_way = run_group_probe(dataset['x'][high_mask], dataset['y3'][high_mask], dataset['groups'][high_mask], model_kind='mlp', n_folds=args.probe_folds, epochs=300, lr=5e-3)
        margin_reg = run_group_regression_probe(dataset['x'], dataset['margin'], dataset['groups'], model_kind='linear', n_folds=args.probe_folds)
        feature_names = feature_names_for_variant(variant_name, delta_actions_deg)
        importance = fit_full_linear_probe_with_importance(dataset['x'], dataset['y3'], dataset['groups'], feature_names)
        detailed[variant_name] = {
            'description': description,
            'feature_dim': int(dataset['x'].shape[1]),
            'three_way_probe': three_way,
            'binary_probe': binary,
            'high_margin_three_way_probe': high_three_way,
            'margin_regression_probe': margin_reg,
            'feature_importance_linear': importance,
        }
        comparison_rows.append({
            'variant': variant_name,
            'description': description,
            'feature_dim': int(dataset['x'].shape[1]),
            'three_way_accuracy': three_way['accuracy_mean'],
            'three_way_balanced_accuracy': three_way['balanced_accuracy_mean'],
            'high_margin_three_way_accuracy': None if high_three_way['accuracy_mean'] is None else high_three_way['accuracy_mean'],
            'high_margin_three_way_balanced_accuracy': None if high_three_way['balanced_accuracy_mean'] is None else high_three_way['balanced_accuracy_mean'],
            'binary_p15best_accuracy': binary['accuracy_mean'],
            'binary_p15best_balanced_accuracy': binary['balanced_accuracy_mean'],
            'reward_margin_corr': margin_reg['corr_mean'],
            'reward_margin_mae': margin_reg['mae_mean'],
        })

    # choose best by balanced accuracy first, then high-margin accuracy, then margin corr
    best_row = sorted(
        comparison_rows,
        key=lambda row: (
            -float(row['three_way_balanced_accuracy'] if row['three_way_balanced_accuracy'] is not None else -1e9),
            -float(row['high_margin_three_way_accuracy'] if row['high_margin_three_way_accuracy'] is not None else -1e9),
            -float(row['reward_margin_corr'] if row['reward_margin_corr'] is not None else -1e9),
        ),
    )[0]

    comparison_csv = os.path.join(args.output_root, 'probe_comparison.csv')
    with open(comparison_csv, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(comparison_rows[0].keys()))
        writer.writeheader()
        writer.writerows(comparison_rows)

    state_aplus_comparison_csv = os.path.join(args.output_root, 'stateAplus_probe_comparison.csv')
    with open(state_aplus_comparison_csv, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(comparison_rows[0].keys()))
        writer.writeheader()
        writer.writerows(comparison_rows)

    importance_csv = os.path.join(args.output_root, 'stateAplus_feature_importance.csv')
    top_features = detailed['state_aplus']['feature_importance_linear']['top_features']
    with open(importance_csv, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['rank', 'feature', 'importance'])
        writer.writeheader()
        for rank, item in enumerate(top_features, start=1):
            writer.writerow({
                'rank': rank,
                'feature': item['feature'],
                'importance': item['importance'],
            })

    summary = {
        'high_margin_threshold': float(high_margin_threshold),
        'comparison_rows': comparison_rows,
        'best_candidate': best_row,
        'detailed': detailed,
    }
    with open(os.path.join(args.output_root, 'state_redesign_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)

    print(json.dumps({
        'best_candidate': best_row,
        'output_root': args.output_root,
        'stateAplus_probe_comparison_csv': state_aplus_comparison_csv,
        'stateAplus_feature_importance_csv': importance_csv,
    }, indent=2))


if __name__ == '__main__':
    main()
