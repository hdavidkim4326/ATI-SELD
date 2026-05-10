import argparse
import csv
import hashlib
import json
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from task820_pipeline import (
    DenseSeldReward,
    clip_angle_rad_to_range,
    default_paths,
    deterministic_initial_yaw_deg,
    ensure_dir,
    evaluate_induced_seld_local,
    extract_seld_scalar,
    histogram_entropy,
    load_simulator,
    normalize_initial_yaw_deg,
    parse_float_tuple,
    pick_device,
    prefix_token,
    read_ref_summary,
    rollout_stats_from_action_ids,
    summarize_scalar_list,
    yaw_deg_to_bin,
    write_constant_rollout_csv,
)
from task820_state_features import build_state_vector_variant

EPS = 1e-8
DELTA_ACTIONS_DEG = (-15.0, 0.0, 15.0)
DEFAULT_STATE_VARIANTS = ('baseline', 'state_a')
ZERO_ACTION_IDX = int(np.argmin(np.abs(np.asarray(DELTA_ACTIONS_DEG, dtype=np.float32))))
NONZERO_ACTION_IDXS = tuple(i for i in range(len(DELTA_ACTIONS_DEG)) if i != ZERO_ACTION_IDX)


def set_seed(seed):
    seed = int(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def softmax_np(x):
    x = np.asarray(x, dtype=np.float32)
    x = x - float(np.max(x))
    exp_x = np.exp(x)
    return exp_x / np.clip(np.sum(exp_x), EPS, None)


def action_label(delta_deg):
    delta = float(delta_deg)
    if abs(delta - round(delta)) < 1e-6:
        return f'{int(round(delta)):+d}'
    return f'{delta:+.3f}'


def parse_int_tuple(text):
    return tuple(int(x) for x in str(text).split(',') if str(x).strip())


class BanditPolicyNet(nn.Module):
    def __init__(self, input_dim, action_dim, hidden_dim=128):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.policy_head = nn.Linear(hidden_dim, action_dim)

    def forward(self, x):
        h = self.trunk(x)
        logits = self.policy_head(h)
        dummy_value = torch.zeros((x.shape[0],), dtype=logits.dtype, device=logits.device)
        return logits, dummy_value


class AbstainingBanditPolicyNet(nn.Module):
    def __init__(self, input_dim, hidden_dim=128):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.gate_head = nn.Linear(hidden_dim, 1)
        self.action_head = nn.Linear(hidden_dim, len(NONZERO_ACTION_IDXS))

    def forward(self, x):
        h = self.trunk(x)
        gate_logit = self.gate_head(h).squeeze(-1)
        action_logits = self.action_head(h)
        dummy_value = torch.zeros((x.shape[0],), dtype=action_logits.dtype, device=action_logits.device)
        return gate_logit, action_logits, dummy_value


class ActionConditionedScorerNet(nn.Module):
    def __init__(self, input_dim, action_dim, hidden_dim=128, action_embed_dim=8):
        super().__init__()
        self.action_dim = int(action_dim)
        self.state_trunk = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.action_embed = nn.Embedding(self.action_dim, int(action_embed_dim))
        self.score_head = nn.Sequential(
            nn.Linear(hidden_dim + int(action_embed_dim), hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x, action_idx):
        if action_idx.dtype != torch.long:
            action_idx = action_idx.long()
        h = self.state_trunk(x)
        a = self.action_embed(action_idx)
        return self.score_head(torch.cat([h, a], dim=-1)).squeeze(-1)

    def score_all_actions(self, x):
        scores = []
        for action_idx in range(self.action_dim):
            action_tensor = torch.full((x.shape[0],), int(action_idx), dtype=torch.long, device=x.device)
            scores.append(self.forward(x, action_tensor))
        return torch.stack(scores, dim=-1)


def collect_split_dataset(
    sim_payload,
    file_ids,
    reward_env,
    current_yaw_choices_deg,
    prev_action_ids,
    state_variants,
):
    reward_rows = []
    feature_lists = {variant: [] for variant in state_variants}
    best_actions = []
    margins = []
    files = []
    seg_idxs = []
    current_yaws = []
    prev_actions = []
    reward_tables = []

    for file_id in file_ids:
        file_payload = sim_payload['files'][file_id]
        nseg = int(np.asarray(file_payload['segment_idx']).shape[0])
        for seg_idx in range(nseg):
            start_label_frame = int(file_payload['start_label_frame'][seg_idx])
            duration_frames = int(file_payload['duration_frames'][seg_idx])
            for yaw_deg in current_yaw_choices_deg:
                current_yaw_rad = math.radians(float(yaw_deg))
                rewards = []
                for delta_deg in DELTA_ACTIONS_DEG:
                    next_yaw_rad = clip_angle_rad_to_range(current_yaw_rad + math.radians(float(delta_deg)), -90.0, 90.0)
                    reward, _, _ = reward_env.segment_improvement(
                        file_id,
                        seg_idx,
                        start_label_frame,
                        duration_frames,
                        current_yaw_rad,
                        next_yaw_rad,
                    )
                    rewards.append(float(reward))
                rewards = np.asarray(rewards, dtype=np.float32)
                order = np.argsort(rewards)[::-1]
                best_idx = int(order[0])
                second_idx = int(order[1])
                margin = float(rewards[best_idx] - rewards[second_idx])

                for prev_action_idx in prev_action_ids:
                    for variant in state_variants:
                        state_vec, _ = build_state_vector_variant(
                            variant,
                            reward_env,
                            file_payload,
                            seg_idx,
                            current_yaw_rad,
                            int(prev_action_idx),
                            DELTA_ACTIONS_DEG,
                        )
                        feature_lists[variant].append(state_vec.astype(np.float32, copy=False))
                    reward_tables.append(rewards.astype(np.float32, copy=False))
                    best_actions.append(best_idx)
                    margins.append(margin)
                    files.append(str(file_id))
                    seg_idxs.append(int(seg_idx))
                    current_yaws.append(float(yaw_deg))
                    prev_actions.append(int(prev_action_idx))
                    reward_rows.append({
                        'file': str(file_id),
                        'seg_idx': int(seg_idx),
                        'current_yaw_deg': float(yaw_deg),
                        'prev_action_idx': int(prev_action_idx),
                        'r_m15': float(rewards[0]),
                        'r_0': float(rewards[1]),
                        'r_p15': float(rewards[2]),
                        'best_action_idx': int(best_idx),
                        'best_action_label': action_label(DELTA_ACTIONS_DEG[best_idx]),
                        'reward_margin': float(margin),
                    })

    out = {
        'reward_table': np.stack(reward_tables, axis=0).astype(np.float32),
        'best_action': np.asarray(best_actions, dtype=np.int64),
        'reward_margin': np.asarray(margins, dtype=np.float32),
        'file_id': np.asarray(files),
        'seg_idx': np.asarray(seg_idxs, dtype=np.int64),
        'current_yaw_deg': np.asarray(current_yaws, dtype=np.float32),
        'prev_action_idx': np.asarray(prev_actions, dtype=np.int64),
        'reward_rows': reward_rows,
    }
    for variant in state_variants:
        out[f'x_{variant}'] = np.stack(feature_lists[variant], axis=0).astype(np.float32)
    return out


def build_dataset(args):
    set_seed(args.seed)
    reward_env = DenseSeldReward(
        teacher_task_id=args.teacher_task_id,
        evaluator_job_id=args.evaluator_job_id,
        device=args.device,
    )
    sim_payload = load_simulator(args.simulator_path)
    current_yaw_choices_deg = parse_float_tuple(args.current_yaw_choices_deg)
    prev_action_ids = parse_int_tuple(args.prev_action_ids)
    state_variants = tuple(str(v).strip() for v in str(args.state_variants).split(',') if str(v).strip())

    train_data = collect_split_dataset(
        sim_payload=sim_payload,
        file_ids=list(sim_payload.get('train_file_ids', [])),
        reward_env=reward_env,
        current_yaw_choices_deg=current_yaw_choices_deg,
        prev_action_ids=prev_action_ids,
        state_variants=state_variants,
    )
    val_data = collect_split_dataset(
        sim_payload=sim_payload,
        file_ids=list(sim_payload.get('val_file_ids', [])),
        reward_env=reward_env,
        current_yaw_choices_deg=current_yaw_choices_deg,
        prev_action_ids=prev_action_ids,
        state_variants=state_variants,
    )

    ensure_dir(os.path.dirname(args.dataset_npz))
    save_dict = {
        'delta_actions_deg': np.asarray(DELTA_ACTIONS_DEG, dtype=np.float32),
        'current_yaw_choices_deg': np.asarray(current_yaw_choices_deg, dtype=np.float32),
        'prev_action_ids': np.asarray(prev_action_ids, dtype=np.int64),
    }
    for prefix, payload in [('train', train_data), ('val', val_data)]:
        save_dict[f'{prefix}_reward_table'] = payload['reward_table']
        save_dict[f'{prefix}_best_action'] = payload['best_action']
        save_dict[f'{prefix}_reward_margin'] = payload['reward_margin']
        save_dict[f'{prefix}_file_id'] = payload['file_id']
        save_dict[f'{prefix}_seg_idx'] = payload['seg_idx']
        save_dict[f'{prefix}_current_yaw_deg'] = payload['current_yaw_deg']
        save_dict[f'{prefix}_prev_action_idx'] = payload['prev_action_idx']
        for variant in state_variants:
            save_dict[f'{prefix}_x_{variant}'] = payload[f'x_{variant}']
    np.savez_compressed(args.dataset_npz, **save_dict)

    metadata_csv = args.metadata_csv
    ensure_dir(os.path.dirname(metadata_csv))
    with open(metadata_csv, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(
            f,
            fieldnames=['split', 'file', 'seg_idx', 'current_yaw_deg', 'prev_action_idx', 'r_m15', 'r_0', 'r_p15', 'best_action_idx', 'best_action_label', 'reward_margin'],
        )
        writer.writeheader()
        for split_name, payload in [('train', train_data), ('val', val_data)]:
            for row in payload['reward_rows']:
                writer.writerow({'split': split_name, **row})

    summary = {
        'task': 'task830',
        'branch_type': 'full_information_contextual_bandit_dataset',
        'teacher_task_id': str(args.teacher_task_id),
        'simulator_path': args.simulator_path,
        'delta_actions_deg': list(DELTA_ACTIONS_DEG),
        'current_yaw_choices_deg': list(current_yaw_choices_deg),
        'prev_action_ids': list(prev_action_ids),
        'state_variants': list(state_variants),
        'train_samples': int(train_data['best_action'].shape[0]),
        'val_samples': int(val_data['best_action'].shape[0]),
        'train_best_action_histogram': np.bincount(train_data['best_action'], minlength=len(DELTA_ACTIONS_DEG)).astype(int).tolist(),
        'val_best_action_histogram': np.bincount(val_data['best_action'], minlength=len(DELTA_ACTIONS_DEG)).astype(int).tolist(),
        'train_reward_margin_summary': summarize_scalar_list(train_data['reward_margin']),
        'val_reward_margin_summary': summarize_scalar_list(val_data['reward_margin']),
        'dataset_npz': args.dataset_npz,
        'metadata_csv': args.metadata_csv,
    }
    with open(args.summary_json, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


def stable_reward_soft_targets(reward_table, tau_r):
    scaled = reward_table / max(float(tau_r), EPS)
    scaled = scaled - np.max(scaled, axis=1, keepdims=True)
    exp_scaled = np.exp(scaled)
    return exp_scaled / np.clip(np.sum(exp_scaled, axis=1, keepdims=True), EPS, None)


def stable_reward_soft_targets_subset(reward_table, action_indices, tau_r):
    action_indices = tuple(int(i) for i in action_indices)
    return stable_reward_soft_targets(reward_table[:, action_indices], tau_r)


def build_effective_action_probs(gate_prob, nonzero_probs):
    gate_prob = np.asarray(gate_prob, dtype=np.float32)
    nonzero_probs = np.asarray(nonzero_probs, dtype=np.float32)
    effective = np.zeros((gate_prob.shape[0], len(DELTA_ACTIONS_DEG)), dtype=np.float32)
    effective[:, ZERO_ACTION_IDX] = 1.0 - gate_prob
    for local_idx, global_idx in enumerate(NONZERO_ACTION_IDXS):
        effective[:, global_idx] = gate_prob * nonzero_probs[:, local_idx]
    return effective


def compute_abstention_targets(reward_table, gain_threshold, margin_threshold):
    reward_table = np.asarray(reward_table, dtype=np.float32)
    nonzero_reward = reward_table[:, NONZERO_ACTION_IDXS]
    best_nonzero_local = np.argmax(nonzero_reward, axis=1).astype(np.int64)
    best_nonzero_global = np.asarray([NONZERO_ACTION_IDXS[idx] for idx in best_nonzero_local.tolist()], dtype=np.int64)
    best_nonzero_reward = nonzero_reward[np.arange(nonzero_reward.shape[0]), best_nonzero_local]
    keep_reward = reward_table[:, ZERO_ACTION_IDX]
    best_reward = np.max(reward_table, axis=1)
    second_reward = np.partition(reward_table, -2, axis=1)[:, -2]
    reward_margin = best_reward - second_reward
    intervene_gain = best_nonzero_reward - keep_reward
    intervene_target = (
        (intervene_gain > float(gain_threshold))
        & (reward_margin > float(margin_threshold))
        & (best_nonzero_reward > keep_reward)
    ).astype(np.float32)
    return {
        'intervene_target': intervene_target.astype(np.float32),
        'chooser_target_local': best_nonzero_local.astype(np.int64),
        'chooser_target_global': best_nonzero_global.astype(np.int64),
        'intervene_gain': intervene_gain.astype(np.float32),
        'reward_margin': reward_margin.astype(np.float32),
        'keep_reward': keep_reward.astype(np.float32),
        'best_nonzero_reward': best_nonzero_reward.astype(np.float32),
        'intervene_target_summary': {
            'positive_rate': float(np.mean(intervene_target)),
            'count_positive': int(np.sum(intervene_target > 0.5)),
            'count_total': int(intervene_target.shape[0]),
            'intervene_gain_summary': summarize_scalar_list(intervene_gain),
            'reward_margin_summary': summarize_scalar_list(reward_margin),
            'chooser_target_histogram': np.bincount(best_nonzero_local, minlength=len(NONZERO_ACTION_IDXS)).astype(int).tolist(),
            'chooser_target_global_histogram': np.bincount(best_nonzero_global, minlength=len(DELTA_ACTIONS_DEG)).astype(int).tolist(),
        },
    }


def compute_gate_sample_weights(
    abstain_payload,
    gain_threshold,
    margin_threshold,
    mode='none',
    margin_scale=0.01,
    positive_boost=1.0,
    near_tie_band=0.003,
    near_tie_weight=0.5,
    weight_clip_min=0.25,
    weight_clip_max=4.0,
):
    mode = str(mode)
    nrows = int(abstain_payload['intervene_target'].shape[0])
    if mode == 'none':
        weights = np.ones((nrows,), dtype=np.float32)
        return {
            'sample_weight': weights,
            'mode': mode,
            'summary': summarize_scalar_list(weights),
            'positive_summary': summarize_scalar_list(weights[abstain_payload['intervene_target'] > 0.5]) if np.any(abstain_payload['intervene_target'] > 0.5) else None,
            'negative_summary': summarize_scalar_list(weights[abstain_payload['intervene_target'] <= 0.5]) if np.any(abstain_payload['intervene_target'] <= 0.5) else None,
        }

    intervene_target = np.asarray(abstain_payload['intervene_target'], dtype=np.float32)
    intervene_gain = np.asarray(abstain_payload['intervene_gain'], dtype=np.float32)
    reward_margin = np.asarray(abstain_payload['reward_margin'], dtype=np.float32)
    weights = np.ones((nrows,), dtype=np.float32)
    positive_mask = intervene_target > 0.5
    negative_mask = ~positive_mask

    if np.any(positive_mask):
        gain_strength = np.clip(
            (intervene_gain[positive_mask] - float(gain_threshold)) / max(float(margin_scale), EPS),
            0.0,
            1.0,
        )
        margin_strength = np.clip(
            (reward_margin[positive_mask] - float(margin_threshold)) / max(float(margin_scale), EPS),
            0.0,
            1.0,
        )
        positive_strength = 0.5 * (gain_strength + margin_strength)
        weights[positive_mask] = 1.0 + float(positive_boost) * positive_strength

    if np.any(negative_mask):
        gain_gap = float(gain_threshold) - intervene_gain[negative_mask]
        margin_gap = float(margin_threshold) - reward_margin[negative_mask]
        near_tie_negative = (gain_gap <= float(near_tie_band)) | (margin_gap <= float(near_tie_band))
        weights[negative_mask] = np.where(
            near_tie_negative,
            float(near_tie_weight),
            1.0,
        ).astype(np.float32)

    weights = weights / np.clip(np.mean(weights), EPS, None)
    weights = np.clip(weights, float(weight_clip_min), float(weight_clip_max)).astype(np.float32)
    return {
        'sample_weight': weights,
        'mode': mode,
        'summary': summarize_scalar_list(weights),
        'positive_summary': summarize_scalar_list(weights[positive_mask]) if np.any(positive_mask) else None,
        'negative_summary': summarize_scalar_list(weights[negative_mask]) if np.any(negative_mask) else None,
        'positive_boost': float(positive_boost),
        'near_tie_band': float(near_tie_band),
        'near_tie_weight': float(near_tie_weight),
    }


def normalized_inverse_frequency(labels, num_classes, smoothing=1.0):
    labels = np.asarray(labels, dtype=np.int64)
    counts = np.bincount(labels, minlength=int(num_classes)).astype(np.float32) + float(smoothing)
    raw = np.sum(counts) / (float(num_classes) * counts)
    return raw / np.clip(np.mean(raw), EPS, None)


def conditional_inverse_frequency(labels, condition_values, num_classes, smoothing=1.0):
    labels = np.asarray(labels, dtype=np.int64)
    condition_values = np.asarray(condition_values)
    unique_conditions = sorted(np.unique(condition_values).tolist())
    weight_map = {}
    for cond in unique_conditions:
        mask = condition_values == cond
        cond_labels = labels[mask]
        counts = np.bincount(cond_labels, minlength=int(num_classes)).astype(np.float32) + float(smoothing)
        raw = np.sum(counts) / (float(num_classes) * counts)
        weight_map[cond] = raw / np.clip(np.mean(raw), EPS, None)
    return weight_map


def summarize_action_condition_table(labels, condition_values, num_classes):
    labels = np.asarray(labels, dtype=np.int64)
    condition_values = np.asarray(condition_values)
    summary = {}
    for cond in sorted(np.unique(condition_values).tolist()):
        mask = condition_values == cond
        summary[str(cond)] = {
            'count': int(np.sum(mask)),
            'best_action_histogram': np.bincount(labels[mask], minlength=int(num_classes)).astype(int).tolist(),
        }
    return summary


def compute_hard_sample_weights(
    objective,
    best_action,
    current_yaw_deg,
    reward_margin,
    num_classes,
    margin_scale,
    margin_floor=0.05,
    weight_clip_min=0.25,
    weight_clip_max=4.0,
):
    objective = str(objective)
    best_action = np.asarray(best_action, dtype=np.int64)
    current_yaw_deg = np.asarray(current_yaw_deg, dtype=np.float32)
    reward_margin = np.asarray(reward_margin, dtype=np.float32)
    num_classes = int(num_classes)

    class_weights = normalized_inverse_frequency(best_action, num_classes=num_classes)
    sample_class_weights = class_weights[best_action]
    yaw_conditional = conditional_inverse_frequency(best_action, current_yaw_deg, num_classes=num_classes)
    sample_yaw_weights = np.asarray(
        [yaw_conditional[float(yaw)][int(action)] for yaw, action in zip(current_yaw_deg.tolist(), best_action.tolist())],
        dtype=np.float32,
    )

    # Use a clipped margin factor so large-margin states dominate without zeroing near-ties.
    margin_factor = np.clip(
        reward_margin / max(float(margin_scale), EPS),
        float(margin_floor),
        1.0,
    ).astype(np.float32)

    if objective == 'hard':
        combined = np.clip(margin_factor, float(margin_floor), 1.0)
    elif objective == 'hard_cb':
        combined = sample_class_weights
    elif objective == 'hard_cbym':
        combined = np.sqrt(sample_class_weights * sample_yaw_weights) * margin_factor
    elif objective == 'hard_hybrid':
        combined = sample_class_weights * margin_factor
    else:
        raise ValueError(f'Unsupported hard-style objective: {objective}')

    combined = combined.astype(np.float32)
    combined = combined / np.clip(np.mean(combined), EPS, None)
    combined = np.clip(combined, float(weight_clip_min), float(weight_clip_max))
    return {
        'sample_weight': combined.astype(np.float32),
        'class_weights': class_weights.astype(np.float32).tolist(),
        'yaw_conditioned_weights': {str(k): np.asarray(v, dtype=np.float32).tolist() for k, v in yaw_conditional.items()},
        'margin_factor_summary': summarize_scalar_list(margin_factor),
        'sample_weight_summary': summarize_scalar_list(combined),
        'train_best_action_histogram': np.bincount(best_action, minlength=num_classes).astype(int).tolist(),
        'train_yaw_condition_histogram': summarize_action_condition_table(best_action, current_yaw_deg, num_classes),
    }


def evaluate_bandit_model(model, x, reward_table, best_action):
    model.eval()
    with torch.no_grad():
        logits, _ = model(torch.from_numpy(x).float())
        logits = logits.cpu().numpy().astype(np.float32, copy=False)
    probs = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    probs = probs / np.clip(np.sum(probs, axis=1, keepdims=True), EPS, None)
    greedy_action = np.argmax(probs, axis=1).astype(np.int64)
    chosen_reward = reward_table[np.arange(reward_table.shape[0]), greedy_action]
    best_reward = np.max(reward_table, axis=1)
    margin = best_reward - np.partition(reward_table, -2, axis=1)[:, -2]
    return {
        'greedy_accuracy': float(np.mean(greedy_action == best_action)),
        'always_p15_accuracy': float(np.mean(best_action == 2)),
        'mean_chosen_reward': float(np.mean(chosen_reward)),
        'mean_best_reward': float(np.mean(best_reward)),
        'mean_regret': float(np.mean(best_reward - chosen_reward)),
        'greedy_histogram': np.bincount(greedy_action, minlength=reward_table.shape[1]).astype(int).tolist(),
        'policy_entropy_mean': float(np.mean(-(probs * np.log(np.clip(probs, EPS, None))).sum(axis=1))),
        'prob_margin_mean': float(np.mean(np.max(probs, axis=1) - np.partition(probs, -2, axis=1)[:, -2])),
        'reward_margin_mean': float(np.mean(margin)),
    }


def evaluate_abstaining_bandit_model(
    model,
    x,
    reward_table,
    intervene_target,
    gate_threshold,
):
    model.eval()
    with torch.no_grad():
        gate_logits, action_logits, _ = model(torch.from_numpy(x).float())
        gate_logits = gate_logits.cpu().numpy().astype(np.float32, copy=False)
        action_logits = action_logits.cpu().numpy().astype(np.float32, copy=False)

    gate_prob = 1.0 / (1.0 + np.exp(-gate_logits))
    nonzero_probs = np.exp(action_logits - np.max(action_logits, axis=1, keepdims=True))
    nonzero_probs = nonzero_probs / np.clip(np.sum(nonzero_probs, axis=1, keepdims=True), EPS, None)
    effective_probs = build_effective_action_probs(gate_prob, nonzero_probs)
    intervene_pred = gate_prob >= float(gate_threshold)
    chooser_local = np.argmax(nonzero_probs, axis=1).astype(np.int64)
    greedy_action = np.full((x.shape[0],), ZERO_ACTION_IDX, dtype=np.int64)
    greedy_action[intervene_pred] = np.asarray(NONZERO_ACTION_IDXS, dtype=np.int64)[chooser_local[intervene_pred]]

    chosen_reward = reward_table[np.arange(reward_table.shape[0]), greedy_action]
    keep_reward = reward_table[:, ZERO_ACTION_IDX]
    best_reward = np.max(reward_table, axis=1)
    best_action = np.argmax(reward_table, axis=1).astype(np.int64)
    success_mask = chosen_reward > (keep_reward + EPS)
    false_mask = intervene_pred & (~success_mask)
    gate_true = np.asarray(intervene_target, dtype=np.float32) > 0.5
    intervention_gain = chosen_reward - keep_reward
    intervention_gain_active = intervention_gain[intervene_pred]

    return {
        'gate_threshold': float(gate_threshold),
        'greedy_accuracy': float(np.mean(greedy_action == best_action)),
        'always_p15_accuracy': float(np.mean(best_action == 2)),
        'mean_chosen_reward': float(np.mean(chosen_reward)),
        'mean_best_reward': float(np.mean(best_reward)),
        'mean_regret': float(np.mean(best_reward - chosen_reward)),
        'greedy_histogram': np.bincount(greedy_action, minlength=reward_table.shape[1]).astype(int).tolist(),
        'policy_entropy_mean': float(np.mean(-(effective_probs * np.log(np.clip(effective_probs, EPS, None))).sum(axis=1))),
        'prob_margin_mean': float(np.mean(np.max(effective_probs, axis=1) - np.partition(effective_probs, -2, axis=1)[:, -2])),
        'reward_margin_mean': float(np.mean(best_reward - np.partition(reward_table, -2, axis=1)[:, -2])),
        'intervene_rate': float(np.mean(intervene_pred)),
        'abstain_rate': float(np.mean(~intervene_pred)),
        'gate_precision_vs_target': float(np.mean(gate_true[intervene_pred])) if np.any(intervene_pred) else 0.0,
        'gate_recall_vs_target': float(np.mean(intervene_pred[gate_true])) if np.any(gate_true) else 0.0,
        'intervention_success_rate': float(np.mean(success_mask[intervene_pred])) if np.any(intervene_pred) else 0.0,
        'false_intervention_rate': float(np.mean(false_mask[intervene_pred])) if np.any(intervene_pred) else 0.0,
        'mean_intervention_gain': float(np.mean(intervention_gain_active)) if intervention_gain_active.size else 0.0,
        'intervention_count': int(np.sum(intervene_pred)),
        'intervention_success_count': int(np.sum(success_mask[intervene_pred])) if np.any(intervene_pred) else 0,
        'false_intervention_count': int(np.sum(false_mask[intervene_pred])) if np.any(intervene_pred) else 0,
    }


def calibrate_abstention_threshold(
    model,
    x_val,
    reward_val,
    intervene_target_val,
    threshold_candidates,
    calibration_mode='reward',
    calibration_reward_weight=1.0,
    calibration_gain_weight=0.0,
    calibration_precision_weight=0.0,
    calibration_false_weight=0.0,
    calibration_rate_weight=0.0,
):
    calibration_mode = str(calibration_mode)
    rows = []
    best_threshold = float(threshold_candidates[0])
    best_metrics = None
    best_score = None
    for thr in threshold_candidates:
        metrics = evaluate_abstaining_bandit_model(
            model=model,
            x=x_val,
            reward_table=reward_val,
            intervene_target=intervene_target_val,
            gate_threshold=float(thr),
        )
        if calibration_mode == 'precision_gain':
            score = (
                float(calibration_reward_weight) * float(metrics['mean_chosen_reward'])
                + float(calibration_gain_weight) * float(metrics['mean_intervention_gain'])
                + float(calibration_precision_weight) * float(metrics['intervention_success_rate'])
                - float(calibration_false_weight) * float(metrics['false_intervention_rate'])
                - float(calibration_rate_weight) * float(metrics['intervene_rate'])
            )
        else:
            score = float(metrics['mean_chosen_reward'])
        row = {
            'gate_threshold': float(thr),
            'val_mean_chosen_reward': float(metrics['mean_chosen_reward']),
            'val_mean_regret': float(metrics['mean_regret']),
            'val_intervene_rate': float(metrics['intervene_rate']),
            'val_abstain_rate': float(metrics['abstain_rate']),
            'val_gate_precision_vs_target': float(metrics['gate_precision_vs_target']),
            'val_gate_recall_vs_target': float(metrics['gate_recall_vs_target']),
            'val_intervention_success_rate': float(metrics['intervention_success_rate']),
            'val_false_intervention_rate': float(metrics['false_intervention_rate']),
            'val_mean_intervention_gain': float(metrics['mean_intervention_gain']),
            'calibration_score': float(score),
        }
        rows.append(row)
        if best_metrics is None:
            best_threshold = float(thr)
            best_metrics = metrics
            best_score = float(score)
            continue
        better_score = float(score) > float(best_score) + 1e-9
        equal_score = abs(float(score) - float(best_score)) <= 1e-9
        better_reward = float(metrics['mean_chosen_reward']) > float(best_metrics['mean_chosen_reward']) + 1e-9
        equal_reward = abs(float(metrics['mean_chosen_reward']) - float(best_metrics['mean_chosen_reward'])) <= 1e-9
        better_sparse = float(metrics['intervene_rate']) < float(best_metrics['intervene_rate']) - 1e-9
        if better_score or (equal_score and (better_reward or (equal_reward and better_sparse))):
            best_threshold = float(thr)
            best_metrics = metrics
            best_score = float(score)
    return best_threshold, rows, best_metrics


def train_bandit(args):
    set_seed(args.seed)
    data = np.load(args.dataset_npz, allow_pickle=True)
    state_variant = str(args.state_variant)
    objective = str(args.objective)
    x_train = data[f'train_x_{state_variant}'].astype(np.float32)
    x_val = data[f'val_x_{state_variant}'].astype(np.float32)
    reward_train = data['train_reward_table'].astype(np.float32)
    reward_val = data['val_reward_table'].astype(np.float32)
    best_train = data['train_best_action'].astype(np.int64)
    best_val = data['val_best_action'].astype(np.int64)
    margin_train = data['train_reward_margin'].astype(np.float32)
    margin_val = data['val_reward_margin'].astype(np.float32)
    current_yaw_train = data['train_current_yaw_deg'].astype(np.float32)
    current_yaw_val = data['val_current_yaw_deg'].astype(np.float32)

    device = pick_device(args.device)
    model = BanditPolicyNet(input_dim=int(x_train.shape[1]), action_dim=reward_train.shape[1], hidden_dim=args.hidden_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    x_train_t = torch.from_numpy(x_train).float().to(device)
    reward_train_t = torch.from_numpy(reward_train).float().to(device)
    best_train_t = torch.from_numpy(best_train).long().to(device)
    if objective in ('soft', 'hard_hybrid'):
        soft_targets_t = torch.from_numpy(stable_reward_soft_targets(reward_train, args.reward_tau)).float().to(device)
    else:
        soft_targets_t = None
    if objective == 'soft':
        hard_weight_info = {
            'sample_weight': np.ones((x_train.shape[0],), dtype=np.float32),
            'class_weights': np.ones((reward_train.shape[1],), dtype=np.float32).tolist(),
            'yaw_conditioned_weights': {},
            'margin_factor_summary': summarize_scalar_list(np.ones((x_train.shape[0],), dtype=np.float32)),
            'sample_weight_summary': summarize_scalar_list(np.ones((x_train.shape[0],), dtype=np.float32)),
            'train_best_action_histogram': np.bincount(best_train, minlength=reward_train.shape[1]).astype(int).tolist(),
            'train_yaw_condition_histogram': summarize_action_condition_table(best_train, current_yaw_train, reward_train.shape[1]),
        }
    else:
        hard_weight_info = compute_hard_sample_weights(
            objective=objective,
            best_action=best_train,
            current_yaw_deg=current_yaw_train,
            reward_margin=margin_train,
            num_classes=reward_train.shape[1],
            margin_scale=args.margin_scale,
            margin_floor=args.margin_floor,
            weight_clip_min=args.weight_clip_min,
            weight_clip_max=args.weight_clip_max,
        )
    hard_weight_summary = {k: v for k, v in hard_weight_info.items() if k != 'sample_weight'}
    hard_weight_t = torch.from_numpy(hard_weight_info['sample_weight']).float().to(device)
    hybrid_margin_mask_t = torch.from_numpy((margin_train >= float(args.hybrid_margin_threshold)).astype(np.float32)).float().to(device)

    idxs = np.arange(x_train.shape[0])
    rows = []
    best_val_reward = -1e9
    best_state = None
    for epoch in range(int(args.max_epochs)):
        np.random.shuffle(idxs)
        model.train()
        batch_losses = []
        for start in range(0, idxs.shape[0], int(args.batch_size)):
            batch_idx = idxs[start:start + int(args.batch_size)]
            logits, _ = model(x_train_t[batch_idx])
            log_probs = torch.log_softmax(logits, dim=-1)
            if objective == 'soft':
                loss = -torch.sum(soft_targets_t[batch_idx] * log_probs, dim=-1).mean()
            else:
                ce = torch.nn.functional.cross_entropy(logits, best_train_t[batch_idx], reduction='none')
                weights = hard_weight_t[batch_idx]
                if objective == 'hard_hybrid':
                    hybrid_mask = hybrid_margin_mask_t[batch_idx]
                    soft_loss = -torch.sum(soft_targets_t[batch_idx] * log_probs, dim=-1)
                    blended = hybrid_mask * ce + (1.0 - hybrid_mask) * soft_loss
                    loss = torch.sum(blended * weights) / torch.clamp(torch.sum(weights), min=1.0)
                else:
                    loss = torch.sum(ce * weights) / torch.clamp(torch.sum(weights), min=1.0)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            batch_losses.append(float(loss.item()))

        train_metrics = evaluate_bandit_model(model, x_train, reward_train, best_train)
        val_metrics = evaluate_bandit_model(model, x_val, reward_val, best_val)
        row = {
            'epoch': int(epoch),
            'train_loss': float(np.mean(batch_losses)) if batch_losses else 0.0,
            'train_greedy_accuracy': float(train_metrics['greedy_accuracy']),
            'train_mean_chosen_reward': float(train_metrics['mean_chosen_reward']),
            'train_mean_regret': float(train_metrics['mean_regret']),
            'val_greedy_accuracy': float(val_metrics['greedy_accuracy']),
            'val_mean_chosen_reward': float(val_metrics['mean_chosen_reward']),
            'val_mean_regret': float(val_metrics['mean_regret']),
            'val_policy_entropy_mean': float(val_metrics['policy_entropy_mean']),
            'val_prob_margin_mean': float(val_metrics['prob_margin_mean']),
        }
        rows.append(row)
        if float(val_metrics['mean_chosen_reward']) > best_val_reward:
            best_val_reward = float(val_metrics['mean_chosen_reward'])
            best_state = {
                'state_dict': model.state_dict(),
                'input_dim': int(x_train.shape[1]),
                'hidden_dim': int(args.hidden_dim),
                'state_variant': state_variant,
                'objective': objective,
                'delta_actions_deg': list(DELTA_ACTIONS_DEG),
                'reward_tau': float(args.reward_tau),
                'margin_scale': float(args.margin_scale),
                'margin_floor': float(args.margin_floor),
                'weight_clip_min': float(args.weight_clip_min),
                'weight_clip_max': float(args.weight_clip_max),
                'hybrid_margin_threshold': float(args.hybrid_margin_threshold),
                'teacher_task_id': str(args.teacher_task_id),
                'dataset_npz': args.dataset_npz,
                'best_val_mean_chosen_reward': best_val_reward,
                'val_metrics': val_metrics,
                'train_metrics': train_metrics,
                'hard_weight_info': hard_weight_summary,
                'seed': int(args.seed),
            }
            ensure_dir(os.path.dirname(args.checkpoint_path))
            torch.save(best_state, args.checkpoint_path)

    summary = {
        'task': 'task830',
        'branch_type': 'full_information_contextual_bandit_policy_learning',
        'teacher_task_id': str(args.teacher_task_id),
        'state_variant': state_variant,
        'objective': objective,
        'delta_actions_deg': list(DELTA_ACTIONS_DEG),
        'reward_target': 'immediate evaluator reward table',
        'reward_tau': float(args.reward_tau),
        'margin_scale': float(args.margin_scale),
        'margin_floor': float(args.margin_floor),
        'weight_clip_min': float(args.weight_clip_min),
        'weight_clip_max': float(args.weight_clip_max),
        'hybrid_margin_threshold': float(args.hybrid_margin_threshold),
        'dataset_npz': args.dataset_npz,
        'checkpoint_path': args.checkpoint_path,
        'training_rows': rows,
        'best_val_mean_chosen_reward': float(best_val_reward),
        'always_p15_accuracy_val': float(np.mean(best_val == 2)),
        'val_margin_summary': summarize_scalar_list(margin_val),
        'train_best_action_histogram': np.bincount(best_train, minlength=reward_train.shape[1]).astype(int).tolist(),
        'val_best_action_histogram': np.bincount(best_val, minlength=reward_val.shape[1]).astype(int).tolist(),
        'train_yaw_condition_histogram': summarize_action_condition_table(best_train, current_yaw_train, reward_train.shape[1]),
        'val_yaw_condition_histogram': summarize_action_condition_table(best_val, current_yaw_val, reward_val.shape[1]),
        'hard_weight_info': hard_weight_summary,
    }
    ensure_dir(os.path.dirname(args.summary_json))
    with open(args.summary_json, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    with open(args.train_csv, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ['epoch'])
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({'checkpoint_path': args.checkpoint_path, 'best_val_mean_chosen_reward': best_val_reward}, indent=2))


def train_abstaining_bandit(args):
    set_seed(args.seed)
    data = np.load(args.dataset_npz, allow_pickle=True)
    state_variant = str(args.state_variant)
    objective = str(args.objective)
    x_train = data[f'train_x_{state_variant}'].astype(np.float32)
    x_val = data[f'val_x_{state_variant}'].astype(np.float32)
    reward_train = data['train_reward_table'].astype(np.float32)
    reward_val = data['val_reward_table'].astype(np.float32)
    best_train = data['train_best_action'].astype(np.int64)
    best_val = data['val_best_action'].astype(np.int64)
    current_yaw_train = data['train_current_yaw_deg'].astype(np.float32)
    current_yaw_val = data['val_current_yaw_deg'].astype(np.float32)

    abstain_train = compute_abstention_targets(
        reward_table=reward_train,
        gain_threshold=args.abstain_gain_threshold,
        margin_threshold=args.abstain_margin_threshold,
    )
    abstain_val = compute_abstention_targets(
        reward_table=reward_val,
        gain_threshold=args.abstain_gain_threshold,
        margin_threshold=args.abstain_margin_threshold,
    )
    threshold_candidates = tuple(float(v) for v in parse_float_tuple(args.gate_threshold_candidates))
    if not threshold_candidates:
        threshold_candidates = (0.5,)

    device = pick_device(args.device)
    model = AbstainingBanditPolicyNet(input_dim=int(x_train.shape[1]), hidden_dim=args.hidden_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    x_train_t = torch.from_numpy(x_train).float().to(device)
    gate_train_t = torch.from_numpy(abstain_train['intervene_target']).float().to(device)
    chooser_train_t = torch.from_numpy(abstain_train['chooser_target_local']).long().to(device)
    if objective == 'abstain_soft':
        chooser_soft_t = torch.from_numpy(
            stable_reward_soft_targets_subset(reward_train, NONZERO_ACTION_IDXS, args.reward_tau)
        ).float().to(device)
    else:
        chooser_soft_t = None

    train_positive = int(np.sum(abstain_train['intervene_target'] > 0.5))
    train_negative = int(abstain_train['intervene_target'].shape[0] - train_positive)
    gate_pos_weight = float(train_negative) / max(float(train_positive), 1.0)
    gate_pos_weight = min(gate_pos_weight, float(args.gate_pos_weight_max))
    gate_pos_weight_t = torch.tensor(gate_pos_weight, dtype=torch.float32, device=device)
    gate_weight_info = compute_gate_sample_weights(
        abstain_payload=abstain_train,
        gain_threshold=args.abstain_gain_threshold,
        margin_threshold=args.abstain_margin_threshold,
        mode=args.gate_weight_mode,
        margin_scale=args.gate_margin_scale,
        positive_boost=args.gate_positive_boost,
        near_tie_band=args.gate_near_tie_band,
        near_tie_weight=args.gate_near_tie_weight,
        weight_clip_min=args.gate_weight_clip_min,
        weight_clip_max=args.gate_weight_clip_max,
    )
    gate_weight_t = torch.from_numpy(gate_weight_info['sample_weight']).float().to(device)

    chooser_weight_local = np.ones((x_train.shape[0],), dtype=np.float32)
    chooser_class_weight = np.ones((len(NONZERO_ACTION_IDXS),), dtype=np.float32)
    chooser_positive_mask = abstain_train['intervene_target'] > 0.5
    if np.any(chooser_positive_mask):
        chooser_class_weight = normalized_inverse_frequency(
            abstain_train['chooser_target_local'][chooser_positive_mask],
            num_classes=len(NONZERO_ACTION_IDXS),
        )
        chooser_weight_local[chooser_positive_mask] = chooser_class_weight[
            abstain_train['chooser_target_local'][chooser_positive_mask]
        ]
    chooser_weight_local = chooser_weight_local / np.clip(np.mean(chooser_weight_local), EPS, None)
    chooser_weight_t = torch.from_numpy(chooser_weight_local).float().to(device)

    idxs = np.arange(x_train.shape[0])
    rows = []
    best_val_reward = -1e9
    best_state = None
    for epoch in range(int(args.max_epochs)):
        np.random.shuffle(idxs)
        model.train()
        batch_losses = []
        batch_gate_losses = []
        batch_action_losses = []
        for start in range(0, idxs.shape[0], int(args.batch_size)):
            batch_idx = idxs[start:start + int(args.batch_size)]
            gate_logits, action_logits, _ = model(x_train_t[batch_idx])
            gate_loss_raw = torch.nn.functional.binary_cross_entropy_with_logits(
                gate_logits,
                gate_train_t[batch_idx],
                reduction='none',
                pos_weight=gate_pos_weight_t,
            )
            gate_weights = gate_weight_t[batch_idx]
            gate_loss = torch.sum(gate_loss_raw * gate_weights) / torch.clamp(torch.sum(gate_weights), min=1.0)
            positive_mask = gate_train_t[batch_idx] > 0.5
            if torch.any(positive_mask):
                if objective == 'abstain_soft':
                    chooser_log_probs = torch.log_softmax(action_logits[positive_mask], dim=-1)
                    chooser_loss_raw = -torch.sum(
                        chooser_soft_t[batch_idx][positive_mask] * chooser_log_probs,
                        dim=-1,
                    )
                else:
                    chooser_loss_raw = torch.nn.functional.cross_entropy(
                        action_logits[positive_mask],
                        chooser_train_t[batch_idx][positive_mask],
                        reduction='none',
                    )
                chooser_weights = chooser_weight_t[batch_idx][positive_mask]
                action_loss = torch.sum(chooser_loss_raw * chooser_weights) / torch.clamp(torch.sum(chooser_weights), min=1.0)
            else:
                action_loss = torch.zeros((), dtype=torch.float32, device=device)
            loss = float(args.gate_loss_weight) * gate_loss + float(args.action_loss_weight) * action_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            batch_losses.append(float(loss.item()))
            batch_gate_losses.append(float(gate_loss.item()))
            batch_action_losses.append(float(action_loss.item()))

        gate_threshold, threshold_rows, _ = calibrate_abstention_threshold(
            model=model,
            x_val=x_val,
            reward_val=reward_val,
            intervene_target_val=abstain_val['intervene_target'],
            threshold_candidates=threshold_candidates,
            calibration_mode=args.gate_calibration_mode,
            calibration_reward_weight=args.gate_calibration_reward_weight,
            calibration_gain_weight=args.gate_calibration_gain_weight,
            calibration_precision_weight=args.gate_calibration_precision_weight,
            calibration_false_weight=args.gate_calibration_false_weight,
            calibration_rate_weight=args.gate_calibration_rate_weight,
        )
        train_metrics = evaluate_abstaining_bandit_model(
            model=model,
            x=x_train,
            reward_table=reward_train,
            intervene_target=abstain_train['intervene_target'],
            gate_threshold=gate_threshold,
        )
        val_metrics = evaluate_abstaining_bandit_model(
            model=model,
            x=x_val,
            reward_table=reward_val,
            intervene_target=abstain_val['intervene_target'],
            gate_threshold=gate_threshold,
        )
        row = {
            'epoch': int(epoch),
            'train_loss': float(np.mean(batch_losses)) if batch_losses else 0.0,
            'train_gate_loss': float(np.mean(batch_gate_losses)) if batch_gate_losses else 0.0,
            'train_action_loss': float(np.mean(batch_action_losses)) if batch_action_losses else 0.0,
            'calibrated_gate_threshold': float(gate_threshold),
            'train_mean_chosen_reward': float(train_metrics['mean_chosen_reward']),
            'train_intervene_rate': float(train_metrics['intervene_rate']),
            'train_intervention_success_rate': float(train_metrics['intervention_success_rate']),
            'val_mean_chosen_reward': float(val_metrics['mean_chosen_reward']),
            'val_mean_regret': float(val_metrics['mean_regret']),
            'val_intervene_rate': float(val_metrics['intervene_rate']),
            'val_gate_precision_vs_target': float(val_metrics['gate_precision_vs_target']),
            'val_gate_recall_vs_target': float(val_metrics['gate_recall_vs_target']),
            'val_intervention_success_rate': float(val_metrics['intervention_success_rate']),
            'val_false_intervention_rate': float(val_metrics['false_intervention_rate']),
            'val_mean_intervention_gain': float(val_metrics['mean_intervention_gain']),
            'val_policy_entropy_mean': float(val_metrics['policy_entropy_mean']),
            'val_prob_margin_mean': float(val_metrics['prob_margin_mean']),
        }
        rows.append(row)
        if float(val_metrics['mean_chosen_reward']) > best_val_reward:
            best_val_reward = float(val_metrics['mean_chosen_reward'])
            best_state = {
                'state_dict': model.state_dict(),
                'input_dim': int(x_train.shape[1]),
                'hidden_dim': int(args.hidden_dim),
                'state_variant': state_variant,
                'objective': objective,
                'model_kind': 'abstaining_bandit',
                'delta_actions_deg': list(DELTA_ACTIONS_DEG),
                'nonzero_action_indices': list(NONZERO_ACTION_IDXS),
                'reward_tau': float(args.reward_tau),
                'teacher_task_id': str(args.teacher_task_id),
                'dataset_npz': args.dataset_npz,
                'best_val_mean_chosen_reward': best_val_reward,
                'gate_threshold': float(gate_threshold),
                'gate_threshold_candidates': list(threshold_candidates),
                'gate_threshold_eval_rows': threshold_rows,
                'abstain_gain_threshold': float(args.abstain_gain_threshold),
                'abstain_margin_threshold': float(args.abstain_margin_threshold),
                'gate_loss_weight': float(args.gate_loss_weight),
                'action_loss_weight': float(args.action_loss_weight),
                'gate_pos_weight': float(gate_pos_weight),
                'gate_weight_mode': str(args.gate_weight_mode),
                'gate_weight_info': {k: v for k, v in gate_weight_info.items() if k != 'sample_weight'},
                'gate_calibration_mode': str(args.gate_calibration_mode),
                'gate_calibration_reward_weight': float(args.gate_calibration_reward_weight),
                'gate_calibration_gain_weight': float(args.gate_calibration_gain_weight),
                'gate_calibration_precision_weight': float(args.gate_calibration_precision_weight),
                'gate_calibration_false_weight': float(args.gate_calibration_false_weight),
                'gate_calibration_rate_weight': float(args.gate_calibration_rate_weight),
                'train_abstain_summary': abstain_train['intervene_target_summary'],
                'val_abstain_summary': abstain_val['intervene_target_summary'],
                'chooser_class_weight': chooser_class_weight.tolist() if np.any(chooser_positive_mask) else [1.0, 1.0],
                'train_metrics': train_metrics,
                'val_metrics': val_metrics,
                'seed': int(args.seed),
                'task_tag': str(args.task_tag),
            }
            ensure_dir(os.path.dirname(args.checkpoint_path))
            torch.save(best_state, args.checkpoint_path)

    summary = {
        'task': str(args.task_tag),
        'branch_type': 'abstaining_contextual_bandit_policy_learning',
        'teacher_task_id': str(args.teacher_task_id),
        'state_variant': state_variant,
        'objective': objective,
        'model_kind': 'abstaining_bandit',
        'delta_actions_deg': list(DELTA_ACTIONS_DEG),
        'nonzero_action_indices': list(NONZERO_ACTION_IDXS),
        'reward_target': 'immediate evaluator reward table',
        'reward_tau': float(args.reward_tau),
        'dataset_npz': args.dataset_npz,
        'checkpoint_path': args.checkpoint_path,
        'training_rows': rows,
        'best_val_mean_chosen_reward': float(best_val_reward),
        'train_best_action_histogram': np.bincount(best_train, minlength=reward_train.shape[1]).astype(int).tolist(),
        'val_best_action_histogram': np.bincount(best_val, minlength=reward_val.shape[1]).astype(int).tolist(),
        'train_yaw_condition_histogram': summarize_action_condition_table(best_train, current_yaw_train, reward_train.shape[1]),
        'val_yaw_condition_histogram': summarize_action_condition_table(best_val, current_yaw_val, reward_val.shape[1]),
        'abstain_gain_threshold': float(args.abstain_gain_threshold),
        'abstain_margin_threshold': float(args.abstain_margin_threshold),
        'gate_loss_weight': float(args.gate_loss_weight),
        'action_loss_weight': float(args.action_loss_weight),
        'gate_pos_weight': float(gate_pos_weight),
        'gate_weight_mode': str(args.gate_weight_mode),
        'gate_weight_info': {k: v for k, v in gate_weight_info.items() if k != 'sample_weight'},
        'gate_threshold_candidates': list(threshold_candidates),
        'gate_calibration_mode': str(args.gate_calibration_mode),
        'gate_calibration_reward_weight': float(args.gate_calibration_reward_weight),
        'gate_calibration_gain_weight': float(args.gate_calibration_gain_weight),
        'gate_calibration_precision_weight': float(args.gate_calibration_precision_weight),
        'gate_calibration_false_weight': float(args.gate_calibration_false_weight),
        'gate_calibration_rate_weight': float(args.gate_calibration_rate_weight),
        'train_abstain_summary': abstain_train['intervene_target_summary'],
        'val_abstain_summary': abstain_val['intervene_target_summary'],
        'chooser_class_weight': chooser_class_weight.tolist() if np.any(chooser_positive_mask) else [1.0, 1.0],
        'task_tag': str(args.task_tag),
    }
    ensure_dir(os.path.dirname(args.summary_json))
    with open(args.summary_json, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    with open(args.train_csv, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ['epoch'])
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({'checkpoint_path': args.checkpoint_path, 'best_val_mean_chosen_reward': best_val_reward}, indent=2))


def load_bandit_policy(checkpoint_path, device='cpu'):
    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    model_kind = str(ckpt.get('model_kind', 'plain_bandit'))
    if model_kind == 'abstaining_bandit':
        model = AbstainingBanditPolicyNet(ckpt['input_dim'], ckpt['hidden_dim']).to(device)
    elif model_kind == 'action_scorer':
        model = ActionConditionedScorerNet(
            ckpt['input_dim'],
            len(ckpt['delta_actions_deg']),
            ckpt['hidden_dim'],
            ckpt.get('action_embed_dim', 8),
        ).to(device)
    else:
        model = BanditPolicyNet(ckpt['input_dim'], len(ckpt['delta_actions_deg']), ckpt['hidden_dim']).to(device)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    return ckpt, model


def rollout_full_file_bandit(
    model,
    reward_env,
    file_payload,
    file_id,
    policy_cfg,
    state_variant,
    delta_actions_deg,
    initial_yaw_deg,
    deterministic=True,
    device='cpu',
    sample_temperature=1.0,
    seed=7,
    split_name='eval',
    max_segments=None,
):
    zero_idx = int(np.argmin(np.abs(np.asarray(delta_actions_deg, dtype=np.float32))))
    model_kind = str(policy_cfg.get('model_kind', 'plain_bandit')) if policy_cfg else 'plain_bandit'
    gate_threshold = float(policy_cfg.get('gate_threshold', 0.5)) if policy_cfg else 0.5
    action_selection_mode = str(policy_cfg.get('action_selection_mode', 'default')) if policy_cfg else 'default'
    scorer_margin_threshold = float(policy_cfg.get('abstain_threshold', 0.0)) if policy_cfg else 0.0
    scorer_nonzero_indices = tuple(int(v) for v in policy_cfg.get('nonzero_action_indices', NONZERO_ACTION_IDXS)) if policy_cfg else NONZERO_ACTION_IDXS
    current_yaw = math.radians(float(initial_yaw_deg))
    prev_action_idx = zero_idx
    action_ids = []
    yaw_schedule = []
    rng = np.random.default_rng(int(hashlib.md5(f'{seed}:{split_name}:{file_id}'.encode('utf-8')).hexdigest()[:8], 16))
    entropy_vals = []
    prob_margin_vals = []
    logit_margin_vals = []
    chosen_prob_vals = []
    max_prob_vals = []
    intervene_flags = []
    intervention_success = []
    intervention_false = []
    intervention_gain_vals = []
    nseg_total = int(np.asarray(file_payload['segment_idx']).shape[0])
    if max_segments is not None:
        nseg_total = min(nseg_total, int(max_segments))
    for seg_idx in range(nseg_total):
        state_np, _ = build_state_vector_variant(
            state_variant,
            reward_env,
            file_payload,
            int(seg_idx),
            current_yaw,
            prev_action_idx,
            delta_actions_deg,
        )
        state = torch.from_numpy(state_np).unsqueeze(0).to(device)
        with torch.no_grad():
            if model_kind == 'abstaining_bandit':
                gate_logit, action_logits, _ = model(state)
                gate_logit_np = gate_logit.cpu().numpy()[0].astype(np.float32, copy=False)
                action_logits_np = action_logits.cpu().numpy()[0].astype(np.float32, copy=False)
                gate_prob = float(1.0 / (1.0 + np.exp(-gate_logit_np)))
                nonzero_probs = torch.softmax(action_logits, dim=-1).cpu().numpy()[0].astype(np.float32, copy=False)
                effective_probs = np.zeros((len(delta_actions_deg),), dtype=np.float32)
                effective_probs[zero_idx] = 1.0 - gate_prob
                for local_idx, global_idx in enumerate(NONZERO_ACTION_IDXS):
                    effective_probs[global_idx] = gate_prob * nonzero_probs[local_idx]
                if deterministic:
                    intervene = bool(gate_prob >= gate_threshold)
                    if intervene:
                        local_idx = int(np.argmax(nonzero_probs))
                        action_idx = int(NONZERO_ACTION_IDXS[local_idx])
                    else:
                        action_idx = zero_idx
                else:
                    intervene = bool(rng.random() < gate_prob)
                    if intervene:
                        sample_nonzero_probs = torch.softmax(action_logits / max(float(sample_temperature), EPS), dim=-1).cpu().numpy()[0]
                        local_idx = int(rng.choice(len(NONZERO_ACTION_IDXS), p=sample_nonzero_probs))
                        action_idx = int(NONZERO_ACTION_IDXS[local_idx])
                    else:
                        action_idx = zero_idx
                logits_np = np.log(np.clip(effective_probs, EPS, None))
                probs_state = effective_probs
            else:
                if model_kind == 'action_scorer':
                    logits = model.score_all_actions(state)
                else:
                    logits, _ = model(state)
                logits_np = logits.cpu().numpy()[0].astype(np.float32, copy=False)
                probs_state = torch.softmax(logits, dim=-1).cpu().numpy()[0]
                if model_kind == 'action_scorer' and action_selection_mode == 'scorer_margin_abstain':
                    nonzero_scores = logits_np[np.asarray(scorer_nonzero_indices, dtype=np.int64)]
                    best_nonzero_local = int(np.argmax(nonzero_scores))
                    best_nonzero_idx = int(scorer_nonzero_indices[best_nonzero_local])
                    abstain_margin = float(logits_np[best_nonzero_idx] - logits_np[zero_idx])
                    if deterministic:
                        action_idx = best_nonzero_idx if abstain_margin > scorer_margin_threshold else zero_idx
                    else:
                        if abstain_margin > scorer_margin_threshold:
                            nonzero_logits = logits[:, list(scorer_nonzero_indices)]
                            nonzero_probs = torch.softmax(nonzero_logits / max(float(sample_temperature), EPS), dim=-1).cpu().numpy()[0]
                            sampled_local = int(rng.choice(len(scorer_nonzero_indices), p=nonzero_probs))
                            action_idx = int(scorer_nonzero_indices[sampled_local])
                        else:
                            action_idx = zero_idx
                else:
                    if deterministic:
                        action_idx = int(np.argmax(logits_np))
                    else:
                        probs = torch.softmax(logits / max(float(sample_temperature), EPS), dim=-1).cpu().numpy()[0]
                        action_idx = int(rng.choice(len(delta_actions_deg), p=probs))
        order = np.argsort(probs_state)[::-1]
        top1 = int(order[0])
        top2 = int(order[1]) if probs_state.shape[0] > 1 else int(order[0])
        entropy_vals.append(float(-(probs_state * np.log(np.clip(probs_state, EPS, None))).sum()))
        prob_margin_vals.append(float(probs_state[top1] - probs_state[top2]))
        logit_margin_vals.append(float(logits_np[top1] - logits_np[top2]))
        chosen_prob_vals.append(float(probs_state[action_idx]))
        max_prob_vals.append(float(probs_state[top1]))

        start_label_frame = int(file_payload['start_label_frame'][seg_idx])
        duration_frames = int(file_payload['duration_frames'][seg_idx])
        reward_vals = []
        for delta_deg in delta_actions_deg:
            next_yaw_rad = clip_angle_rad_to_range(current_yaw + math.radians(float(delta_deg)), -90.0, 90.0)
            reward_val, _, _ = reward_env.segment_improvement(
                file_id,
                int(seg_idx),
                start_label_frame,
                duration_frames,
                current_yaw,
                next_yaw_rad,
            )
            reward_vals.append(float(reward_val))
        reward_vals = np.asarray(reward_vals, dtype=np.float32)
        keep_reward = float(reward_vals[zero_idx])
        chosen_reward = float(reward_vals[action_idx])
        intervene_flag = int(action_idx != zero_idx)
        intervene_flags.append(intervene_flag)
        if intervene_flag:
            success = float(chosen_reward > keep_reward + EPS)
            intervention_success.append(success)
            intervention_false.append(float(1.0 - success))
            intervention_gain_vals.append(float(chosen_reward - keep_reward))

        current_yaw = clip_angle_rad_to_range(current_yaw + math.radians(float(delta_actions_deg[action_idx])), -90.0, 90.0)
        action_ids.append(action_idx)
        yaw_schedule.append(float(current_yaw))
        prev_action_idx = action_idx
    stats = rollout_stats_from_action_ids(action_ids, yaw_schedule, delta_actions_deg)
    stats['state_policy_entropy'] = float(np.mean(entropy_vals)) if entropy_vals else 0.0
    stats['prob_margin_summary'] = summarize_scalar_list(prob_margin_vals)
    stats['logit_margin_summary'] = summarize_scalar_list(logit_margin_vals)
    stats['chosen_prob_summary'] = summarize_scalar_list(chosen_prob_vals)
    stats['max_prob_summary'] = summarize_scalar_list(max_prob_vals)
    stats['abstain_rate'] = float(np.mean(np.asarray(action_ids, dtype=np.int64) == zero_idx)) if action_ids else 0.0
    stats['intervene_rate'] = float(np.mean(intervene_flags)) if intervene_flags else 0.0
    stats['intervene_precision'] = float(np.mean(intervention_success)) if intervention_success else 0.0
    stats['false_intervention_rate'] = float(np.mean(intervention_false)) if intervention_false else 0.0
    stats['intervention_success_rate'] = float(np.mean(intervention_success)) if intervention_success else 0.0
    stats['mean_intervention_gain'] = float(np.mean(intervention_gain_vals)) if intervention_gain_vals else 0.0
    stats['first_action_id'] = None if not action_ids else int(action_ids[0])
    stats['second_action_id'] = None if len(action_ids) < 2 else int(action_ids[1])
    stats['third_action_id'] = None if len(action_ids) < 3 else int(action_ids[2])
    stats['first_two_prefix'] = prefix_token(action_ids, delta_actions_deg, 2)
    stats['first_three_prefix'] = prefix_token(action_ids, delta_actions_deg, 3)
    return action_ids, np.asarray(yaw_schedule, dtype=np.float32), stats


def write_policy_rollout_csv_bandit(
    sim_payload,
    file_ids,
    model,
    reward_env,
    policy_cfg,
    state_variant,
    rollout_dir,
    initial_yaw_choices_deg,
    deterministic=True,
    device='cpu',
    sample_temperature=1.0,
    seed=7,
    split_name='eval',
):
    ensure_dir(rollout_dir)
    meta = sim_payload['meta']
    overall_action_ids = []
    overall_yaw = []
    first_action_hist = np.zeros((len(DELTA_ACTIONS_DEG),), dtype=np.int64)
    second_action_hist = np.zeros((len(DELTA_ACTIONS_DEG),), dtype=np.int64)
    third_action_hist = np.zeros((len(DELTA_ACTIONS_DEG),), dtype=np.int64)
    first_two_prefix_counts = {}
    first_three_prefix_counts = {}
    entropy_vals = []
    prob_margin_vals = []
    logit_margin_vals = []
    chosen_prob_vals = []
    max_prob_vals = []
    abstain_rates = []
    intervene_rates = []
    intervene_precisions = []
    false_intervention_rates = []
    intervention_success_rates = []
    mean_intervention_gains = []
    per_file = {}
    for file_id in file_ids:
        file_payload = sim_payload['files'][file_id]
        initial_yaw_deg = deterministic_initial_yaw_deg(file_id, seed, initial_yaw_choices_deg, split_name=split_name)
        action_ids, yaw_schedule, stats = rollout_full_file_bandit(
            model=model,
            reward_env=reward_env,
            file_payload=file_payload,
            file_id=file_id,
            policy_cfg=policy_cfg,
            state_variant=state_variant,
            delta_actions_deg=DELTA_ACTIONS_DEG,
            initial_yaw_deg=initial_yaw_deg,
            deterministic=deterministic,
            device=device,
            sample_temperature=sample_temperature,
            seed=seed,
            split_name=split_name,
        )
        overall_action_ids.extend(action_ids)
        overall_yaw.extend(yaw_schedule.tolist())
        entropy_vals.append(float(stats['state_policy_entropy']))
        prob_margin_vals.append(float(stats['prob_margin_summary']['mean']))
        logit_margin_vals.append(float(stats['logit_margin_summary']['mean']))
        chosen_prob_vals.append(float(stats['chosen_prob_summary']['mean']))
        max_prob_vals.append(float(stats['max_prob_summary']['mean']))
        abstain_rates.append(float(stats.get('abstain_rate', stats['hold_ratio'])))
        intervene_rates.append(float(stats.get('intervene_rate', stats['override_rate'])))
        intervene_precisions.append(float(stats.get('intervene_precision', 0.0)))
        false_intervention_rates.append(float(stats.get('false_intervention_rate', 0.0)))
        intervention_success_rates.append(float(stats.get('intervention_success_rate', 0.0)))
        mean_intervention_gains.append(float(stats.get('mean_intervention_gain', 0.0)))
        if stats['first_action_id'] is not None:
            first_action_hist[int(stats['first_action_id'])] += 1
        if stats['second_action_id'] is not None:
            second_action_hist[int(stats['second_action_id'])] += 1
        if stats['third_action_id'] is not None:
            third_action_hist[int(stats['third_action_id'])] += 1
        first_two_prefix_counts[stats['first_two_prefix']] = int(first_two_prefix_counts.get(stats['first_two_prefix'], 0)) + 1
        first_three_prefix_counts[stats['first_three_prefix']] = int(first_three_prefix_counts.get(stats['first_three_prefix'], 0)) + 1
        per_file[file_id] = {
            'initial_yaw_deg': float(initial_yaw_deg),
            'action_ids': list(action_ids),
            'yaw_schedule': yaw_schedule.astype(np.float32).tolist(),
            'stats': stats,
        }
        csv_path = os.path.join(rollout_dir, f'{file_id}.csv')
        with open(csv_path, 'w', encoding='utf-8', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['file_id','segment_idx','start_label_frame','start_time_s','duration_frames','yaw_rad','yaw_deg','yaw_bin','oracle_mode','oracle_update_frames','oracle_slew_deg_per_sec'])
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
                    int(yaw_deg_to_bin(math.degrees(yaw_val), meta['bin_step_deg'], meta['nb_bins'])),
                    'policy',
                    int(meta['update_frames']),
                    0.0,
                ])
    stats = rollout_stats_from_action_ids(overall_action_ids, overall_yaw, DELTA_ACTIONS_DEG)
    stats['state_policy_entropy'] = float(np.mean(entropy_vals)) if entropy_vals else 0.0
    stats['prob_margin_summary'] = summarize_scalar_list(prob_margin_vals)
    stats['logit_margin_summary'] = summarize_scalar_list(logit_margin_vals)
    stats['chosen_prob_summary'] = summarize_scalar_list(chosen_prob_vals)
    stats['max_prob_summary'] = summarize_scalar_list(max_prob_vals)
    stats['abstain_rate'] = float(np.mean(abstain_rates)) if abstain_rates else float(stats['hold_ratio'])
    stats['intervene_rate'] = float(np.mean(intervene_rates)) if intervene_rates else float(stats['override_rate'])
    stats['intervene_precision'] = float(np.mean(intervene_precisions)) if intervene_precisions else 0.0
    stats['false_intervention_rate'] = float(np.mean(false_intervention_rates)) if false_intervention_rates else 0.0
    stats['intervention_success_rate'] = float(np.mean(intervention_success_rates)) if intervention_success_rates else 0.0
    stats['mean_intervention_gain'] = float(np.mean(mean_intervention_gains)) if mean_intervention_gains else 0.0
    stats['first_action_histogram'] = first_action_hist.astype(int).tolist()
    stats['second_action_histogram'] = second_action_hist.astype(int).tolist()
    stats['third_action_histogram'] = third_action_hist.astype(int).tolist()
    stats['first_two_prefix_histogram'] = dict(sorted(first_two_prefix_counts.items()))
    stats['first_three_prefix_histogram'] = dict(sorted(first_three_prefix_counts.items()))
    return stats, per_file


def write_constant_action_rollout_csv(sim_payload, file_ids, rollout_dir, initial_yaw_choices_deg, delta_deg, seed=7, split_name='eval'):
    ensure_dir(rollout_dir)
    meta = sim_payload['meta']
    delta_deg = float(delta_deg)
    action_id = list(DELTA_ACTIONS_DEG).index(delta_deg)
    overall_action_ids = []
    overall_yaw = []
    per_file = {}
    for file_id in file_ids:
        file_payload = sim_payload['files'][file_id]
        initial_yaw_deg = deterministic_initial_yaw_deg(file_id, seed, initial_yaw_choices_deg, split_name=split_name)
        current_yaw = math.radians(float(initial_yaw_deg))
        yaw_schedule = []
        action_ids = []
        for _ in np.asarray(file_payload['segment_idx'], dtype=np.int64).tolist():
            current_yaw = clip_angle_rad_to_range(current_yaw + math.radians(delta_deg), -90.0, 90.0)
            yaw_schedule.append(float(current_yaw))
            action_ids.append(int(action_id))
        overall_action_ids.extend(action_ids)
        overall_yaw.extend(yaw_schedule)
        per_file[file_id] = {
            'initial_yaw_deg': float(initial_yaw_deg),
            'action_ids': list(action_ids),
            'yaw_schedule': list(yaw_schedule),
        }
        csv_path = os.path.join(rollout_dir, f'{file_id}.csv')
        with open(csv_path, 'w', encoding='utf-8', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['file_id','segment_idx','start_label_frame','start_time_s','duration_frames','yaw_rad','yaw_deg','yaw_bin','oracle_mode','oracle_update_frames','oracle_slew_deg_per_sec'])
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
                    int(yaw_deg_to_bin(math.degrees(yaw_val), meta['bin_step_deg'], meta['nb_bins'])),
                    'fixed_action',
                    int(meta['update_frames']),
                    0.0,
                ])
    stats = rollout_stats_from_action_ids(overall_action_ids, overall_yaw, DELTA_ACTIONS_DEG)
    return stats, per_file


def analyze_shortcut_counterfactuals_bandit(
    sim_payload,
    file_ids,
    model,
    reward_env,
    policy_cfg,
    state_variant,
    initial_yaw_choices_deg,
    device='cpu',
    sample_temperature=1.0,
    sampled_seed=19,
    split_name='eval',
    analysis_steps=3,
):
    out = {}
    for deterministic, mode_name in [(True, 'greedy'), (False, 'sampled')]:
        per_yaw = {}
        file_first_actions = {}
        file_prefixes = {}
        for yaw_deg in initial_yaw_choices_deg:
            yaw_key = str(normalize_initial_yaw_deg(yaw_deg))
            first_hist = np.zeros((len(DELTA_ACTIONS_DEG),), dtype=np.int64)
            second_hist = np.zeros((len(DELTA_ACTIONS_DEG),), dtype=np.int64)
            third_hist = np.zeros((len(DELTA_ACTIONS_DEG),), dtype=np.int64)
            first_two_counts = {}
            first_three_counts = {}
            prob_margin_vals = []
            logit_margin_vals = []
            chosen_prob_vals = []
            max_prob_vals = []
            for file_id in file_ids:
                file_payload = sim_payload['files'][file_id]
                _, _, stats = rollout_full_file_bandit(
                    model=model,
                    reward_env=reward_env,
                    file_payload=file_payload,
                    file_id=file_id,
                    policy_cfg=policy_cfg,
                    state_variant=state_variant,
                    delta_actions_deg=DELTA_ACTIONS_DEG,
                    initial_yaw_deg=yaw_deg,
                    deterministic=deterministic,
                    device=device,
                    sample_temperature=sample_temperature,
                    seed=sampled_seed,
                    split_name=f'{mode_name}_{split_name}_counterfactual',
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
            per_yaw[yaw_key] = {
                'file_count': int(len(file_ids)),
                'first_action_histogram': first_hist.astype(int).tolist(),
                'second_action_histogram': second_hist.astype(int).tolist(),
                'third_action_histogram': third_hist.astype(int).tolist(),
                'first_two_prefix_histogram': dict(sorted(first_two_counts.items())),
                'first_three_prefix_histogram': dict(sorted(first_three_counts.items())),
                'prob_margin_summary': summarize_scalar_list(prob_margin_vals),
                'logit_margin_summary': summarize_scalar_list(logit_margin_vals),
                'chosen_prob_summary': summarize_scalar_list(chosen_prob_vals),
                'max_prob_summary': summarize_scalar_list(max_prob_vals),
            }
        unique_first_counts = [len(set(v)) for v in file_first_actions.values()]
        same_first_rate = float(np.mean([len(set(v)) == 1 for v in file_first_actions.values()])) if file_first_actions else 0.0
        same_prefix_rate = float(np.mean([len(set(v)) == 1 for v in file_prefixes.values()])) if file_prefixes else 0.0
        out[mode_name] = {
            'analysis_steps': int(analysis_steps),
            'per_initial_yaw': per_yaw,
            'cross_yaw_state_dependence': {
                'files_evaluated': int(len(file_ids)),
                'mean_unique_first_actions_per_file': float(np.mean(unique_first_counts)) if unique_first_counts else 0.0,
                'same_first_action_across_all_initial_yaws_rate': same_first_rate,
                'same_first_three_prefix_across_all_initial_yaws_rate': same_prefix_rate,
            },
        }
    return out


def compute_local_file_metrics(sim_payload, reward_env, per_file_rollouts):
    rows = []
    for file_id, rollout in sorted(per_file_rollouts.items()):
        file_payload = sim_payload['files'][file_id]
        duration_arr = np.asarray(file_payload['duration_frames'], dtype=np.int64)
        yaw_arr = np.asarray(rollout['yaw_schedule'], dtype=np.float32)
        metrics = reward_env.evaluate_episode(
            file_id=file_id,
            seg_start_label_frame=int(file_payload['start_label_frame'][0]),
            duration_frames_arr=duration_arr,
            yaw_schedule_rad=yaw_arr,
        )
        rows.append({
            'file': str(file_id),
            'SELD': float(metrics['SELD']),
            'ER': float(metrics['ER']),
            'F_score': float(metrics['F_score']),
            'AngularError': float(metrics['AngularError']),
            'LR': float(metrics['LR']),
        })
    return rows


def summarize_eval(args):
    set_seed(args.seed)
    device = pick_device(args.device)
    ckpt, model = load_bandit_policy(args.checkpoint_path, device=device)
    state_variant = str(ckpt['state_variant'])
    initial_yaw_choices_deg = tuple(float(v) for v in parse_float_tuple(args.initial_yaw_choices_deg))
    delta_actions_deg = tuple(float(v) for v in ckpt['delta_actions_deg'])

    task820_ref_summary = read_ref_summary(args.task820_ref_summary)
    rows = []
    summaries = {}
    for split_name in ['smoke'] + (['smallval'] if args.run_smallval else []):
        defaults = default_paths(split_name, args.teacher_task_id)
        sim_payload = load_simulator(defaults['simulator_path'])
        file_ids = list(sim_payload.get('val_file_ids', []))
        feat_cache_root = os.path.join(args.eval_root, split_name, '_feat_label_cache')
        reward_env = DenseSeldReward(args.teacher_task_id, args.evaluator_job_id, args.device)

        greedy_rollout_dir = os.path.join(args.eval_root, split_name, 'greedy_rollouts')
        sampled_rollout_dir = os.path.join(args.eval_root, split_name, 'sampled_rollouts')
        fixed_yaw0_rollout_dir = os.path.join(args.eval_root, split_name, 'fixed_yaw0_rollouts')
        always_p15_rollout_dir = os.path.join(args.eval_root, split_name, 'always_p15_rollouts')

        greedy_stats, greedy_per_file = write_policy_rollout_csv_bandit(
            sim_payload, file_ids, model, reward_env, ckpt, state_variant, greedy_rollout_dir,
            initial_yaw_choices_deg, deterministic=True, device=device,
            sample_temperature=1.0, seed=args.seed, split_name=f'greedy_{split_name}',
        )
        sampled_stats, sampled_per_file = write_policy_rollout_csv_bandit(
            sim_payload, file_ids, model, reward_env, ckpt, state_variant, sampled_rollout_dir,
            initial_yaw_choices_deg, deterministic=False, device=device,
            sample_temperature=args.sample_temperature, seed=args.sampled_seed, split_name=f'sampled_{split_name}',
        )
        yaw0_map = {file_id: 0.0 for file_id in file_ids}
        fixed_yaw0_stats = write_constant_rollout_csv(sim_payload, file_ids, fixed_yaw0_rollout_dir, yaw0_map)
        always_p15_stats, always_p15_per_file = write_constant_action_rollout_csv(
            sim_payload,
            file_ids,
            always_p15_rollout_dir,
            initial_yaw_choices_deg=initial_yaw_choices_deg,
            delta_deg=15.0,
            seed=args.seed,
            split_name=f'always_p15_{split_name}',
        )

        greedy_induced = evaluate_induced_seld_local(
            rollout_dir=greedy_rollout_dir,
            evaluator_task_id=args.teacher_task_id,
            evaluator_job_id=args.evaluator_job_id,
            device=device,
            subset_file_ids=file_ids,
            subset_tag=defaults['subset_name'],
            oracle_suffix_tag=f'task830_greedy_{split_name}',
            induced_output_dir=os.path.join(args.eval_root, split_name, 'greedy_induced'),
            feat_label_root=feat_cache_root,
        )
        sampled_induced = evaluate_induced_seld_local(
            rollout_dir=sampled_rollout_dir,
            evaluator_task_id=args.teacher_task_id,
            evaluator_job_id=args.evaluator_job_id,
            device=device,
            subset_file_ids=file_ids,
            subset_tag=defaults['subset_name'],
            oracle_suffix_tag=f'task830_sampled_{split_name}',
            induced_output_dir=os.path.join(args.eval_root, split_name, 'sampled_induced'),
            feat_label_root=feat_cache_root,
        )
        fixed_yaw0_induced = evaluate_induced_seld_local(
            rollout_dir=fixed_yaw0_rollout_dir,
            evaluator_task_id=args.teacher_task_id,
            evaluator_job_id=args.evaluator_job_id,
            device=device,
            subset_file_ids=file_ids,
            subset_tag=defaults['subset_name'],
            oracle_suffix_tag=f'task830_fixed0_{split_name}',
            induced_output_dir=os.path.join(args.eval_root, split_name, 'fixed_yaw0_induced'),
            feat_label_root=feat_cache_root,
        )
        always_p15_induced = evaluate_induced_seld_local(
            rollout_dir=always_p15_rollout_dir,
            evaluator_task_id=args.teacher_task_id,
            evaluator_job_id=args.evaluator_job_id,
            device=device,
            subset_file_ids=file_ids,
            subset_tag=defaults['subset_name'],
            oracle_suffix_tag=f'task830_alwaysp15_{split_name}',
            induced_output_dir=os.path.join(args.eval_root, split_name, 'always_p15_induced'),
            feat_label_root=feat_cache_root,
        )

        task640_ref = read_ref_summary(defaults['task640v2_ref'])
        if split_name == 'smoke':
            task702_ref = read_ref_summary(args.task702_smoke_ref)
        else:
            task702_ref = read_ref_summary(args.task702_smallval_ref)
        task640_seld = extract_seld_scalar(task640_ref)
        task702_seld = extract_seld_scalar(task702_ref)
        task820_seld = None
        if task820_ref_summary and split_name in task820_ref_summary.get('summaries', {}):
            task820_seld = float(task820_ref_summary['summaries'][split_name]['greedy_induced']['SELD'])

        shortcut_analysis = analyze_shortcut_counterfactuals_bandit(
            sim_payload=sim_payload,
            file_ids=file_ids,
            model=model,
            reward_env=reward_env,
            policy_cfg=ckpt,
            state_variant=state_variant,
            initial_yaw_choices_deg=initial_yaw_choices_deg,
            device=device,
            sample_temperature=args.sample_temperature,
            sampled_seed=args.sampled_seed,
            split_name=split_name,
            analysis_steps=args.analysis_steps,
        )

        for policy_mode, induced, stats in [
            ('greedy', greedy_induced, greedy_stats),
            ('sampled', sampled_induced, sampled_stats),
        ]:
            rows.append({
                'split': split_name,
                'policy_mode': policy_mode,
                'rl_seld': float(induced['SELD']),
                'fixed_yaw0_seld': float(fixed_yaw0_induced['SELD']),
                'always_p15_seld': float(always_p15_induced['SELD']),
                'gap_vs_fixed_yaw0': float(induced['SELD'] - fixed_yaw0_induced['SELD']),
                'gap_vs_always_p15': float(induced['SELD'] - always_p15_induced['SELD']),
                'task640v2_both_seld': task640_seld,
                'gap_vs_task640v2_both': None if task640_seld is None else float(induced['SELD'] - task640_seld),
                'task702_best_seld': task702_seld,
                'gap_vs_task702_best': None if task702_seld is None else float(induced['SELD'] - task702_seld),
                'task820_greedy_seld': task820_seld,
                'gap_vs_task820_greedy': None if task820_seld is None else float(induced['SELD'] - task820_seld),
                'abstain_rate': float(stats.get('abstain_rate', stats['hold_ratio'])),
                'intervene_rate': float(stats.get('intervene_rate', stats['override_rate'])),
                'intervene_precision': float(stats.get('intervene_precision', 0.0)),
                'false_intervention_rate': float(stats.get('false_intervention_rate', 0.0)),
                'intervention_success_rate': float(stats.get('intervention_success_rate', 0.0)),
                'mean_intervention_gain': float(stats.get('mean_intervention_gain', 0.0)),
                'hold_ratio': float(stats['hold_ratio']),
                'override_rate': float(stats['override_rate']),
                'switch_rate': float(stats['switch_rate']),
                'avg_yaw_change_deg': float(stats['avg_yaw_change_deg']),
                'action_histogram': stats['action_histogram'],
                'action_entropy': histogram_entropy(stats['action_histogram']),
                'state_policy_entropy': float(stats['state_policy_entropy']),
                'prob_margin_mean': float(stats['prob_margin_summary']['mean']),
                'logit_margin_mean': float(stats['logit_margin_summary']['mean']),
                'chosen_prob_mean': float(stats['chosen_prob_summary']['mean']),
                'max_prob_mean': float(stats['max_prob_summary']['mean']),
                'first_action_histogram': stats['first_action_histogram'],
            })

        greedy_file_rows = compute_local_file_metrics(sim_payload, reward_env, greedy_per_file)
        always_p15_file_rows = compute_local_file_metrics(sim_payload, reward_env, always_p15_per_file)
        fixed_rollout_map = {file_id: {'yaw_schedule': [0.0] * len(sim_payload['files'][file_id]['segment_idx'])} for file_id in file_ids}
        fixed_file_rows = compute_local_file_metrics(sim_payload, reward_env, fixed_rollout_map)
        fixed_by_file = {row['file']: row for row in fixed_file_rows}
        p15_by_file = {row['file']: row for row in always_p15_file_rows}
        file_delta_rows = []
        for row in greedy_file_rows:
            file_id = row['file']
            file_delta_rows.append({
                'file': file_id,
                'policy_seld_local': float(row['SELD']),
                'fixed_yaw0_seld_local': float(fixed_by_file[file_id]['SELD']),
                'always_p15_seld_local': float(p15_by_file[file_id]['SELD']),
                'delta_vs_fixed_yaw0_local': float(row['SELD'] - fixed_by_file[file_id]['SELD']),
                'delta_vs_always_p15_local': float(row['SELD'] - p15_by_file[file_id]['SELD']),
            })

        summaries[split_name] = {
            'greedy_induced': greedy_induced,
            'sampled_induced': sampled_induced,
            'fixed_yaw0_induced': fixed_yaw0_induced,
            'always_p15_induced': always_p15_induced,
            'greedy_rollout_stats': greedy_stats,
            'sampled_rollout_stats': sampled_stats,
            'fixed_yaw0_rollout_stats': fixed_yaw0_stats,
            'always_p15_rollout_stats': always_p15_stats,
            'task640v2_ref': task640_ref,
            'task702_ref': task702_ref,
            'task820_ref_seld': task820_seld,
            'shortcut_analysis': shortcut_analysis,
            'file_level_local_delta': file_delta_rows,
        }

    ensure_dir(os.path.dirname(args.summary_json))
    model_kind = str(ckpt.get('model_kind', 'plain_bandit'))
    task_tag = str(ckpt.get('task_tag', 'task830c' if model_kind == 'abstaining_bandit' else 'task830'))
    out = {
        'task': task_tag,
        'branch_type': 'abstaining_contextual_bandit_eval' if model_kind == 'abstaining_bandit' else 'full_information_contextual_bandit_eval',
        'checkpoint_path': args.checkpoint_path,
        'state_variant': state_variant,
        'objective': ckpt['objective'],
        'model_kind': model_kind,
        'delta_actions_deg': list(delta_actions_deg),
        'summaries': summaries,
        'comparison_rows': rows,
    }
    with open(args.summary_json, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2)
    with open(args.summary_md, 'w', encoding='utf-8') as f:
        f.write('# Task830 Full-Information Contextual Bandit Eval\n\n')
        f.write(f'- state_variant: `{state_variant}`\n')
        f.write(f'- objective: `{ckpt["objective"]}`\n')
        for row in rows:
            f.write(
                f"- {row['split']} {row['policy_mode']}: RL `{row['rl_seld']:.6f}`, always_p15 `{row['always_p15_seld']:.6f}`, "
                f"task640 `{row['task640v2_both_seld']}`, task702 `{row['task702_best_seld']}`, task820 `{row['task820_greedy_seld']}`\n"
            )
    with open(args.results_csv, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ['split'])
        writer.writeheader()
        writer.writerows(rows)
    with open(args.file_delta_csv, 'w', encoding='utf-8', newline='') as f:
        fieldnames = ['split', 'file', 'policy_seld_local', 'fixed_yaw0_seld_local', 'always_p15_seld_local', 'delta_vs_fixed_yaw0_local', 'delta_vs_always_p15_local']
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for split_name, sd in summaries.items():
            for row in sd['file_level_local_delta']:
                writer.writerow({'split': split_name, **row})
    print(json.dumps({'summary_json': args.summary_json, 'rows': rows}, indent=2))


def main():
    parser = argparse.ArgumentParser(description='Task830 full-information contextual bandit / offline action-evaluation policy learning')
    sub = parser.add_subparsers(dest='cmd', required=True)

    build = sub.add_parser('build-dataset')
    build.add_argument('--teacher-task-id', default='612')
    build.add_argument('--simulator-path', default='results_l2/task650_simulator/task650_smoke_t612/simulator.pt')
    build.add_argument('--evaluator-job-id', default='oracle612')
    build.add_argument('--device', default='auto')
    build.add_argument('--current-yaw-choices-deg', default='-90,-75,-60,-45,-30,-15,0,15,30,45,60,75,90')
    build.add_argument('--prev-action-ids', default='0,1,2')
    build.add_argument('--state-variants', default='baseline,state_a')
    build.add_argument('--dataset-npz', required=True)
    build.add_argument('--metadata-csv', required=True)
    build.add_argument('--summary-json', required=True)
    build.add_argument('--seed', type=int, default=7)

    train = sub.add_parser('train')
    train.add_argument('--teacher-task-id', default='612')
    train.add_argument('--dataset-npz', required=True)
    train.add_argument('--state-variant', default='state_a')
    train.add_argument('--objective', choices=['soft', 'hard', 'hard_cb', 'hard_cbym', 'hard_hybrid', 'abstain_hard', 'abstain_soft'], default='soft')
    train.add_argument('--device', default='auto')
    train.add_argument('--hidden-dim', type=int, default=128)
    train.add_argument('--lr', type=float, default=1e-3)
    train.add_argument('--weight-decay', type=float, default=1e-4)
    train.add_argument('--batch-size', type=int, default=256)
    train.add_argument('--max-epochs', type=int, default=30)
    train.add_argument('--reward-tau', type=float, default=0.01)
    train.add_argument('--margin-scale', type=float, default=0.01)
    train.add_argument('--margin-floor', type=float, default=0.05)
    train.add_argument('--weight-clip-min', type=float, default=0.25)
    train.add_argument('--weight-clip-max', type=float, default=4.0)
    train.add_argument('--hybrid-margin-threshold', type=float, default=0.01)
    train.add_argument('--abstain-gain-threshold', type=float, default=0.01)
    train.add_argument('--abstain-margin-threshold', type=float, default=0.003)
    train.add_argument('--gate-loss-weight', type=float, default=1.0)
    train.add_argument('--action-loss-weight', type=float, default=1.0)
    train.add_argument('--gate-threshold-candidates', default='0.5,0.6,0.7,0.8,0.9,0.95')
    train.add_argument('--gate-pos-weight-max', type=float, default=8.0)
    train.add_argument('--gate-weight-mode', choices=['none', 'margin'], default='none')
    train.add_argument('--gate-margin-scale', type=float, default=0.01)
    train.add_argument('--gate-positive-boost', type=float, default=1.0)
    train.add_argument('--gate-near-tie-band', type=float, default=0.003)
    train.add_argument('--gate-near-tie-weight', type=float, default=0.5)
    train.add_argument('--gate-weight-clip-min', type=float, default=0.25)
    train.add_argument('--gate-weight-clip-max', type=float, default=4.0)
    train.add_argument('--gate-calibration-mode', choices=['reward', 'precision_gain'], default='reward')
    train.add_argument('--gate-calibration-reward-weight', type=float, default=1.0)
    train.add_argument('--gate-calibration-gain-weight', type=float, default=0.0)
    train.add_argument('--gate-calibration-precision-weight', type=float, default=0.0)
    train.add_argument('--gate-calibration-false-weight', type=float, default=0.0)
    train.add_argument('--gate-calibration-rate-weight', type=float, default=0.0)
    train.add_argument('--checkpoint-path', required=True)
    train.add_argument('--summary-json', required=True)
    train.add_argument('--train-csv', required=True)
    train.add_argument('--task-tag', default='task830')
    train.add_argument('--seed', type=int, default=7)

    evalp = sub.add_parser('eval')
    evalp.add_argument('--teacher-task-id', default='612')
    evalp.add_argument('--checkpoint-path', required=True)
    evalp.add_argument('--evaluator-job-id', default='oracle612')
    evalp.add_argument('--device', default='auto')
    evalp.add_argument('--run-smallval', action='store_true')
    evalp.add_argument('--initial-yaw-choices-deg', default='-30,0,30')
    evalp.add_argument('--sample-temperature', type=float, default=1.0)
    evalp.add_argument('--sampled-seed', type=int, default=19)
    evalp.add_argument('--analysis-steps', type=int, default=3)
    evalp.add_argument('--eval-root', required=True)
    evalp.add_argument('--summary-json', required=True)
    evalp.add_argument('--summary-md', required=True)
    evalp.add_argument('--results-csv', required=True)
    evalp.add_argument('--file-delta-csv', required=True)
    evalp.add_argument('--task702-smoke-ref', default='policy_eval/task702_cls_h1_h128_selectorA/smoke/summary.json')
    evalp.add_argument('--task702-smallval-ref', default='policy_eval/task702_cls_h1_h128_selectorA_reval/smallval/summary.json')
    evalp.add_argument('--task820-ref-summary', default='policy_eval/task820_rlonly_task820_smoke_t612/summary.json')
    evalp.add_argument('--seed', type=int, default=7)

    args = parser.parse_args()
    if args.cmd == 'build-dataset':
        build_dataset(args)
    elif args.cmd == 'train':
        if str(args.objective).startswith('abstain_'):
            train_abstaining_bandit(args)
        else:
            train_bandit(args)
    elif args.cmd == 'eval':
        summarize_eval(args)


if __name__ == '__main__':
    main()
