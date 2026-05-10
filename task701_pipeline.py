#!/usr/bin/env python3
import argparse
import csv
import json
import math
import os
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from eval_task640 import build_gaps, compare_refs, pick_device
from task63_policy import ensure_dir
from task640_model import RolloutResult, action_meta_from_dataset, apply_absolute_action
from task642_pipeline import standardize
from task650_pipeline import evaluate_rollout_bundle
from task700_pipeline import default_paths, load_critic_checkpoint, predict_critic_tables, softmax_np

EPS = 1e-8


@dataclass
class TrainArtifacts:
    model: nn.Module
    feature_mean: np.ndarray
    feature_std: np.ndarray
    train_summary: dict
    val_summary: dict
    history: list


class DeltaPolicyNet(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_actions, delta_clip):
        super().__init__()
        self.num_actions = int(num_actions)
        self.delta_clip = float(delta_clip)
        self.backbone = nn.Sequential(
            nn.Linear(int(input_dim), int(hidden_dim)),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.ReLU(),
        )
        self.delta_head = nn.Linear(int(hidden_dim), int(num_actions))
        self.gate_head = nn.Linear(int(hidden_dim), 1)

    def forward(self, x):
        hidden = self.backbone(x)
        raw_delta = self.delta_head(hidden)
        gate = torch.sigmoid(self.gate_head(hidden))
        delta = self.delta_clip * torch.tanh(raw_delta) * gate
        return delta, gate.squeeze(-1)


class DistillDataset(torch.utils.data.Dataset):
    def __init__(self, target_payload, pred_tables, sigma_tables, split_name, variant_cfg):
        self.features = []
        self.base_prob = []
        self.target_prob = []
        self.base_action = []
        self.planner_action = []
        self.critic_best_action = []
        self.critic_best_score = []
        self.sample_weight = []
        self.file_ids = list(target_payload.get(f'{split_name}_file_ids', [])) or list(target_payload['files'].keys())
        for file_id in self.file_ids:
            file_payload = target_payload['files'][file_id]
            raw_payload = target_payload['files_raw'][file_id]
            state = np.asarray(file_payload['state_features'], dtype=np.float32)
            adv = np.asarray(file_payload['advantage_tables'][1], dtype=np.float32)
            greedy = np.asarray(file_payload['greedy_action_tables'][1], dtype=np.int64)
            base_action = np.asarray(file_payload['base_action_table'], dtype=np.int64)
            score = np.asarray(raw_payload['score_table'], dtype=np.float32)
            nb_segments, nb_prev, nb_prev_actions, state_dim = state.shape
            nb_actions = score.shape[-1]
            repeated_score = np.repeat(score[:, :, None, :], nb_prev_actions, axis=2)
            base_prob = np.reshape([softmax_np(row) for row in repeated_score.reshape(-1, nb_actions)], (-1, nb_actions)).astype(np.float32)
            pred_adv = np.asarray(pred_tables[file_id], dtype=np.float32).reshape(-1, nb_actions)
            pred_sigma = np.asarray(sigma_tables[file_id], dtype=np.float32).reshape(-1, nb_actions)
            feat = np.concatenate([
                state.reshape(-1, state_dim).astype(np.float32),
                base_prob,
                pred_adv,
                pred_sigma,
            ], axis=1)
            flat_adv = adv.reshape(-1, nb_actions).astype(np.float32)
            flat_greedy = greedy.reshape(-1).astype(np.int64)
            flat_base = base_action.reshape(-1).astype(np.int64)
            target_prob = []
            weights = []
            critic_best = np.argmax(pred_adv, axis=1).astype(np.int64)
            critic_best_score = np.max(pred_adv / (1.0 + float(variant_cfg['beta']) * pred_sigma), axis=1).astype(np.float32)
            for i in range(feat.shape[0]):
                target_prob.append(build_target_distribution(
                    base_prob=base_prob[i],
                    base_action=int(flat_base[i]),
                    planner_action=int(flat_greedy[i]),
                    planner_adv=flat_adv[i],
                    critic_adv=pred_adv[i],
                    critic_sigma=pred_sigma[i],
                    variant_cfg=variant_cfg,
                ))
                weights.append(1.0 + max(float(np.max(flat_adv[i])), 0.0))
            self.features.append(feat)
            self.base_prob.append(base_prob)
            self.target_prob.append(np.asarray(target_prob, dtype=np.float32))
            self.base_action.append(flat_base)
            self.planner_action.append(flat_greedy)
            self.critic_best_action.append(critic_best)
            self.critic_best_score.append(critic_best_score)
            self.sample_weight.append(np.asarray(weights, dtype=np.float32))
        self.features = np.concatenate(self.features, axis=0) if self.features else np.zeros((0, 1), dtype=np.float32)
        self.base_prob = np.concatenate(self.base_prob, axis=0) if self.base_prob else np.zeros((0, 8), dtype=np.float32)
        self.target_prob = np.concatenate(self.target_prob, axis=0) if self.target_prob else np.zeros((0, 8), dtype=np.float32)
        self.base_action = np.concatenate(self.base_action, axis=0) if self.base_action else np.zeros((0,), dtype=np.int64)
        self.planner_action = np.concatenate(self.planner_action, axis=0) if self.planner_action else np.zeros((0,), dtype=np.int64)
        self.critic_best_action = np.concatenate(self.critic_best_action, axis=0) if self.critic_best_action else np.zeros((0,), dtype=np.int64)
        self.critic_best_score = np.concatenate(self.critic_best_score, axis=0) if self.critic_best_score else np.zeros((0,), dtype=np.float32)
        self.sample_weight = np.concatenate(self.sample_weight, axis=0) if self.sample_weight else np.zeros((0,), dtype=np.float32)

    def __len__(self):
        return int(self.features.shape[0])

    def __getitem__(self, idx):
        return {
            'feature': torch.from_numpy(self.features[idx]),
            'base_prob': torch.from_numpy(self.base_prob[idx]),
            'target_prob': torch.from_numpy(self.target_prob[idx]),
            'base_action': torch.tensor(int(self.base_action[idx]), dtype=torch.long),
            'planner_action': torch.tensor(int(self.planner_action[idx]), dtype=torch.long),
            'critic_best_action': torch.tensor(int(self.critic_best_action[idx]), dtype=torch.long),
            'critic_best_score': torch.tensor(float(self.critic_best_score[idx]), dtype=torch.float32),
            'sample_weight': torch.tensor(float(self.sample_weight[idx]), dtype=torch.float32),
        }


def build_target_distribution(base_prob, base_action, planner_action, planner_adv, critic_adv, critic_sigma, variant_cfg):
    base_prob = np.asarray(base_prob, dtype=np.float32)
    nb_actions = int(base_prob.shape[0])
    planner_adv = np.asarray(planner_adv, dtype=np.float32)
    critic_adv = np.asarray(critic_adv, dtype=np.float32)
    critic_sigma = np.asarray(critic_sigma, dtype=np.float32)
    if variant_cfg['target_mode'] == 'planner_soft':
        best_adv = float(np.max(planner_adv))
        if best_adv <= 0.0 or int(planner_action) == int(base_action):
            return base_prob.astype(np.float32)
        one_planner = np.zeros((nb_actions,), dtype=np.float32)
        one_planner[int(planner_action)] = 1.0
        one_base = np.zeros((nb_actions,), dtype=np.float32)
        one_base[int(base_action)] = 1.0
        target = 0.55 * one_planner + 0.20 * one_base + 0.25 * base_prob
        target = target / max(float(np.sum(target)), EPS)
        return target.astype(np.float32)
    scaled = np.maximum(critic_adv / (1.0 + float(variant_cfg['beta']) * critic_sigma), 0.0)
    if float(np.max(scaled)) <= 0.0:
        return base_prob.astype(np.float32)
    temp = float(variant_cfg.get('temperature', 0.15))
    weights = np.exp(scaled / max(temp, 1e-3))
    weights = weights / max(float(np.sum(weights)), EPS)
    mix = float(variant_cfg['adv_mix'])
    target = (1.0 - mix) * base_prob + mix * weights
    target = target / max(float(np.sum(target)), EPS)
    return target.astype(np.float32)


def kl_divergence_to_base(new_prob, base_prob):
    return torch.sum(new_prob * (torch.log(new_prob + EPS) - torch.log(base_prob + EPS)), dim=-1)


def evaluate_loader(model, loader, device, variant_cfg):
    model.eval()
    losses = []
    kl_values = []
    delta_norms = []
    planner_agree = []
    critic_hit = []
    gate_values = []
    with torch.no_grad():
        for batch in loader:
            feature = batch['feature'].to(device)
            base_prob = batch['base_prob'].to(device)
            target_prob = batch['target_prob'].to(device)
            planner_action = batch['planner_action'].to(device)
            critic_best_action = batch['critic_best_action'].to(device)
            critic_best_score = batch['critic_best_score'].to(device)
            weight = batch['sample_weight'].to(device)
            delta, gate = model(feature)
            new_logits = torch.log(base_prob + EPS) + delta
            new_prob = torch.softmax(new_logits, dim=-1)
            target_ce = -(target_prob * torch.log(new_prob + EPS)).sum(dim=-1)
            kl = kl_divergence_to_base(new_prob, base_prob)
            delta_norm = torch.norm(delta, dim=-1)
            loss = (target_ce + float(variant_cfg['kl_weight']) * kl + float(variant_cfg['delta_weight']) * (delta_norm ** 2)) * weight
            losses.append(float(loss.mean().item()))
            kl_values.append(kl.cpu().numpy())
            delta_norms.append(delta_norm.cpu().numpy())
            pred_action = torch.argmax(new_prob, dim=-1)
            planner_agree.append((pred_action == planner_action).float().cpu().numpy())
            hit = ((critic_best_score > 0.0) & (pred_action == critic_best_action)).float().cpu().numpy()
            critic_hit.append(hit)
            gate_values.append(gate.cpu().numpy())
    def _concat(xs):
        return np.concatenate(xs, axis=0) if xs else np.zeros((0,), dtype=np.float32)
    kl_vals = _concat(kl_values)
    delta_vals = _concat(delta_norms)
    planner_vals = _concat(planner_agree)
    critic_vals = _concat(critic_hit)
    gate_vals = _concat(gate_values)
    return {
        'loss': float(np.mean(losses)) if losses else 0.0,
        'kl_mean': float(np.mean(kl_vals)) if kl_vals.size else 0.0,
        'delta_norm_mean': float(np.mean(delta_vals)) if delta_vals.size else 0.0,
        'planner_agreement_rate': float(np.mean(planner_vals)) if planner_vals.size else 0.0,
        'critic_high_adv_hit_rate': float(np.mean(critic_vals)) if critic_vals.size else 0.0,
        'gate_mean': float(np.mean(gate_vals)) if gate_vals.size else 0.0,
    }


def train_variant(smoke_payload, pred_tables, sigma_tables, variant_cfg, device, hidden_dim, batch_size, max_epochs, lr, weight_decay):
    train_ds = DistillDataset(smoke_payload, pred_tables, sigma_tables, 'train', variant_cfg)
    val_ds = DistillDataset(smoke_payload, pred_tables, sigma_tables, 'val', variant_cfg)
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise RuntimeError('empty distillation dataset')
    train_feat_std, val_feat_std, feat_mean, feat_std = standardize(train_ds.features, val_ds.features)
    train_ds.features = train_feat_std
    val_ds.features = val_feat_std
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=min(int(batch_size), len(train_ds)), shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=min(int(batch_size), len(val_ds)), shuffle=False)
    model = DeltaPolicyNet(train_ds.features.shape[1], int(hidden_dim), train_ds.base_prob.shape[1], float(variant_cfg['delta_clip'])).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    history = []
    best = None
    best_state = None
    for epoch in range(1, int(max_epochs) + 1):
        model.train()
        epoch_losses = []
        for batch in train_loader:
            feature = batch['feature'].to(device)
            base_prob = batch['base_prob'].to(device)
            target_prob = batch['target_prob'].to(device)
            weight = batch['sample_weight'].to(device)
            opt.zero_grad()
            delta, gate = model(feature)
            new_logits = torch.log(base_prob + EPS) + delta
            new_prob = torch.softmax(new_logits, dim=-1)
            target_ce = -(target_prob * torch.log(new_prob + EPS)).sum(dim=-1)
            kl = kl_divergence_to_base(new_prob, base_prob)
            delta_norm = torch.norm(delta, dim=-1)
            loss = ((target_ce + float(variant_cfg['kl_weight']) * kl + float(variant_cfg['delta_weight']) * (delta_norm ** 2)) * weight).mean()
            loss.backward()
            opt.step()
            epoch_losses.append(float(loss.item()))
        val_eval = evaluate_loader(model, val_loader, device, variant_cfg)
        row = {'epoch': int(epoch), 'train_loss': float(np.mean(epoch_losses)) if epoch_losses else 0.0, **val_eval}
        history.append(row)
        score = row['loss'] - 0.05 * row['planner_agreement_rate']
        if best is None or score < best['score']:
            best = {**row, 'score': float(score)}
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    train_eval = evaluate_loader(model, train_loader, device, variant_cfg)
    val_eval = evaluate_loader(model, val_loader, device, variant_cfg)
    return TrainArtifacts(model=model, feature_mean=feat_mean, feature_std=feat_std, train_summary=train_eval, val_summary=val_eval, history=history)


def make_actor_input(state_feature, base_prob, critic_adv, critic_sigma, feat_mean, feat_std):
    feature = np.concatenate([
        np.asarray(state_feature, dtype=np.float32),
        np.asarray(base_prob, dtype=np.float32),
        np.asarray(critic_adv, dtype=np.float32),
        np.asarray(critic_sigma, dtype=np.float32),
    ], axis=0).astype(np.float32)
    return ((feature - feat_mean) / feat_std).astype(np.float32)


def rollout_variant(target_payload, pred_tables, sigma_tables, model, feat_mean, feat_std, variant_cfg, refs, split_name, teacher_task_id, evaluator_job_id, output_root, planner_best_seld):
    meta = target_payload['meta']
    action_names = list(target_payload['action_space'])
    action_meta = action_meta_from_dataset(meta)
    device = next(model.parameters()).device
    results = []
    override_rates = []
    action_hist = []
    file_rows = []
    delta_rows = []
    kl_rows = []
    agreement_rows = []
    all_rollout_rows = []
    target_file_ids = list(target_payload['files'].keys())
    for file_id in target_file_ids:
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
        file_proxy_return = 0.0
        file_override = 0
        file_hist = np.zeros((len(action_names),), dtype=np.int64)
        file_delta = []
        file_kl = []
        file_planner_agree = []
        file_critic_hit = []
        for seg_idx in range(nb_segments):
            score = np.asarray(raw_file['score_table'][seg_idx, prev_idx], dtype=np.float32)
            base_prob = softmax_np(score)
            base_action = int(target_file['base_action_table'][seg_idx, prev_idx, prev_action_id])
            critic_adv = np.asarray(pred_tables[file_id][seg_idx, prev_idx, prev_action_id], dtype=np.float32)
            critic_sigma = np.asarray(sigma_tables[file_id][seg_idx, prev_idx, prev_action_id], dtype=np.float32)
            state_feature = np.asarray(target_file['state_features'][seg_idx, prev_idx, prev_action_id], dtype=np.float32)
            actor_input = make_actor_input(state_feature, base_prob, critic_adv, critic_sigma, feat_mean, feat_std)
            with torch.no_grad():
                delta, gate = model(torch.from_numpy(actor_input[None, :]).to(device))
            delta = delta.squeeze(0).cpu().numpy()
            new_logits = np.log(base_prob + EPS) + delta
            new_prob = np.exp(new_logits - np.max(new_logits))
            new_prob = new_prob / max(float(np.sum(new_prob)), EPS)
            chosen_action = int(np.argmax(new_prob))
            planner_action = int(target_file['greedy_action_tables'][1][seg_idx, prev_idx, prev_action_id])
            critic_best_action = int(np.argmax(critic_adv / (1.0 + float(variant_cfg['beta']) * critic_sigma)))
            kl = float(np.sum(new_prob * (np.log(new_prob + EPS) - np.log(base_prob + EPS))))
            delta_norm = float(np.linalg.norm(delta))
            file_delta.append(delta_norm)
            file_kl.append(kl)
            file_planner_agree.append(float(chosen_action == planner_action))
            critic_high = float(np.max(critic_adv / (1.0 + float(variant_cfg['beta']) * critic_sigma)) > 0.0)
            file_critic_hit.append(float(chosen_action == critic_best_action) if critic_high else np.nan)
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
            file_proxy_return += proxy_reward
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
                'target_action_id': int(target_action),
                'target_action': action_names[target_action],
                'yaw_rad': float(yaw_rad),
                'yaw_deg': float(yaw_deg),
                'yaw_bin': int(yaw_bin),
                'target_yaw_rad': float(target_yaw_ref),
                'target_yaw_deg': float(np.rad2deg(target_yaw_ref)),
                'target_yaw_bin': int(target_yaw_bin_ref),
                'planner_action': action_names[planner_action],
                'critic_best_action': action_names[critic_best_action],
                'proxy_reward': float(proxy_reward),
                'delta_norm': float(delta_norm),
                'kl_to_base': float(kl),
                'planner_agree': int(chosen_action == planner_action),
                'critic_high_adv_hit': 0 if not critic_high else int(chosen_action == critic_best_action),
                'top1_top2_margin': float(raw_file['task640_teacher_top1_margin'][seg_idx, prev_idx]),
                'top1_hold_margin': float(raw_file['task640_teacher_top1_hold_margin'][seg_idx, prev_idx]),
                'hold_near_best': int(raw_file['task640_hold_near_best'][seg_idx, prev_idx]),
                'conditional_hold_activation': 0,
                'pred_entropy': float(entropy),
            })
            pred_action_ids.append(chosen_action)
            target_action_ids.append(target_action)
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
        valid_critic = np.asarray([v for v in file_critic_hit if not np.isnan(v)], dtype=np.float32)
        file_rows.append({
            'split': split_name,
            'variant': variant_cfg['name'],
            'file_id': file_id,
            'proxy_return': float(file_proxy_return),
            'hold_ratio': float(np.mean(np.asarray(pred_action_ids) == 0)) if pred_action_ids else 0.0,
            'switch_rate': float(np.mean(np.asarray(pred_action_ids)[1:] != np.asarray(pred_action_ids)[:-1])) if len(pred_action_ids) > 1 else 0.0,
            'override_rate': float(file_override) / float(max(nb_segments, 1)),
            'dominant_action': action_names[int(np.argmax(file_hist))],
            'delta_norm_mean': float(np.mean(file_delta)) if file_delta else 0.0,
            'kl_mean': float(np.mean(file_kl)) if file_kl else 0.0,
            'planner_agreement_rate': float(np.mean(file_planner_agree)) if file_planner_agree else 0.0,
            'critic_high_adv_hit_rate': float(np.mean(valid_critic)) if valid_critic.size else 0.0,
        })
        delta_rows.append({
            'split': split_name,
            'variant': variant_cfg['name'],
            'file_id': file_id,
            'delta_norm_mean': float(np.mean(file_delta)) if file_delta else 0.0,
            'delta_norm_p95': float(np.percentile(file_delta, 95)) if file_delta else 0.0,
            'delta_norm_max': float(np.max(file_delta)) if file_delta else 0.0,
        })
        kl_rows.append({
            'split': split_name,
            'variant': variant_cfg['name'],
            'file_id': file_id,
            'kl_mean': float(np.mean(file_kl)) if file_kl else 0.0,
            'kl_p95': float(np.percentile(file_kl, 95)) if file_kl else 0.0,
            'kl_max': float(np.max(file_kl)) if file_kl else 0.0,
        })
        agreement_rows.append({
            'split': split_name,
            'variant': variant_cfg['name'],
            'file_id': file_id,
            'planner_agreement_rate': float(np.mean(file_planner_agree)) if file_planner_agree else 0.0,
            'critic_high_adv_hit_rate': float(np.mean(valid_critic)) if valid_critic.size else 0.0,
        })
        all_rollout_rows.extend(rows)
    induced_output_dir = os.path.join(output_root, 'induced')
    rollout_dir = os.path.join(output_root, 'rollouts')
    induced = evaluate_rollout_bundle(
        results,
        rollout_dir,
        induced_output_dir,
        teacher_task_id=teacher_task_id,
        evaluator_job_id=evaluator_job_id,
        subset_file_ids=target_file_ids,
        subset_tag=target_payload['subset_tag'],
        oracle_suffix_tag=f'task701_{variant_cfg["name"]}_{split_name}',
        force_rebuild=True,
    )
    from task640_model import summarize_rollouts
    imitation = summarize_rollouts(results, meta)
    full_hist = np.mean(np.asarray(action_hist, dtype=np.float32), axis=0).tolist() if action_hist else [0.0] * len(action_names)
    comparison = build_gaps(induced, refs)
    valid_planner_agree = [r['planner_agreement_rate'] for r in agreement_rows]
    valid_critic_hit = [r['critic_high_adv_hit_rate'] for r in agreement_rows]
    delta_norm_values = [r['delta_norm_mean'] for r in delta_rows]
    kl_values = [r['kl_mean'] for r in kl_rows]
    summary = {
        'variant': variant_cfg['name'],
        'split': split_name,
        'induced_seld': induced,
        'imitation_metrics': imitation,
        'full_action_histogram': full_hist,
        'override_rate': float(np.mean(override_rates)) if override_rates else 0.0,
        'comparison_gaps': comparison,
        'gap_to_task700_best_planner': float(induced['SELD']) - float(planner_best_seld),
        'planner_recovery_ratio': 0.0 if comparison.get('task640v2') is None else (
            float(comparison['task640v2'] - induced['SELD']) / max(float(comparison['task640v2'] - planner_best_seld), EPS)
        ),
        'delta_norm_stats': {
            'mean': float(np.mean(delta_norm_values)) if delta_norm_values else 0.0,
            'p95': float(np.percentile(delta_norm_values, 95)) if delta_norm_values else 0.0,
            'max': float(np.max(delta_norm_values)) if delta_norm_values else 0.0,
        },
        'kl_stats': {
            'mean': float(np.mean(kl_values)) if kl_values else 0.0,
            'p95': float(np.percentile(kl_values, 95)) if kl_values else 0.0,
            'max': float(np.max(kl_values)) if kl_values else 0.0,
        },
        'planner_agreement_rate': float(np.mean(valid_planner_agree)) if valid_planner_agree else 0.0,
        'critic_high_adv_hit_rate': float(np.mean(valid_critic_hit)) if valid_critic_hit else 0.0,
        'file_rows': file_rows,
        'delta_rows': delta_rows,
        'kl_rows': kl_rows,
        'agreement_rows': agreement_rows,
    }
    return summary


def save_json_md(path_root, summary):
    ensure_dir(path_root)
    with open(os.path.join(path_root, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(path_root, 'summary.md'), 'w', encoding='utf-8') as f:
        f.write(f'# {summary["variant"]} {summary["split"]}\n\n')
        f.write(f'- induced_seld: `{summary["induced_seld"]["SELD"]:.6f}`\n')
        f.write(f'- gap_to_task640v2: `{summary["comparison_gaps"].get("gap_to_task640v2_SELD")}`\n')
        f.write(f'- gap_to_lag_prev_teacher: `{summary["comparison_gaps"].get("gap_to_lag_prev_teacher_SELD")}`\n')
        f.write(f'- planner_recovery_ratio: `{summary["planner_recovery_ratio"]:.6f}`\n')
        f.write(f'- delta_norm_mean: `{summary["delta_norm_stats"]["mean"]:.6f}`\n')
        f.write(f'- kl_mean: `{summary["kl_stats"]["mean"]:.6f}`\n')


def variant_configs():
    return {
        'delta_soft_small': {
            'name': 'delta_soft_small',
            'target_mode': 'planner_soft',
            'kl_weight': 2.0,
            'delta_weight': 0.20,
            'delta_clip': 0.25,
            'beta': 1.0,
            'temperature': 0.15,
        },
        'delta_adv_small': {
            'name': 'delta_adv_small',
            'target_mode': 'adv',
            'kl_weight': 2.0,
            'delta_weight': 0.20,
            'delta_clip': 0.25,
            'beta': 1.0,
            'adv_mix': 0.25,
            'temperature': 0.15,
        },
        'delta_adv_medium': {
            'name': 'delta_adv_medium',
            'target_mode': 'adv',
            'kl_weight': 1.0,
            'delta_weight': 0.10,
            'delta_clip': 0.50,
            'beta': 0.5,
            'adv_mix': 0.40,
            'temperature': 0.15,
        },
    }


def load_task700_refs(split_name, teacher_task_id):
    defaults = default_paths('smallval' if split_name.startswith('smallval') else 'smoke', teacher_task_id)
    subset = 'smallval8' if split_name.startswith('smallval') else 'smoke'
    refs = compare_refs(
        subset,
        task634_ref=defaults['task634_ref'],
        task635_ref=defaults['task635_ref'],
        task636_ref=defaults['task636_ref'],
        task639v3_ref=defaults['task639v3_ref'],
        task640v3_ref=defaults['task640v3_ref'],
        task640v2_ref=defaults['task640v2_ref'],
    )
    return refs


def cmd_train_eval(args):
    configs = variant_configs()
    cfg = configs[args.variant]
    smoke_payload = torch.load(args.smoke_target_path, map_location='cpu', weights_only=False)
    device = pick_device(args.device)
    ckpt, critic_model = load_critic_checkpoint(args.critic_checkpoint, device)
    smoke_pred, smoke_sigma, _, _ = predict_critic_tables(smoke_payload, ckpt, critic_model, device)
    artifacts = train_variant(
        smoke_payload=smoke_payload,
        pred_tables=smoke_pred,
        sigma_tables=smoke_sigma,
        variant_cfg=cfg,
        device=device,
        hidden_dim=int(args.hidden_dim),
        batch_size=int(args.batch_size),
        max_epochs=int(args.max_epochs),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
    )
    ensure_dir(os.path.dirname(args.checkpoint_path))
    torch.save({
        'model_state': artifacts.model.state_dict(),
        'feature_mean': artifacts.feature_mean,
        'feature_std': artifacts.feature_std,
        'input_dim': int(artifacts.feature_mean.shape[-1]),
        'hidden_dim': int(args.hidden_dim),
        'num_actions': int(len(smoke_payload['action_space'])),
        'delta_clip': float(cfg['delta_clip']),
        'variant_cfg': cfg,
        'train_summary': artifacts.train_summary,
        'val_summary': artifacts.val_summary,
        'history': artifacts.history,
    }, args.checkpoint_path)
    smoke_refs = load_task700_refs('smoke', args.teacher_task_id)
    smoke_planner = json.load(open(args.smoke_planner_summary_json, 'r', encoding='utf-8'))
    smoke_summary = rollout_variant(
        target_payload=smoke_payload,
        pred_tables=smoke_pred,
        sigma_tables=smoke_sigma,
        model=artifacts.model.to(device),
        feat_mean=np.asarray(artifacts.feature_mean, dtype=np.float32),
        feat_std=np.asarray(artifacts.feature_std, dtype=np.float32),
        variant_cfg=cfg,
        refs=smoke_refs,
        split_name='smoke',
        teacher_task_id=args.teacher_task_id,
        evaluator_job_id=args.evaluator_job_id,
        output_root=os.path.join(args.eval_root, 'smoke_artifacts'),
        planner_best_seld=float(smoke_planner['best_planner']['induced_seld']),
    )
    smoke_summary['train_eval'] = artifacts.train_summary
    smoke_summary['val_eval'] = artifacts.val_summary
    save_json_md(os.path.join(args.eval_root, 'smoke'), smoke_summary)
    result = {
        'variant': args.variant,
        'config': cfg,
        'checkpoint_path': args.checkpoint_path,
        'smoke_summary': smoke_summary,
        'train_eval': artifacts.train_summary,
        'val_eval': artifacts.val_summary,
    }
    if args.smallval_target_path and os.path.isfile(args.smallval_target_path) and args.smallval_planner_summary_json and os.path.isfile(args.smallval_planner_summary_json):
        smallval_payload = torch.load(args.smallval_target_path, map_location='cpu', weights_only=False)
        smallval_pred, smallval_sigma, _, _ = predict_critic_tables(smallval_payload, ckpt, critic_model, device)
        smallval_refs = load_task700_refs('smallval', args.teacher_task_id)
        smallval_planner = json.load(open(args.smallval_planner_summary_json, 'r', encoding='utf-8'))
        smallval_summary = rollout_variant(
            target_payload=smallval_payload,
            pred_tables=smallval_pred,
            sigma_tables=smallval_sigma,
            model=artifacts.model.to(device),
            feat_mean=np.asarray(artifacts.feature_mean, dtype=np.float32),
            feat_std=np.asarray(artifacts.feature_std, dtype=np.float32),
            variant_cfg=cfg,
            refs=smallval_refs,
            split_name='smallval',
            teacher_task_id=args.teacher_task_id,
            evaluator_job_id=args.evaluator_job_id,
            output_root=os.path.join(args.eval_root, 'smallval_artifacts'),
            planner_best_seld=float(smallval_planner['best_planner']['induced_seld']),
        )
        save_json_md(os.path.join(args.eval_root, 'smallval'), smallval_summary)
        result['smallval_summary'] = smallval_summary
    with open(args.summary_json, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2)
    with open(args.summary_md, 'w', encoding='utf-8') as f:
        f.write(f'# {args.variant}\n\n')
        f.write(f'- smoke_seld: `{result["smoke_summary"]["induced_seld"]["SELD"]:.6f}`\n')
        if 'smallval_summary' in result:
            f.write(f'- smallval_seld: `{result["smallval_summary"]["induced_seld"]["SELD"]:.6f}`\n')
    print(json.dumps(result, indent=2))


def cmd_package(args):
    configs = variant_configs()
    smoke_rows = []
    smallval_rows = []
    delta_rows = []
    kl_rows = []
    agreement_rows = []
    file_rows = []
    variant_summaries = []
    for variant in args.variants.split(','):
        variant = variant.strip()
        if not variant:
            continue
        summary_path = os.path.join(args.distill_root, variant, 'summary.json')
        if not os.path.isfile(summary_path):
            continue
        data = json.load(open(summary_path, 'r', encoding='utf-8'))
        variant_summaries.append(data)
        smoke = data['smoke_summary']
        smoke_rows.append({
            'variant': variant,
            'induced_seld': float(smoke['induced_seld']['SELD']),
            'hold_ratio': float(smoke['imitation_metrics']['hold_ratio']),
            'switch_rate': float(smoke['imitation_metrics']['switch_rate']),
            'final_absolute_yaw_mae': float(smoke['imitation_metrics']['final_absolute_yaw_sequence_mae']),
            'override_rate': float(smoke['override_rate']),
            'gap_to_task640v2': smoke['comparison_gaps'].get('gap_to_task640v2_SELD'),
            'gap_to_lag_prev_teacher': smoke['comparison_gaps'].get('gap_to_lag_prev_teacher_SELD'),
            'gap_to_task700_best_planner': float(smoke['gap_to_task700_best_planner']),
            'planner_recovery_ratio': float(smoke['planner_recovery_ratio']),
            'delta_norm_mean': float(smoke['delta_norm_stats']['mean']),
            'kl_mean': float(smoke['kl_stats']['mean']),
            'planner_agreement_rate': float(smoke['planner_agreement_rate']),
            'critic_high_adv_hit_rate': float(smoke['critic_high_adv_hit_rate']),
        })
        delta_rows.extend(smoke['delta_rows'])
        kl_rows.extend(smoke['kl_rows'])
        agreement_rows.extend(smoke['agreement_rows'])
        file_rows.extend(smoke['file_rows'])
        if 'smallval_summary' in data:
            sv = data['smallval_summary']
            smallval_rows.append({
                'variant': variant,
                'induced_seld': float(sv['induced_seld']['SELD']),
                'hold_ratio': float(sv['imitation_metrics']['hold_ratio']),
                'switch_rate': float(sv['imitation_metrics']['switch_rate']),
                'final_absolute_yaw_mae': float(sv['imitation_metrics']['final_absolute_yaw_sequence_mae']),
                'override_rate': float(sv['override_rate']),
                'gap_to_task640v2': sv['comparison_gaps'].get('gap_to_task640v2_SELD'),
                'gap_to_lag_prev_teacher': sv['comparison_gaps'].get('gap_to_lag_prev_teacher_SELD'),
                'gap_to_task700_best_planner': float(sv['gap_to_task700_best_planner']),
                'planner_recovery_ratio': float(sv['planner_recovery_ratio']),
                'delta_norm_mean': float(sv['delta_norm_stats']['mean']),
                'kl_mean': float(sv['kl_stats']['mean']),
                'planner_agreement_rate': float(sv['planner_agreement_rate']),
                'critic_high_adv_hit_rate': float(sv['critic_high_adv_hit_rate']),
            })
            delta_rows.extend(sv['delta_rows'])
            kl_rows.extend(sv['kl_rows'])
            agreement_rows.extend(sv['agreement_rows'])
            file_rows.extend(sv['file_rows'])
    ensure_dir(args.output_root)
    with open(os.path.join(args.output_root, 'comparison.csv'), 'w', newline='', encoding='utf-8') as f:
        rows = []
        for row in smoke_rows:
            rows.append({'split': 'smoke', **row})
        for row in smallval_rows:
            rows.append({'split': 'smallval', **row})
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ['split', 'variant'])
        writer.writeheader()
        writer.writerows(rows)
    for name, rows in [('delta_stats.csv', delta_rows), ('kl_stats.csv', kl_rows), ('planner_agreement.csv', agreement_rows), ('file_level_leaderboard.csv', file_rows)]:
        with open(os.path.join(args.output_root, name), 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ['variant'])
            writer.writeheader()
            writer.writerows(rows)
    smoke_best = min(smoke_rows, key=lambda r: r['induced_seld']) if smoke_rows else None
    smallval_best = min(smallval_rows, key=lambda r: r['induced_seld']) if smallval_rows else None
    success = bool(smoke_best and smallval_best and smoke_best['gap_to_task640v2'] is not None and smallval_best['gap_to_task640v2'] is not None and float(smoke_best['gap_to_task640v2']) < 0.0 and float(smallval_best['gap_to_task640v2']) <= 0.0 and float(smallval_best['gap_to_lag_prev_teacher']) < 0.0)
    verdict = 'success' if success else 'actor-side conservative distillation line should be stopped'
    package = {
        'task': 'task701',
        'purpose': 'conservative base-logit delta distillation on top of task700 planner/critic headroom',
        'what_changed_vs_task700': 'new actor is not trained from scratch; only bounded delta logits are learned on top of fixed base prior',
        'distillation_target_definition': {
            'delta_soft_small': 'planner best action soft target + retained base mass',
            'delta_adv_small': 'critic-advantage-weighted delta with strong KL, small clip',
            'delta_adv_medium': 'critic-advantage-weighted delta with moderate KL, wider clip',
        },
        'constraints': {
            'delta_norm_penalty': 'enabled strongly for all variants',
            'kl_to_base': 'enabled strongly for all variants',
            'delta_clip': {name: float(cfg['delta_clip']) for name, cfg in configs.items() if any(row['variant'] == name for row in smoke_rows)},
            'kl_weight': {name: float(cfg['kl_weight']) for name, cfg in configs.items() if any(row['variant'] == name for row in smoke_rows)},
            'delta_weight': {name: float(cfg['delta_weight']) for name, cfg in configs.items() if any(row['variant'] == name for row in smoke_rows)},
            'beta': {name: float(cfg['beta']) for name, cfg in configs.items() if any(row['variant'] == name for row in smoke_rows)},
        },
        'smoke_rows': smoke_rows,
        'smallval_rows': smallval_rows,
        'best_smoke_variant': smoke_best['variant'] if smoke_best else None,
        'best_smallval_variant': smallval_best['variant'] if smallval_best else None,
        'verdict': verdict,
        'success': success,
        'recommended_next_step': 'stop actor/correction/RL line and keep task640v2_both mainline' if not success else 'conservative actor distillation may be worth one more round',
    }
    with open(os.path.join(args.output_root, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(package, f, indent=2)
    with open(os.path.join(args.output_root, 'summary.md'), 'w', encoding='utf-8') as f:
        f.write('# Task701 Package\n\n')
        f.write(f'- verdict: `{verdict}`\n')
        f.write(f'- best_smoke_variant: `{package["best_smoke_variant"]}`\n')
        f.write(f'- best_smallval_variant: `{package["best_smallval_variant"]}`\n')
        if smoke_best:
            f.write(f'- best_smoke_seld: `{smoke_best["induced_seld"]:.6f}`\n')
        if smallval_best:
            f.write(f'- best_smallval_seld: `{smallval_best["induced_seld"]:.6f}`\n')
        f.write(f'- recommended_next_step: `{package["recommended_next_step"]}`\n')
    print(json.dumps(package, indent=2))


def build_parser():
    parser = argparse.ArgumentParser(description='Task701 conservative actor-side distillation')
    sub = parser.add_subparsers(dest='command', required=True)

    train_eval = sub.add_parser('train-eval')
    train_eval.add_argument('--teacher-task-id', default='612')
    train_eval.add_argument('--variant', required=True, choices=sorted(variant_configs().keys()))
    train_eval.add_argument('--device', default='auto')
    train_eval.add_argument('--hidden-dim', type=int, default=128)
    train_eval.add_argument('--batch-size', type=int, default=256)
    train_eval.add_argument('--max-epochs', type=int, default=6)
    train_eval.add_argument('--lr', type=float, default=1e-3)
    train_eval.add_argument('--weight-decay', type=float, default=1e-4)
    train_eval.add_argument('--evaluator-job-id', default='oracle612')
    train_eval.add_argument('--smoke-target-path', required=True)
    train_eval.add_argument('--smallval-target-path', default='')
    train_eval.add_argument('--critic-checkpoint', required=True)
    train_eval.add_argument('--smoke-planner-summary-json', required=True)
    train_eval.add_argument('--smallval-planner-summary-json', default='')
    train_eval.add_argument('--checkpoint-path', required=True)
    train_eval.add_argument('--eval-root', required=True)
    train_eval.add_argument('--summary-json', required=True)
    train_eval.add_argument('--summary-md', required=True)
    train_eval.set_defaults(func=cmd_train_eval)

    package = sub.add_parser('package')
    package.add_argument('--output-root', required=True)
    package.add_argument('--distill-root', required=True)
    package.add_argument('--variants', required=True)
    package.set_defaults(func=cmd_package)
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
