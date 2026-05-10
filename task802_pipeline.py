import argparse
import csv
import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from time import gmtime, strftime

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

import parameters
import cls_data_generator
import cls_feature_class
import SELD_evaluation_metrics
import seldnet_model
import train_seldnet
from ati_infer import _output_to_dict
from build_task63_dataset import Task635LocalEvaluator, pick_device
from cls_compute_seld_results import ComputeSELDResults
from eval_task63_policy import find_teacher_seld, infer_splits_from_file_ids, normalize_file_id
from task63_policy import sanitize_tag

EPS = 1e-8
DEFAULT_DELTA_ACTIONS_DEG = (-15.0, 0.0, 15.0)


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def set_seed(seed):
    seed = int(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def softmax_np(x):
    x = np.asarray(x, dtype=np.float32)
    x = x - float(np.max(x))
    e = np.exp(x)
    return e / np.clip(np.sum(e), EPS, None)


def wrap_angle_rad(x):
    return float(((float(x) + math.pi) % (2.0 * math.pi)) - math.pi)


def clip_angle_rad_to_range(x, lo_deg=-90.0, hi_deg=90.0):
    lo = math.radians(float(lo_deg))
    hi = math.radians(float(hi_deg))
    return float(np.clip(float(x), lo, hi))


def angular_distance_rad(a, b):
    return abs(wrap_angle_rad(float(a) - float(b)))


def yaw_deg_to_bin(yaw_deg, bin_step_deg, nb_bins):
    yaw_deg = float(((float(yaw_deg) + 180.0) % 360.0) - 180.0)
    yaw_bin = int(np.floor((yaw_deg + 180.0) / max(float(bin_step_deg), EPS)))
    return min(max(yaw_bin, 0), int(nb_bins) - 1)


def default_paths(run_mode='smoke', teacher_task_id='612'):
    run_mode = str(run_mode or 'smoke')
    base = {
        'smoke': {
            'simulator_path': f'results_l2/task650_simulator/task650_smoke_t{teacher_task_id}/simulator.pt',
            'task640v2_ref': 'policy_eval/task640v2_both_both_smoke_t612_reval/summary.json',
            'task702_ref': 'policy_eval/task702_cls_h1_h256_selectorA/smoke/summary.json',
            'task801_ref': 'policy_eval/task801_rlonly_task801_smoke_t612/summary.json',
            'subset_name': 'smoke',
        },
        'smallval': {
            'simulator_path': f'results_l2/task650_simulator/task650_smallval_t{teacher_task_id}/simulator.pt',
            'task640v2_ref': 'policy_eval/task640v2_both_full_t612_20260328_193846_smallval8/summary.json',
            'task702_ref': 'policy_eval/task702_cls_h1_h256_selectorA/smallval/summary.json',
            'task801_ref': 'policy_eval/task801_rlonly_task801_smoke_t612/summary.json',
            'subset_name': 'smallval8',
        },
    }
    return base['smallval' if run_mode == 'smallval' else 'smoke']


def parse_initial_yaw_choices_deg(text):
    return tuple(float(x) for x in str(text).split(','))


def normalize_initial_yaw_deg(yaw_deg):
    return float(round(float(yaw_deg), 6))


def deterministic_initial_yaw_deg(file_id, start_seg, seed, initial_yaw_choices_deg, split_name='eval'):
    choices = tuple(float(x) for x in initial_yaw_choices_deg)
    if not choices:
        return 0.0
    key = f'{seed}:{split_name}:{file_id}:{int(start_seg)}'
    idx = int(hashlib.md5(key.encode('utf-8')).hexdigest()[:8], 16) % len(choices)
    return normalize_initial_yaw_deg(choices[idx])


def iter_file_chunks(nseg, chunk_segments):
    start = 0
    step = max(1, int(chunk_segments))
    while start < int(nseg):
        end = min(int(nseg), start + step)
        yield start, end, np.arange(start, end, dtype=np.int64)
        start = end


def init_breakdown_record(action_dim):
    return {
        'episode_count': 0,
        'reward_sum': 0.0,
        'policy_seld_sum': 0.0,
        'baseline_seld_sum': 0.0,
        'action_histogram': np.zeros((int(action_dim),), dtype=np.int64),
    }


def finalize_initial_yaw_breakdown(raw_breakdown):
    out = {}
    for key, rec in raw_breakdown.items():
        count = max(int(rec['episode_count']), 1)
        out[str(key)] = {
            'episode_count': int(rec['episode_count']),
            'mean_reward': float(rec['reward_sum'] / count),
            'mean_policy_seld': float(rec['policy_seld_sum'] / count),
            'mean_baseline_seld': float(rec['baseline_seld_sum'] / count),
            'action_histogram': np.asarray(rec['action_histogram'], dtype=np.int64).astype(int).tolist(),
            'action_entropy': histogram_entropy(rec['action_histogram']),
        }
    return out


@dataclass
class EpisodeSpec:
    split: str
    file_id: str
    start_seg: int
    end_seg: int
    seg_indices: np.ndarray


class ChunkSeldReward:
    def __init__(self, teacher_task_id='612', evaluator_job_id='oracle612', device='auto'):
        self.teacher_task_id = str(teacher_task_id)
        self.params = parameters.get_params(self.teacher_task_id)
        self.device = pick_device(device)
        self.feature_cls = cls_feature_class.FeatureClass(self.params, is_eval=False)
        self.local_evaluator = Task635LocalEvaluator(self.feature_cls, teacher_task_id=self.teacher_task_id, evaluator_job_id=evaluator_job_id, device_arg=str(self.device))
        self.feat_per_label = int(self.local_evaluator.feat_frames_per_label)
        self.audio_by_file = {file_id: wav_path for file_id, wav_path in self.feature_cls._iter_audio_files()}
        self.spec_cache = {}
        self.desc_cache = {}
        self.metric_kwargs = {
            'nb_classes': self.feature_cls.get_nb_classes(),
            'doa_threshold': self.params['lad_doa_thresh'],
            'dist_threshold': self.params.get('lad_dist_thresh', float('inf')),
            'reldist_threshold': self.params.get('lad_reldist_thresh', float('inf')),
            # Chunk reward uses the evaluator's angular/event quality only.
            # The frozen task612 evaluator does not emit distance predictions in this path,
            # so distance-aware SELD must stay disabled here.
            'eval_dist': False,
            'average': self.params.get('average', 'macro'),
        }

    def _load_file_assets(self, file_id):
        if file_id not in self.spec_cache:
            wav_path = self.audio_by_file[file_id]
            self.spec_cache[file_id] = self.feature_cls._get_spectrogram_for_file(wav_path)
            self.desc_cache[file_id] = self.feature_cls._load_gt_desc_cartesian_for_file(file_id)
        return self.spec_cache[file_id], self.desc_cache[file_id]

    def _build_chunk_desc(self, desc_file, start_label_frame, nb_label_frames):
        out = {}
        end_label = int(start_label_frame) + int(nb_label_frames)
        for frame_idx, events in desc_file.items():
            if int(frame_idx) < int(start_label_frame) or int(frame_idx) >= end_label:
                continue
            rel = int(frame_idx) - int(start_label_frame)
            out[rel] = [list(ev) for ev in events]
        return out

    def _apply_schedule_to_chunk(self, spec_full, start_label_frame, duration_frames_arr, yaw_schedule_rad):
        total_label_frames = int(np.sum(duration_frames_arr))
        feat_start = int(start_label_frame) * self.feat_per_label
        feat_end = feat_start + int(total_label_frames) * self.feat_per_label
        chunk_spec = np.array(spec_full[feat_start:feat_end], copy=True)
        rel_label = 0
        for duration_frames, yaw_rad in zip(duration_frames_arr, yaw_schedule_rad):
            seg_feat_start = rel_label * self.feat_per_label
            seg_feat_end = (rel_label + int(duration_frames)) * self.feat_per_label
            chunk_spec[seg_feat_start:seg_feat_end, :, 1:4] = self.feature_cls._rotate_xyz_by_yaw(
                chunk_spec[seg_feat_start:seg_feat_end, :, 1:4], float(yaw_rad)
            )
            rel_label += int(duration_frames)
        return chunk_spec, total_label_frames

    def _predict_output_dict(self, chunk_spec):
        mel = self.feature_cls._get_mel_spectrogram(chunk_spec)
        iv = self.feature_cls._get_foa_intensity_vectors(chunk_spec)
        feat = np.concatenate((mel, iv), axis=-1).astype(np.float32, copy=False)
        feat = self.local_evaluator.scaler.transform(feat).astype(np.float32, copy=False)
        feat = feat.reshape((feat.shape[0], 7, self.feature_cls.get_nb_mel_bins()))
        feat = np.transpose(feat[np.newaxis, ...], (0, 2, 1, 3)).astype(np.float32, copy=False)
        feat_tensor = torch.from_numpy(feat).to(self.device).float()
        with torch.no_grad():
            output = self.local_evaluator.model(feat_tensor)
        return _output_to_dict(output.detach().cpu().numpy(), self.params)

    def _compute_seld(self, pred_dict, gt_desc, nb_label_frames):
        pred_labels = self.feature_cls.organize_labels(pred_dict, int(nb_label_frames))
        gt_labels = self.feature_cls.organize_labels(gt_desc, int(nb_label_frames))
        metric = SELD_evaluation_metrics.SELDMetrics(**self.metric_kwargs)
        metric.update_seld_scores(pred_labels, gt_labels, eval_dist=self.metric_kwargs['eval_dist'])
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

    def evaluate_episode(self, file_id, seg_start, duration_frames_arr, yaw_schedule_rad):
        spec_full, desc_file = self._load_file_assets(file_id)
        start_label_frame = int(seg_start)
        chunk_spec, nb_label_frames = self._apply_schedule_to_chunk(spec_full, start_label_frame, duration_frames_arr, yaw_schedule_rad)
        pred_dict = self._predict_output_dict(chunk_spec)
        gt_desc = self._build_chunk_desc(desc_file, start_label_frame, nb_label_frames)
        return self._compute_seld(pred_dict, gt_desc, nb_label_frames)


class RLPolicy(nn.Module):
    def __init__(self, input_dim, action_dim, hidden_dim=128, zero_init_last=True):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )
        if zero_init_last:
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.net(x)


def load_simulator(simulator_path):
    return torch.load(simulator_path, map_location='cpu', weights_only=False)


def build_episodes(sim_payload, split_name='train', chunk_segments=2, chunk_stride=None):
    file_ids = list(sim_payload.get(f'{split_name}_file_ids', []))
    episodes = []
    stride = int(chunk_stride) if chunk_stride is not None else int(chunk_segments)
    for file_id in file_ids:
        file_payload = sim_payload['files'][file_id]
        nseg = int(np.asarray(file_payload['segment_idx']).shape[0])
        for start in range(0, max(0, nseg - chunk_segments + 1), max(1, stride)):
            end = start + int(chunk_segments)
            episodes.append(EpisodeSpec(split=split_name, file_id=file_id, start_seg=start, end_seg=end, seg_indices=np.arange(start, end, dtype=np.int64)))
    return episodes


def nearest_prev_idx(prev_yaw_candidates_rad, yaw_rad):
    cand = np.asarray(prev_yaw_candidates_rad, dtype=np.float32)
    diffs = np.asarray([angular_distance_rad(float(v), float(yaw_rad)) for v in cand], dtype=np.float32)
    return int(np.argmin(diffs))


def build_state_vector(file_payload, seg_idx, current_yaw_rad, prev_delta_action_idx, delta_actions_deg):
    prev_idx = nearest_prev_idx(file_payload['task640_prev_yaw_rad'], current_yaw_rad)
    context = np.asarray(file_payload['context_table'][seg_idx, prev_idx], dtype=np.float32)
    score = np.asarray(file_payload['score_table'][seg_idx, prev_idx], dtype=np.float32)
    prob = softmax_np(score)
    quant_yaw = float(file_payload['task640_prev_yaw_rad'][prev_idx])
    extras = np.asarray([
        math.sin(float(current_yaw_rad)),
        math.cos(float(current_yaw_rad)),
        math.sin(float(quant_yaw)),
        math.cos(float(quant_yaw)),
        angular_distance_rad(current_yaw_rad, quant_yaw) / math.pi,
    ], dtype=np.float32)
    prev_onehot = np.zeros((len(delta_actions_deg),), dtype=np.float32)
    prev_onehot[int(prev_delta_action_idx)] = 1.0
    return np.concatenate([context, score, prob, extras, prev_onehot], axis=0).astype(np.float32), prev_idx


def heuristic_delta_from_context(file_payload, seg_idx, prev_idx, delta_actions_deg):
    context = np.asarray(file_payload['context_table'][seg_idx, prev_idx], dtype=np.float32)
    # task650 context base starts with 16 obs; last two obs are dom_doa_sin/cos.
    dom_sin = float(context[14]) if context.shape[0] > 15 else 0.0
    dom_cos = float(context[15]) if context.shape[0] > 15 else 1.0
    target_deg = math.degrees(math.atan2(dom_sin, dom_cos))
    clipped = float(np.clip(target_deg, -30.0, 30.0))
    idx = int(np.argmin(np.abs(np.asarray(delta_actions_deg, dtype=np.float32) - clipped)))
    return idx


def rollout_stats_from_action_ids(action_ids, yaw_schedule_rad, delta_actions_deg):
    action_ids = np.asarray(action_ids, dtype=np.int64)
    yaw_schedule_rad = np.asarray(yaw_schedule_rad, dtype=np.float32)
    zero_idx = int(np.argmin(np.abs(np.asarray(delta_actions_deg, dtype=np.float32))))
    hist = np.bincount(action_ids, minlength=len(delta_actions_deg)) if action_ids.size else np.zeros((len(delta_actions_deg),), dtype=np.int64)
    hold_ratio = float(np.mean(action_ids == zero_idx)) if action_ids.size else 0.0
    override_rate = float(np.mean(action_ids != zero_idx)) if action_ids.size else 0.0
    switch_rate = float(np.mean(action_ids[1:] != action_ids[:-1])) if action_ids.size > 1 else 0.0
    avg_yaw_change_deg = float(np.rad2deg(np.mean(np.abs(np.diff(yaw_schedule_rad))))) if yaw_schedule_rad.size > 1 else 0.0
    return {
        'action_histogram': hist.astype(int).tolist(),
        'hold_ratio': hold_ratio,
        'override_rate': override_rate,
        'switch_rate': switch_rate,
        'avg_yaw_change_deg': avg_yaw_change_deg,
    }


def histogram_entropy(hist):
    hist = np.asarray(hist, dtype=np.float64)
    total = float(hist.sum())
    if total <= 0.0:
        return 0.0
    probs = hist / total
    probs = probs[probs > 0.0]
    if probs.size == 0:
        return 0.0
    return float(-(probs * np.log(probs)).sum())


def rollout_episode(policy, file_payload, episode, delta_actions_deg, deterministic=False, device='cpu', sample_temperature=1.0, initial_yaw_deg=0.0):
    current_yaw = math.radians(float(initial_yaw_deg))
    prev_action_idx = int(np.argmin(np.abs(np.asarray(delta_actions_deg, dtype=np.float32))))
    log_probs = []
    entropies = []
    action_ids = []
    yaw_schedule = []
    duration_frames_arr = []
    for seg_idx in episode.seg_indices.tolist():
        state_np, prev_idx = build_state_vector(file_payload, seg_idx, current_yaw, prev_action_idx, delta_actions_deg)
        state = torch.from_numpy(state_np).unsqueeze(0).to(device)
        logits = policy(state)
        sample_logits = logits / max(float(sample_temperature), EPS)
        dist = torch.distributions.Categorical(logits=sample_logits)
        action = torch.argmax(logits, dim=-1) if deterministic else dist.sample()
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        delta_deg = float(delta_actions_deg[int(action.item())])
        current_yaw = clip_angle_rad_to_range(current_yaw + math.radians(delta_deg), -90.0, 90.0)
        log_probs.append(log_prob)
        entropies.append(entropy)
        action_ids.append(int(action.item()))
        yaw_schedule.append(float(current_yaw))
        duration_frames_arr.append(int(file_payload['duration_frames'][seg_idx]))
        prev_action_idx = int(action.item())
    return {
        'log_probs': log_probs,
        'entropies': entropies,
        'action_ids': action_ids,
        'yaw_schedule': np.asarray(yaw_schedule, dtype=np.float32),
        'duration_frames_arr': np.asarray(duration_frames_arr, dtype=np.int64),
        'initial_yaw_deg': float(initial_yaw_deg),
    }


def no_control_schedule(file_payload, episode, initial_yaw_deg=0.0):
    duration_frames_arr = np.asarray(file_payload['duration_frames'][episode.start_seg:episode.end_seg], dtype=np.int64)
    yaw_schedule = np.full((duration_frames_arr.shape[0],), math.radians(float(initial_yaw_deg)), dtype=np.float32)
    return yaw_schedule, duration_frames_arr


def precompute_baselines(sim_payload, episodes_by_split, reward_env, initial_yaw_choices_deg):
    cache = {}
    for split_name, episodes in episodes_by_split.items():
        for ep in episodes:
            file_payload = sim_payload['files'][ep.file_id]
            chunk_start = int(file_payload['start_label_frame'][ep.start_seg])
            for initial_yaw_deg in tuple(float(x) for x in initial_yaw_choices_deg):
                init_key = normalize_initial_yaw_deg(initial_yaw_deg)
                key = (split_name, ep.file_id, int(ep.start_seg), int(ep.end_seg), init_key)
                yaw_zero, duration_arr = no_control_schedule(file_payload, ep, initial_yaw_deg=init_key)
                zero_metrics = reward_env.evaluate_episode(ep.file_id, chunk_start, duration_arr, yaw_zero)
                cache[key] = {
                    'no_control': zero_metrics,
                }
    return cache


def train_reinforce(args):
    set_seed(args.seed)
    delta_actions_deg = tuple(float(x) for x in str(args.delta_actions_deg).split(','))
    initial_yaw_choices_deg = parse_initial_yaw_choices_deg(args.initial_yaw_choices_deg)
    sim_payload = load_simulator(args.simulator_path)
    reward_env = ChunkSeldReward(teacher_task_id=args.teacher_task_id, evaluator_job_id=args.evaluator_job_id, device=args.device)
    train_eps = build_episodes(sim_payload, 'train', args.chunk_segments, args.chunk_stride)
    val_eps = build_episodes(sim_payload, 'val', args.chunk_segments, args.chunk_stride)
    episodes_by_split = {'train': train_eps, 'val': val_eps}
    baseline_cache = precompute_baselines(sim_payload, episodes_by_split, reward_env, initial_yaw_choices_deg)

    sample_file = sim_payload['files'][train_eps[0].file_id]
    sample_state, _ = build_state_vector(sample_file, int(train_eps[0].start_seg), 0.0, int(np.argmin(np.abs(np.asarray(delta_actions_deg)))), delta_actions_deg)
    input_dim = int(sample_state.shape[0])
    device = pick_device(args.device)
    policy = RLPolicy(input_dim=input_dim, action_dim=len(delta_actions_deg), hidden_dim=args.hidden_dim).to(device)
    optimizer = optim.Adam(policy.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    train_rng = np.random.default_rng(int(args.seed))

    train_rows = []
    best_val = -1e9
    for epoch in range(args.max_epochs):
        policy.train()
        episode_buffers = []
        sample_reward_vals = []
        greedy_reward_vals = []
        advantage_vals = []
        entropy_vals = []
        hist = np.zeros((len(delta_actions_deg),), dtype=np.int64)
        init_hist = {str(normalize_initial_yaw_deg(v)): 0 for v in initial_yaw_choices_deg}
        for ep in train_eps:
            file_payload = sim_payload['files'][ep.file_id]
            initial_yaw_deg = normalize_initial_yaw_deg(train_rng.choice(np.asarray(initial_yaw_choices_deg, dtype=np.float32)))
            sample_roll = rollout_episode(
                policy, file_payload, ep, delta_actions_deg,
                deterministic=False, device=device, sample_temperature=args.sample_temperature, initial_yaw_deg=initial_yaw_deg
            )
            greedy_roll = rollout_episode(
                policy, file_payload, ep, delta_actions_deg,
                deterministic=True, device=device, sample_temperature=1.0, initial_yaw_deg=initial_yaw_deg
            )
            chunk_start = int(file_payload['start_label_frame'][ep.start_seg])
            sample_metrics = reward_env.evaluate_episode(ep.file_id, chunk_start, sample_roll['duration_frames_arr'], sample_roll['yaw_schedule'])
            greedy_metrics = reward_env.evaluate_episode(ep.file_id, chunk_start, greedy_roll['duration_frames_arr'], greedy_roll['yaw_schedule'])
            base = baseline_cache[(ep.split, ep.file_id, int(ep.start_seg), int(ep.end_seg), initial_yaw_deg)]['no_control']
            sample_reward = float(base['SELD'] - sample_metrics['SELD'])
            greedy_reward = float(base['SELD'] - greedy_metrics['SELD'])
            raw_advantage = float(sample_reward - greedy_reward)
            log_prob_sum = torch.stack(sample_roll['log_probs']).sum()
            entropy_mean = torch.stack(sample_roll['entropies']).mean()
            sample_stats = rollout_stats_from_action_ids(sample_roll['action_ids'], sample_roll['yaw_schedule'], delta_actions_deg)
            hist += np.asarray(sample_stats['action_histogram'], dtype=np.int64)
            init_hist[str(initial_yaw_deg)] = int(init_hist.get(str(initial_yaw_deg), 0) + 1)
            sample_reward_vals.append(sample_reward)
            greedy_reward_vals.append(greedy_reward)
            advantage_vals.append(raw_advantage)
            entropy_vals.append(float(entropy_mean.item()))
            episode_buffers.append({
                'log_prob_sum': log_prob_sum,
                'entropy_mean': entropy_mean,
                'raw_advantage': raw_advantage,
            })

        adv_np = np.asarray(advantage_vals, dtype=np.float32)
        adv_mean = float(np.mean(adv_np)) if adv_np.size else 0.0
        adv_std = float(np.std(adv_np)) if adv_np.size else 0.0
        norm_adv = (adv_np - adv_mean) / max(adv_std, 1e-6) if adv_np.size else np.zeros((0,), dtype=np.float32)
        losses = []
        for idx, buf in enumerate(episode_buffers):
            adv = float(norm_adv[idx]) if idx < len(norm_adv) else 0.0
            losses.append(-(buf['log_prob_sum'] * torch.tensor(adv, dtype=torch.float32, device=device)) - float(args.entropy_coef) * buf['entropy_mean'])
        total_loss = torch.stack(losses).mean() if losses else torch.tensor(0.0, dtype=torch.float32, device=device)
        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), float(args.grad_clip))
        optimizer.step()

        val_summary = evaluate_chunk_policy(
            policy, sim_payload, val_eps, reward_env, baseline_cache, delta_actions_deg,
            initial_yaw_choices_deg, seed=args.seed, device=device
        )
        row = {
            'epoch': int(epoch),
            'train_loss': float(total_loss.item()),
            'train_sample_reward': float(np.mean(sample_reward_vals)) if sample_reward_vals else 0.0,
            'train_greedy_reward': float(np.mean(greedy_reward_vals)) if greedy_reward_vals else 0.0,
            'train_advantage_mean': adv_mean,
            'train_advantage_std': adv_std,
            'train_entropy': float(np.mean(entropy_vals)) if entropy_vals else 0.0,
            'train_action_histogram': hist.astype(int).tolist(),
            'train_initial_yaw_hist': init_hist,
            'val_reward': float(val_summary['mean_reward']),
            'val_policy_seld': float(val_summary['mean_policy_seld']),
            'val_no_control_seld': float(val_summary['mean_no_control_seld']),
            'val_hold_ratio': float(val_summary['hold_ratio']),
            'val_action_entropy': float(val_summary['action_entropy']),
        }
        train_rows.append(row)
        if float(val_summary['mean_reward']) > best_val:
            best_val = float(val_summary['mean_reward'])
            ckpt = {
                'state_dict': policy.state_dict(),
                'input_dim': input_dim,
                'hidden_dim': int(args.hidden_dim),
                'delta_actions_deg': list(delta_actions_deg),
                'teacher_task_id': str(args.teacher_task_id),
                'simulator_path': args.simulator_path,
                'chunk_segments': int(args.chunk_segments),
                'chunk_stride': int(args.chunk_stride),
                'reward_config': {
                    'main_reward': 'random_init_delta0_chunk_SELD - policy_chunk_SELD',
                    'entropy_coef': float(args.entropy_coef),
                    'sample_temperature': float(args.sample_temperature),
                },
                'initial_yaw_choices_deg': list(initial_yaw_choices_deg),
                'best_val_reward': best_val,
            }
            ensure_dir(os.path.dirname(args.checkpoint_path))
            torch.save(ckpt, args.checkpoint_path)

    ensure_dir(os.path.dirname(args.summary_json))
    summary = {
        'task': 'task802',
        'branch_type': 'rl_only_initial_yaw_randomization_sanity',
        'teacher_task_id': str(args.teacher_task_id),
        'simulator_path': args.simulator_path,
        'chunk_segments': int(args.chunk_segments),
        'chunk_stride': int(args.chunk_stride),
        'delta_actions_deg': list(delta_actions_deg),
        'initial_yaw_choices_deg': list(initial_yaw_choices_deg),
        'train_episode_count': int(len(train_eps)),
        'val_episode_count': int(len(val_eps)),
        'train_file_ids': list(sim_payload.get('train_file_ids', [])),
        'val_file_ids': list(sim_payload.get('val_file_ids', [])),
        'reward_definition': {
            'main_reward': 'random_init_delta0_chunk_SELD - policy_chunk_SELD',
            'shaping_reward': 'none',
        },
        'algorithm': 'self_critical_reinforce',
        'training_rows': train_rows,
        'best_val_reward': float(best_val),
        'checkpoint_path': args.checkpoint_path,
        'val_baseline_preview': evaluate_chunk_policy(policy, sim_payload, val_eps, reward_env, baseline_cache, delta_actions_deg, initial_yaw_choices_deg, seed=args.seed, device=device),
    }
    with open(args.summary_json, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    with open(args.summary_md, 'w', encoding='utf-8') as f:
        f.write('# Task802 RL-only Initial-Yaw Randomization Sanity\n\n')
        f.write('- branch_type: `rl_only_initial_yaw_randomization_sanity`\n')
        f.write(f'- chunk_segments: `{int(args.chunk_segments)}`\n')
        f.write(f'- chunk_stride: `{int(args.chunk_stride)}`\n')
        f.write(f'- delta_actions_deg: `{list(delta_actions_deg)}`\n')
        f.write(f'- initial_yaw_choices_deg: `{list(initial_yaw_choices_deg)}`\n')
        f.write('- main_reward: `random_init_delta0_chunk_SELD - policy_chunk_SELD`\n')
        f.write(f'- best_val_reward: `{float(best_val):.6f}`\n')
    with open(args.train_csv, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(train_rows[0].keys()) if train_rows else ['epoch'])
        writer.writeheader()
        writer.writerows(train_rows)
    print(json.dumps({'checkpoint_path': args.checkpoint_path, 'best_val_reward': float(best_val), 'train_episode_count': len(train_eps), 'val_episode_count': len(val_eps)}, indent=2))


def evaluate_chunk_policy(policy, sim_payload, episodes, reward_env, baseline_cache, delta_actions_deg, initial_yaw_choices_deg, seed=7, device='cpu'):
    policy.eval()
    rewards = []
    policy_selds = []
    baseline_selds = []
    hist = np.zeros((len(delta_actions_deg),), dtype=np.int64)
    entropies = []
    hold_ratios = []
    override_rates = []
    switch_rates = []
    init_breakdown = {str(normalize_initial_yaw_deg(v)): init_breakdown_record(len(delta_actions_deg)) for v in initial_yaw_choices_deg}
    with torch.no_grad():
        for ep in episodes:
            file_payload = sim_payload['files'][ep.file_id]
            initial_yaw_deg = deterministic_initial_yaw_deg(ep.file_id, ep.start_seg, seed, initial_yaw_choices_deg, split_name=ep.split)
            roll = rollout_episode(policy, file_payload, ep, delta_actions_deg, deterministic=True, device=device, initial_yaw_deg=initial_yaw_deg)
            chunk_start = int(file_payload['start_label_frame'][ep.start_seg])
            metrics = reward_env.evaluate_episode(ep.file_id, chunk_start, roll['duration_frames_arr'], roll['yaw_schedule'])
            base = baseline_cache[(ep.split, ep.file_id, int(ep.start_seg), int(ep.end_seg), initial_yaw_deg)]['no_control']
            reward_main = float(base['SELD'] - metrics['SELD'])
            action_ids = np.asarray(roll['action_ids'], dtype=np.int64)
            stats = rollout_stats_from_action_ids(action_ids, roll['yaw_schedule'], delta_actions_deg)
            rewards.append(reward_main)
            policy_selds.append(float(metrics['SELD']))
            baseline_selds.append(float(base['SELD']))
            hold_ratios.append(float(stats['hold_ratio']))
            override_rates.append(float(stats['override_rate']))
            switch_rates.append(float(stats['switch_rate']))
            probs = softmax_np(policy(torch.from_numpy(build_state_vector(file_payload, int(ep.seg_indices[0]), math.radians(initial_yaw_deg), int(np.argmin(np.abs(np.asarray(delta_actions_deg)))), delta_actions_deg)[0]).unsqueeze(0).to(device)).cpu().numpy()[0])
            entropies.append(float(-(probs * np.log(np.clip(probs, EPS, None))).sum()))
            hist += np.asarray(stats['action_histogram'], dtype=np.int64)
            rec = init_breakdown[str(initial_yaw_deg)]
            rec['episode_count'] += 1
            rec['reward_sum'] += reward_main
            rec['policy_seld_sum'] += float(metrics['SELD'])
            rec['baseline_seld_sum'] += float(base['SELD'])
            rec['action_histogram'] += np.asarray(stats['action_histogram'], dtype=np.int64)
    hist_prob = hist.astype(np.float32) / max(float(hist.sum()), EPS)
    action_entropy = float(-(hist_prob * np.log(np.clip(hist_prob, EPS, None))).sum())
    return {
        'mean_reward': float(np.mean(rewards)) if rewards else 0.0,
        'mean_policy_seld': float(np.mean(policy_selds)) if policy_selds else 0.0,
        'mean_no_control_seld': float(np.mean(baseline_selds)) if baseline_selds else 0.0,
        'hold_ratio': float(np.mean(hold_ratios)) if hold_ratios else 0.0,
        'override_rate': float(np.mean(override_rates)) if override_rates else 0.0,
        'switch_rate': float(np.mean(switch_rates)) if switch_rates else 0.0,
        'action_histogram': hist.astype(int).tolist(),
        'action_entropy': action_entropy,
        'state_policy_entropy': float(np.mean(entropies)) if entropies else 0.0,
        'initial_yaw_breakdown': finalize_initial_yaw_breakdown(init_breakdown),
    }


def load_policy(checkpoint_path, device='cpu'):
    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    model = RLPolicy(ckpt['input_dim'], len(ckpt['delta_actions_deg']), ckpt['hidden_dim']).to(device)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    return ckpt, model


def write_rollout_csv(
    sim_payload,
    file_ids,
    policy,
    delta_actions_deg,
    rollout_dir,
    deterministic=True,
    device='cpu',
    chunk_segments=2,
    initial_yaw_choices_deg=(0.0,),
    seed=7,
    split_name='eval',
):
    ensure_dir(rollout_dir)
    meta = sim_payload['meta']
    overall_action_ids = []
    overall_yaw = []
    init_breakdown = {str(normalize_initial_yaw_deg(v)): init_breakdown_record(len(delta_actions_deg)) for v in initial_yaw_choices_deg}
    zero_idx = int(np.argmin(np.abs(np.asarray(delta_actions_deg, dtype=np.float32))))
    for file_id in file_ids:
        file_payload = sim_payload['files'][file_id]
        csv_path = os.path.join(rollout_dir, f'{file_id}.csv')
        with open(csv_path, 'w', encoding='utf-8', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['file_id','segment_idx','start_label_frame','start_time_s','duration_frames','yaw_rad','yaw_deg','yaw_bin','oracle_mode','oracle_update_frames','oracle_slew_deg_per_sec'])
            nseg = int(np.asarray(file_payload['segment_idx']).shape[0])
            for start_seg, end_seg, seg_indices in iter_file_chunks(nseg, chunk_segments):
                initial_yaw_deg = deterministic_initial_yaw_deg(file_id, start_seg, seed, initial_yaw_choices_deg, split_name=split_name)
                current_yaw = math.radians(initial_yaw_deg)
                prev_action_idx = zero_idx
                rec = init_breakdown[str(initial_yaw_deg)]
                rec['episode_count'] += 1
                for seg_idx in seg_indices.tolist():
                    state_np, _ = build_state_vector(file_payload, int(seg_idx), current_yaw, prev_action_idx, delta_actions_deg)
                    state = torch.from_numpy(state_np).unsqueeze(0).to(device)
                    with torch.no_grad():
                        logits = policy(state)
                    action_idx = int(torch.argmax(logits, dim=-1).item()) if deterministic else int(torch.distributions.Categorical(logits=logits).sample().item())
                    current_yaw = clip_angle_rad_to_range(current_yaw + math.radians(float(delta_actions_deg[action_idx])), -90.0, 90.0)
                    overall_action_ids.append(action_idx)
                    overall_yaw.append(float(current_yaw))
                    rec['action_histogram'][action_idx] += 1
                    writer.writerow([
                        file_id,
                        int(file_payload['segment_idx'][seg_idx]),
                        int(file_payload['start_label_frame'][seg_idx]),
                        f'{float(file_payload["start_time_s"][seg_idx]):.3f}',
                        int(file_payload['duration_frames'][seg_idx]),
                        f'{float(current_yaw):.6f}',
                        f'{float(math.degrees(current_yaw)):.3f}',
                        int(yaw_deg_to_bin(math.degrees(current_yaw), meta['bin_step_deg'], meta['nb_bins'])),
                        'policy',
                        int(meta['update_frames']),
                        0.0,
                    ])
                    prev_action_idx = action_idx
    stats = rollout_stats_from_action_ids(overall_action_ids, overall_yaw, delta_actions_deg)
    stats['initial_yaw_breakdown'] = finalize_initial_yaw_breakdown(init_breakdown)
    return stats


def write_fixed_rollout_csv(sim_payload, file_ids, rollout_dir, yaw_deg=0.0):
    ensure_dir(rollout_dir)
    meta = sim_payload['meta']
    yaw_rad = math.radians(float(yaw_deg))
    yaw_bin = int(yaw_deg_to_bin(yaw_deg, meta['bin_step_deg'], meta['nb_bins']))
    overall_action_ids = []
    overall_yaw = []
    zero_idx = int(np.argmin(np.abs(np.asarray(DEFAULT_DELTA_ACTIONS_DEG, dtype=np.float32))))
    for file_id in file_ids:
        file_payload = sim_payload['files'][file_id]
        csv_path = os.path.join(rollout_dir, f'{file_id}.csv')
        with open(csv_path, 'w', encoding='utf-8', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['file_id','segment_idx','start_label_frame','start_time_s','duration_frames','yaw_rad','yaw_deg','yaw_bin','oracle_mode','oracle_update_frames','oracle_slew_deg_per_sec'])
            for local_idx, seg_idx in enumerate(np.asarray(file_payload['segment_idx'], dtype=np.int64).tolist()):
                writer.writerow([
                    file_id,
                    int(seg_idx),
                    int(file_payload['start_label_frame'][local_idx]),
                    f'{float(file_payload["start_time_s"][local_idx]):.3f}',
                    int(file_payload['duration_frames'][local_idx]),
                    f'{float(yaw_rad):.6f}',
                    f'{float(yaw_deg):.3f}',
                    yaw_bin,
                    'fixed',
                    int(meta['update_frames']),
                    0.0,
                ])
                overall_action_ids.append(zero_idx)
                overall_yaw.append(float(yaw_rad))
    return rollout_stats_from_action_ids(overall_action_ids, overall_yaw, DEFAULT_DELTA_ACTIONS_DEG)


def read_ref_summary(path):
    if not path or not os.path.isfile(path):
        return None
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def extract_seld_scalar(summary_obj):
    if not summary_obj:
        return None
    if 'induced_seld' in summary_obj:
        val = summary_obj['induced_seld']
        if isinstance(val, dict):
            if 'SELD' in val:
                return float(val['SELD'])
            return None
        return float(val)
    if 'SELD' in summary_obj:
        return float(summary_obj['SELD'])
    return None


def extract_comparison_row(summary_obj, split_name):
    if not summary_obj:
        return None
    for row in summary_obj.get('comparison_rows', []):
        if str(row.get('split')) == str(split_name):
            return row
    return None


def evaluate_induced_seld_local(
    rollout_dir,
    evaluator_task_id,
    evaluator_job_id,
    device,
    subset_file_ids,
    subset_tag,
    oracle_suffix_tag,
    induced_output_dir,
    feat_label_root,
):
    evaluator_task_id = str(evaluator_task_id)
    evaluator_job_id = str(evaluator_job_id or f'oracle{evaluator_task_id}')
    eval_params = parameters.get_params(evaluator_task_id)
    reference_params = parameters.get_params(evaluator_task_id)
    reference_feat_cls = cls_feature_class.FeatureClass(reference_params, is_eval=False)
    eval_params['l2_enable'] = True
    eval_params['l2_mode'] = 'foa_external_yaw'
    eval_params['yaw_action_dir'] = rollout_dir
    eval_params['teacher_export_enable'] = False
    eval_params['oracle_suffix'] = sanitize_tag(oracle_suffix_tag or f'task802_{subset_tag}')
    eval_params['normalized_wts_file_override'] = reference_feat_cls.get_normalized_wts_file()
    eval_params['feat_label_dir'] = feat_label_root
    eval_params['dcase_output_dir'] = induced_output_dir
    if subset_file_ids:
        eval_params['allowed_file_ids'] = sorted({normalize_file_id(file_id) for file_id in subset_file_ids})

    feat_cls = cls_feature_class.FeatureClass(eval_params, is_eval=False)
    norm_dir = feat_cls.get_normalized_feat_dir()
    label_dir = feat_cls.get_label_dir()
    need_build = True
    if os.path.isdir(norm_dir) and any(name.endswith('.npy') for name in os.listdir(norm_dir)):
        if label_dir is not None and os.path.isdir(label_dir) and any(name.endswith('.npy') for name in os.listdir(label_dir)):
            need_build = False
    if need_build:
        feat_cls.extract_all_feature()
        feat_cls.preprocess_features()
        feat_cls.extract_all_labels()

    eval_splits = infer_splits_from_file_ids(subset_file_ids)
    if not eval_splits:
        eval_splits = [4]

    data_gen_test = cls_data_generator.DataGenerator(
        params=eval_params, split=eval_splits, shuffle=False, per_file=True
    )
    data_in, data_out = data_gen_test.get_data_sizes()
    evaluator_model = seldnet_model.SeldModel(data_in, data_out, eval_params).to(device)
    model_path = os.path.join(
        eval_params['model_dir'],
        '{}_{}_{}_split0_{}_{}_model.h5'.format(
            evaluator_task_id,
            evaluator_job_id,
            eval_params['mode'],
            'multiaccdoa' if eval_params['multi_accdoa'] else 'accdoa',
            eval_params['dataset'],
        )
    )
    evaluator_model.load_state_dict(torch.load(model_path, map_location='cpu'))
    criterion = seldnet_model.MSELoss_ADPIT() if eval_params['multi_accdoa'] else nn.MSELoss()

    cls_feature_class.delete_and_create_folder(induced_output_dir)
    test_loss = train_seldnet.test_epoch(data_gen_test, evaluator_model, criterion, induced_output_dir, eval_params, device)
    score_obj = ComputeSELDResults(eval_params)
    ER, F, LE, DistE, RelDistE, LR, seld_scr, _ = score_obj.get_SELD_Results(induced_output_dir)

    teacher_seld = find_teacher_seld(evaluator_task_id, evaluator_job_id)
    return {
        'task_id': evaluator_task_id,
        'job_id': evaluator_job_id,
        'model_path': model_path,
        'output_dir': induced_output_dir,
        'test_loss': float(test_loss),
        'SELD': float(seld_scr),
        'F_score': float(F),
        'AngularError': float(LE),
        'DistanceError': float(DistE),
        'RelativeDistanceError': float(RelDistE),
        'ER': float(ER),
        'LR': float(LR),
        'teacher_oracle_SELD': teacher_seld,
        'gap_to_teacher_SELD': None if teacher_seld is None else float(seld_scr - teacher_seld),
    }


def summarize_eval(args):
    set_seed(args.seed)
    device = pick_device(args.device)
    ckpt, policy = load_policy(args.checkpoint_path, device=device)
    delta_actions_deg = tuple(float(x) for x in ckpt['delta_actions_deg'])
    initial_yaw_choices_deg = tuple(float(x) for x in ckpt.get('initial_yaw_choices_deg', parse_initial_yaw_choices_deg(args.initial_yaw_choices_deg)))
    task801_ckpt, task801_policy = (None, None)
    if args.task801_checkpoint_path and os.path.isfile(args.task801_checkpoint_path):
        task801_ckpt, task801_policy = load_policy(args.task801_checkpoint_path, device=device)
    rows = []
    summaries = {}
    for split_name in ['smoke'] + (['smallval'] if args.run_smallval else []):
        defaults = default_paths(split_name, args.teacher_task_id)
        sim_payload = load_simulator(defaults['simulator_path'])
        file_ids = list(sim_payload.get('val_file_ids', []))
        rl_rollout_dir = os.path.join(args.eval_root, split_name, 'rl_rollouts')
        task801_rollout_dir = os.path.join(args.eval_root, split_name, 'task801_randominit_rollouts')
        feat_cache_root = os.path.join(args.eval_root, split_name, '_feat_label_cache')
        rl_stats = write_rollout_csv(
            sim_payload, file_ids, policy, delta_actions_deg, rl_rollout_dir,
            deterministic=True, device=device, chunk_segments=int(ckpt.get('chunk_segments', 2)),
            initial_yaw_choices_deg=initial_yaw_choices_deg, seed=args.seed, split_name=f'task802_{split_name}',
        )
        rl_induced = evaluate_induced_seld_local(
            rollout_dir=rl_rollout_dir,
            evaluator_task_id=args.teacher_task_id,
            evaluator_job_id=args.evaluator_job_id,
            device=device,
            subset_file_ids=file_ids,
            subset_tag=defaults['subset_name'],
            oracle_suffix_tag=f'task802_rl_{split_name}',
            induced_output_dir=os.path.join(args.eval_root, split_name, 'rl_induced'),
            feat_label_root=feat_cache_root,
        )
        task640_ref = read_ref_summary(defaults['task640v2_ref'])
        task702_ref = read_ref_summary(defaults['task702_ref'])
        task801_ref = read_ref_summary(args.task801_summary_json or defaults['task801_ref'])
        fixed_row = extract_comparison_row(task801_ref, split_name)
        fixed_seld = None if fixed_row is None else float(fixed_row['fixed_yaw0_seld'])
        task801_original_seld = None if fixed_row is None else float(fixed_row['rl_seld'])
        task801_randominit_induced = None
        task801_randominit_stats = None
        if task801_policy is not None:
            task801_randominit_stats = write_rollout_csv(
                sim_payload, file_ids, task801_policy, delta_actions_deg, task801_rollout_dir,
                deterministic=True, device=device, chunk_segments=int(ckpt.get('chunk_segments', 2)),
                initial_yaw_choices_deg=initial_yaw_choices_deg, seed=args.seed, split_name=f'task801_randominit_{split_name}',
            )
            task801_randominit_induced = evaluate_induced_seld_local(
                rollout_dir=task801_rollout_dir,
                evaluator_task_id=args.teacher_task_id,
                evaluator_job_id=args.evaluator_job_id,
                device=device,
                subset_file_ids=file_ids,
                subset_tag=defaults['subset_name'],
                oracle_suffix_tag=f'task802_task801_randinit_{split_name}',
                induced_output_dir=os.path.join(args.eval_root, split_name, 'task801_randominit_induced'),
                feat_label_root=feat_cache_root,
            )
        task640_seld = extract_seld_scalar(task640_ref)
        task702_seld = extract_seld_scalar(task702_ref)
        row = {
            'split': split_name,
            'rl_seld': float(rl_induced['SELD']),
            'fixed_yaw0_seld': fixed_seld,
            'gap_vs_fixed_yaw0': None if fixed_seld is None else float(rl_induced['SELD'] - fixed_seld),
            'task801_original_seld': task801_original_seld,
            'gap_vs_task801_original': None if task801_original_seld is None else float(rl_induced['SELD'] - task801_original_seld),
            'task801_randominit_seld': None if task801_randominit_induced is None else float(task801_randominit_induced['SELD']),
            'gap_vs_task801_randominit': None if task801_randominit_induced is None else float(rl_induced['SELD'] - task801_randominit_induced['SELD']),
            'task640v2_both_seld': task640_seld,
            'gap_vs_task640v2_both': None if task640_seld is None else float(rl_induced['SELD'] - task640_seld),
            'task702_best_seld': task702_seld,
            'gap_vs_task702_best': None if task702_seld is None else float(rl_induced['SELD'] - task702_seld),
            'gap_vs_lag_prev_teacher': float(rl_induced['gap_to_teacher_SELD']) if rl_induced['gap_to_teacher_SELD'] is not None else None,
            'hold_ratio': float(rl_stats['hold_ratio']),
            'override_rate': float(rl_stats['override_rate']),
            'switch_rate': float(rl_stats['switch_rate']),
            'avg_yaw_change_deg': float(rl_stats['avg_yaw_change_deg']),
            'action_histogram': rl_stats['action_histogram'],
            'action_entropy': histogram_entropy(rl_stats['action_histogram']),
            'initial_yaw_breakdown': json.dumps(rl_stats.get('initial_yaw_breakdown', {}), ensure_ascii=False),
        }
        rows.append(row)
        summaries[split_name] = {
            'rl_induced': rl_induced,
            'rl_rollout_stats': rl_stats,
            'fixed_yaw0_reference': fixed_row,
            'task801_original_reference': fixed_row,
            'task801_randominit_induced': task801_randominit_induced,
            'task801_randominit_rollout_stats': task801_randominit_stats,
            'task640v2_ref': task640_ref,
            'task702_ref': task702_ref,
            'task801_ref': task801_ref,
            'comparison_row': row,
        }
    ensure_dir(os.path.dirname(args.summary_json))
    out = {
        'task': 'task802',
        'branch_type': 'rl_only_initial_yaw_randomization_sanity',
        'checkpoint_path': args.checkpoint_path,
        'delta_actions_deg': list(delta_actions_deg),
        'initial_yaw_choices_deg': list(initial_yaw_choices_deg),
        'summaries': summaries,
        'comparison_rows': rows,
    }
    with open(args.summary_json, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2)
    with open(args.summary_md, 'w', encoding='utf-8') as f:
        f.write('# Task802 RL-only Initial-Yaw Randomization Eval\n\n')
        for row in rows:
            f.write(
                f"- {row['split']}: RL `{row['rl_seld']:.6f}`, fixed_yaw0 `{row['fixed_yaw0_seld']}`, "
                f"task801_randominit `{row['task801_randominit_seld']}`, gap_vs_task640v2 `{row['gap_vs_task640v2_both']}`, "
                f"action_entropy `{row['action_entropy']:.4f}`\n"
            )
    with open(args.results_csv, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ['split'])
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({'summary_json': args.summary_json, 'rows': rows}, indent=2))


def main():
    parser = argparse.ArgumentParser(description='Task802 RL-only initial-yaw randomization sanity branch')
    sub = parser.add_subparsers(dest='cmd', required=True)

    train = sub.add_parser('train')
    train.add_argument('--teacher-task-id', default='612')
    train.add_argument('--simulator-path', required=True)
    train.add_argument('--evaluator-job-id', default='oracle612')
    train.add_argument('--device', default='auto')
    train.add_argument('--chunk-segments', type=int, default=2)
    train.add_argument('--chunk-stride', type=int, default=2)
    train.add_argument('--delta-actions-deg', default='-15,0,15')
    train.add_argument('--initial-yaw-choices-deg', default='-30,0,30')
    train.add_argument('--hidden-dim', type=int, default=128)
    train.add_argument('--max-epochs', type=int, default=4)
    train.add_argument('--lr', type=float, default=1e-3)
    train.add_argument('--weight-decay', type=float, default=1e-4)
    train.add_argument('--entropy-coef', type=float, default=0.02)
    train.add_argument('--sample-temperature', type=float, default=1.5)
    train.add_argument('--grad-clip', type=float, default=1.0)
    train.add_argument('--checkpoint-path', required=True)
    train.add_argument('--summary-json', required=True)
    train.add_argument('--summary-md', required=True)
    train.add_argument('--train-csv', required=True)
    train.add_argument('--seed', type=int, default=7)

    evalp = sub.add_parser('eval')
    evalp.add_argument('--teacher-task-id', default='612')
    evalp.add_argument('--checkpoint-path', required=True)
    evalp.add_argument('--task801-checkpoint-path', default='results_l2/task801_rl/task801_smoke_t612/best.pt')
    evalp.add_argument('--task801-summary-json', default='policy_eval/task801_rlonly_task801_smoke_t612/summary.json')
    evalp.add_argument('--evaluator-job-id', default='oracle612')
    evalp.add_argument('--device', default='auto')
    evalp.add_argument('--run-smallval', action='store_true')
    evalp.add_argument('--initial-yaw-choices-deg', default='-30,0,30')
    evalp.add_argument('--eval-root', required=True)
    evalp.add_argument('--summary-json', required=True)
    evalp.add_argument('--summary-md', required=True)
    evalp.add_argument('--results-csv', required=True)
    evalp.add_argument('--seed', type=int, default=7)

    args = parser.parse_args()
    if args.cmd == 'train':
        train_reinforce(args)
    elif args.cmd == 'eval':
        summarize_eval(args)


if __name__ == '__main__':
    main()
