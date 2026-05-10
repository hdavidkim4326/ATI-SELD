import argparse
import csv
import hashlib
import json
import math
import os
from dataclasses import dataclass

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
from task820_state_features import variant_extra_features

EPS = 1e-8
DEFAULT_DELTA_ACTIONS_DEG = (-15.0, 0.0, 15.0)
TASK822_STATE_VARIANT = 'state_aplus'
TASK822_ACTIVE_REWARD_ENV = None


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


def summarize_scalar_list(values):
    arr = np.asarray(list(values), dtype=np.float32)
    if arr.size == 0:
        return {
            'count': 0,
            'mean': 0.0,
            'std': 0.0,
            'min': 0.0,
            'p10': 0.0,
            'p50': 0.0,
            'p90': 0.0,
            'max': 0.0,
        }
    return {
        'count': int(arr.size),
        'mean': float(np.mean(arr)),
        'std': float(np.std(arr)),
        'min': float(np.min(arr)),
        'p10': float(np.percentile(arr, 10)),
        'p50': float(np.percentile(arr, 50)),
        'p90': float(np.percentile(arr, 90)),
        'max': float(np.max(arr)),
    }


def format_action_value(delta_deg):
    delta = float(delta_deg)
    if abs(delta - round(delta)) < 1e-6:
        return f'{int(round(delta)):+d}'
    return f'{delta:+.3f}'


def prefix_token(action_ids, delta_actions_deg, limit):
    ids = list(action_ids[:limit])
    if not ids:
        return 'EMPTY'
    return ' '.join(format_action_value(delta_actions_deg[idx]) for idx in ids)


def parse_float_tuple(text):
    return tuple(float(x) for x in str(text).split(','))


def normalize_initial_yaw_deg(yaw_deg):
    return float(round(float(yaw_deg), 6))


def deterministic_initial_yaw_deg(file_id, seed, initial_yaw_choices_deg, split_name='eval'):
    choices = tuple(float(x) for x in initial_yaw_choices_deg)
    if not choices:
        return 0.0
    key = f'{seed}:{split_name}:{file_id}'
    idx = int(hashlib.md5(key.encode('utf-8')).hexdigest()[:8], 16) % len(choices)
    return normalize_initial_yaw_deg(choices[idx])


def default_paths(run_mode='smoke', teacher_task_id='612'):
    run_mode = str(run_mode or 'smoke')
    base = {
        'smoke': {
            'simulator_path': f'results_l2/task650_simulator/task650_smoke_t{teacher_task_id}/simulator.pt',
            'task640v2_ref': 'policy_eval/task640v2_both_both_smoke_t612_reval/summary.json',
            'task702_ref': 'policy_eval/task702_cls_h1_h256_selectorA/smoke/summary.json',
            'subset_name': 'smoke',
        },
        'smallval': {
            'simulator_path': f'results_l2/task650_simulator/task650_smallval_t{teacher_task_id}/simulator.pt',
            'task640v2_ref': 'policy_eval/task640v2_both_full_t612_20260328_193846_smallval8/summary.json',
            'task702_ref': 'policy_eval/task702_cls_h1_h256_selectorA/smallval/summary.json',
            'subset_name': 'smallval8',
        },
    }
    return base['smallval' if run_mode == 'smallval' else 'smoke']


@dataclass
class EpisodeSpec:
    split: str
    file_id: str
    start_seg: int
    end_seg: int
    seg_indices: np.ndarray
    initial_yaw_deg: float


class DenseSeldReward:
    def __init__(self, teacher_task_id='612', evaluator_job_id='oracle612', device='auto'):
        self.teacher_task_id = str(teacher_task_id)
        self.params = parameters.get_params(self.teacher_task_id)
        self.device = pick_device(device)
        self.feature_cls = cls_feature_class.FeatureClass(self.params, is_eval=False)
        self.local_evaluator = Task635LocalEvaluator(
            self.feature_cls,
            teacher_task_id=self.teacher_task_id,
            evaluator_job_id=evaluator_job_id,
            device_arg=str(self.device),
        )
        self.feat_per_label = int(self.local_evaluator.feat_frames_per_label)
        self.audio_by_file = {file_id: wav_path for file_id, wav_path in self.feature_cls._iter_audio_files()}
        self.spec_cache = {}
        self.desc_cache = {}
        self.segment_spec_cache = {}
        self.segment_loss_cache = {}
        self.metric_kwargs = {
            'nb_classes': self.feature_cls.get_nb_classes(),
            'doa_threshold': self.params['lad_doa_thresh'],
            'dist_threshold': self.params.get('lad_dist_thresh', float('inf')),
            'reldist_threshold': self.params.get('lad_reldist_thresh', float('inf')),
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

    def evaluate_episode(self, file_id, seg_start_label_frame, duration_frames_arr, yaw_schedule_rad):
        spec_full, desc_file = self._load_file_assets(file_id)
        chunk_spec, nb_label_frames = self._apply_schedule_to_chunk(spec_full, int(seg_start_label_frame), duration_frames_arr, yaw_schedule_rad)
        pred_dict = self._predict_output_dict(chunk_spec)
        gt_desc = self._build_chunk_desc(desc_file, int(seg_start_label_frame), nb_label_frames)
        return self._compute_seld(pred_dict, gt_desc, nb_label_frames)

    def _segment_key(self, file_id, seg_idx, yaw_rad):
        return (str(file_id), int(seg_idx), round(float(math.degrees(float(yaw_rad))), 4))

    def _get_segment_spec(self, file_id, seg_idx, start_label_frame, duration_frames):
        key = (str(file_id), int(seg_idx))
        if key not in self.segment_spec_cache:
            spec_full, desc_file = self._load_file_assets(file_id)
            feat_start = int(start_label_frame) * self.feat_per_label
            feat_end = feat_start + int(duration_frames) * self.feat_per_label
            self.segment_spec_cache[key] = (np.array(spec_full[feat_start:feat_end], copy=True), desc_file)
        return self.segment_spec_cache[key]

    def segment_loss(self, file_id, seg_idx, start_label_frame, duration_frames, yaw_rad):
        key = self._segment_key(file_id, seg_idx, yaw_rad)
        if key not in self.segment_loss_cache:
            spec_seg, desc_file = self._get_segment_spec(file_id, seg_idx, start_label_frame, duration_frames)
            loss = self.local_evaluator.compute_segment_loss(
                spec_seg,
                desc_file,
                int(start_label_frame),
                int(duration_frames),
                float(yaw_rad),
            )
            self.segment_loss_cache[key] = float(loss)
        return float(self.segment_loss_cache[key])

    def segment_improvement(self, file_id, seg_idx, start_label_frame, duration_frames, yaw_before_rad, yaw_after_rad):
        loss_before = self.segment_loss(file_id, seg_idx, start_label_frame, duration_frames, yaw_before_rad)
        loss_after = self.segment_loss(file_id, seg_idx, start_label_frame, duration_frames, yaw_after_rad)
        return float(loss_before - loss_after), float(loss_before), float(loss_after)


class PPOActorCritic(nn.Module):
    def __init__(self, input_dim, action_dim, hidden_dim=128, zero_init_policy=True):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.policy_head = nn.Linear(hidden_dim, action_dim)
        self.value_head = nn.Linear(hidden_dim, 1)
        if zero_init_policy:
            nn.init.zeros_(self.policy_head.weight)
            nn.init.zeros_(self.policy_head.bias)
            nn.init.zeros_(self.value_head.weight)
            nn.init.zeros_(self.value_head.bias)

    def forward(self, x):
        h = self.trunk(x)
        logits = self.policy_head(h)
        value = self.value_head(h).squeeze(-1)
        return logits, value

    def act(self, x, deterministic=False, sample_temperature=1.0):
        logits, value = self.forward(x)
        dist = torch.distributions.Categorical(logits=logits / max(float(sample_temperature), EPS))
        action = torch.argmax(logits, dim=-1) if deterministic else dist.sample()
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        return action, log_prob, entropy, value, logits


def load_simulator(simulator_path):
    return torch.load(simulator_path, map_location='cpu', weights_only=False)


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
    ambiguity = float(np.asarray(file_payload.get('ambiguity', np.zeros((len(file_payload['segment_idx']),), dtype=np.float32)), dtype=np.float32)[seg_idx])
    l3_conf = float(np.asarray(file_payload.get('l3_conf', np.zeros((len(file_payload['segment_idx']),), dtype=np.float32)), dtype=np.float32)[seg_idx])
    extras = np.asarray([
        math.sin(float(current_yaw_rad)),
        math.cos(float(current_yaw_rad)),
        math.sin(float(quant_yaw)),
        math.cos(float(quant_yaw)),
        angular_distance_rad(current_yaw_rad, quant_yaw) / math.pi,
        ambiguity,
        l3_conf,
    ], dtype=np.float32)
    prev_onehot = np.zeros((len(delta_actions_deg),), dtype=np.float32)
    prev_onehot[int(prev_delta_action_idx)] = 1.0
    base_state = np.concatenate([context, score, prob, extras, prev_onehot], axis=0).astype(np.float32)
    if TASK822_ACTIVE_REWARD_ENV is None:
        return base_state, prev_idx
    extra = variant_extra_features(
        TASK822_STATE_VARIANT,
        TASK822_ACTIVE_REWARD_ENV,
        file_payload,
        int(seg_idx),
        float(current_yaw_rad),
        delta_actions_deg,
    )
    if extra.size == 0:
        return base_state, prev_idx
    return np.concatenate([base_state, extra], axis=0).astype(np.float32, copy=False), prev_idx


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


def build_eval_episode_pool(sim_payload, split_name='val', chunk_segments=1, chunk_stride=1, initial_yaw_choices_deg=(0.0,)):
    file_ids = list(sim_payload.get(f'{split_name}_file_ids', []))
    episodes = []
    stride = max(1, int(chunk_stride))
    choices = tuple(float(x) for x in initial_yaw_choices_deg)
    for file_id in file_ids:
        file_payload = sim_payload['files'][file_id]
        nseg = int(np.asarray(file_payload['segment_idx']).shape[0])
        max_start = max(0, nseg - int(chunk_segments))
        for start in range(0, max_start + 1, stride):
            end = start + int(chunk_segments)
            yaw_deg = deterministic_initial_yaw_deg(f'{file_id}:{start}', 0, choices, split_name=split_name)
            episodes.append(EpisodeSpec(split=split_name, file_id=file_id, start_seg=start, end_seg=end, seg_indices=np.arange(start, end, dtype=np.int64), initial_yaw_deg=yaw_deg))
    return episodes


def sample_random_episodes(sim_payload, split_name, chunk_segments, episodes_per_epoch, initial_yaw_choices_deg, rng):
    file_ids = list(sim_payload.get(f'{split_name}_file_ids', []))
    choices = np.asarray(initial_yaw_choices_deg, dtype=np.float32)
    episodes = []
    for _ in range(int(episodes_per_epoch)):
        file_id = str(rng.choice(file_ids))
        file_payload = sim_payload['files'][file_id]
        nseg = int(np.asarray(file_payload['segment_idx']).shape[0])
        max_start = max(0, nseg - int(chunk_segments))
        start = int(rng.integers(0, max_start + 1)) if max_start > 0 else 0
        end = start + int(chunk_segments)
        initial_yaw_deg = normalize_initial_yaw_deg(float(rng.choice(choices)))
        episodes.append(EpisodeSpec(split=split_name, file_id=file_id, start_seg=start, end_seg=end, seg_indices=np.arange(start, end, dtype=np.int64), initial_yaw_deg=initial_yaw_deg))
    return episodes


def build_fixed_eval_episodes(sim_payload, split_name, chunk_segments, count, initial_yaw_choices_deg, seed):
    rng = np.random.default_rng(int(seed))
    return sample_random_episodes(sim_payload, split_name, chunk_segments, count, initial_yaw_choices_deg, rng)


def no_control_schedule(file_payload, episode):
    duration_frames_arr = np.asarray(file_payload['duration_frames'][episode.start_seg:episode.end_seg], dtype=np.int64)
    yaw_schedule = np.full((duration_frames_arr.shape[0],), math.radians(float(episode.initial_yaw_deg)), dtype=np.float32)
    return yaw_schedule, duration_frames_arr


def get_chunk_baseline(cache, reward_env, file_payload, episode):
    key = (episode.split, episode.file_id, int(episode.start_seg), int(episode.end_seg), normalize_initial_yaw_deg(episode.initial_yaw_deg))
    if key not in cache:
        chunk_start = int(file_payload['start_label_frame'][episode.start_seg])
        yaw_base, duration_arr = no_control_schedule(file_payload, episode)
        cache[key] = reward_env.evaluate_episode(episode.file_id, chunk_start, duration_arr, yaw_base)
    return cache[key]


def collect_episode_trajectory(
    model,
    file_payload,
    episode,
    delta_actions_deg,
    reward_env,
    baseline_cache,
    device='cpu',
    deterministic=False,
    sample_temperature=1.0,
):
    zero_idx = int(np.argmin(np.abs(np.asarray(delta_actions_deg, dtype=np.float32))))
    current_yaw = math.radians(float(episode.initial_yaw_deg))
    prev_action_idx = zero_idx
    states = []
    actions = []
    log_probs = []
    entropies = []
    values = []
    rewards = []
    dones = []
    yaw_schedule = []
    duration_frames_arr = []
    action_ids = []
    loss_deltas = []
    prob_margin_vals = []
    logit_margin_vals = []
    chosen_prob_vals = []
    max_prob_vals = []
    pref_rewards = []
    for seg_idx in episode.seg_indices.tolist():
        start_label_frame = int(file_payload['start_label_frame'][seg_idx])
        duration_frames = int(file_payload['duration_frames'][seg_idx])
        state_np, _ = build_state_vector(file_payload, seg_idx, current_yaw, prev_action_idx, delta_actions_deg)
        state = torch.from_numpy(state_np).unsqueeze(0).to(device)
        action, log_prob, entropy, value, logits = model.act(state, deterministic=deterministic, sample_temperature=sample_temperature)
        action_idx = int(action.item())
        logits_np = logits.squeeze(0).detach().cpu().numpy().astype(np.float32, copy=False)
        probs_np = torch.softmax(logits, dim=-1).squeeze(0).detach().cpu().numpy().astype(np.float32, copy=False)
        order = np.argsort(probs_np)[::-1]
        top1 = int(order[0])
        top2 = int(order[1]) if probs_np.shape[0] > 1 else int(order[0])
        prob_margin_vals.append(float(probs_np[top1] - probs_np[top2]))
        logit_margin_vals.append(float(logits_np[top1] - logits_np[top2]))
        chosen_prob_vals.append(float(probs_np[action_idx]))
        max_prob_vals.append(float(probs_np[top1]))
        # On-the-fly immediate reward table for preference ranking.
        reward_table = []
        for cand_delta in delta_actions_deg:
            cand_next_yaw = clip_angle_rad_to_range(current_yaw + math.radians(float(cand_delta)), -90.0, 90.0)
            cand_loss_delta, _, _ = reward_env.segment_improvement(
                episode.file_id,
                seg_idx,
                start_label_frame,
                duration_frames,
                current_yaw,
                cand_next_yaw,
            )
            reward_table.append(float(cand_loss_delta))
        pref_rewards.append(reward_table)
        loss_delta = float(reward_table[action_idx])
        delta_deg = float(delta_actions_deg[action_idx])
        next_yaw = clip_angle_rad_to_range(current_yaw + math.radians(delta_deg), -90.0, 90.0)
        states.append(state_np)
        actions.append(action_idx)
        log_probs.append(float(log_prob.item()))
        entropies.append(float(entropy.item()))
        values.append(float(value.item()))
        rewards.append(float(loss_delta))
        dones.append(0.0)
        loss_deltas.append(float(loss_delta))
        current_yaw = next_yaw
        prev_action_idx = action_idx
        yaw_schedule.append(float(current_yaw))
        duration_frames_arr.append(duration_frames)
        action_ids.append(action_idx)
    duration_arr = np.asarray(duration_frames_arr, dtype=np.int64)
    yaw_arr = np.asarray(yaw_schedule, dtype=np.float32)
    chunk_start = int(file_payload['start_label_frame'][episode.start_seg])
    policy_metrics = reward_env.evaluate_episode(episode.file_id, chunk_start, duration_arr, yaw_arr)
    base_metrics = get_chunk_baseline(baseline_cache, reward_env, file_payload, episode)
    immediate_reward = float(rewards[-1]) if rewards else 0.0
    dones[-1] = 1.0
    stats = rollout_stats_from_action_ids(action_ids, yaw_arr, delta_actions_deg)
    total_reward = float(np.sum(rewards))
    return {
        'states': np.asarray(states, dtype=np.float32),
        'actions': np.asarray(actions, dtype=np.int64),
        'log_probs': np.asarray(log_probs, dtype=np.float32),
        'values': np.asarray(values, dtype=np.float32),
        'rewards': np.asarray(rewards, dtype=np.float32),
        'dones': np.asarray(dones, dtype=np.float32),
        'action_ids': action_ids,
        'yaw_schedule': yaw_arr,
        'duration_frames_arr': duration_arr,
        'entropies': np.asarray(entropies, dtype=np.float32),
        'policy_metrics': policy_metrics,
        'baseline_metrics': base_metrics,
        'terminal_reward': float(immediate_reward),
        'shaping_reward_sum': 0.0,
        'loss_delta_mean': float(np.mean(loss_deltas)) if loss_deltas else 0.0,
        'prob_margin_mean': float(np.mean(prob_margin_vals)) if prob_margin_vals else 0.0,
        'logit_margin_mean': float(np.mean(logit_margin_vals)) if logit_margin_vals else 0.0,
        'chosen_prob_mean': float(np.mean(chosen_prob_vals)) if chosen_prob_vals else 0.0,
        'max_prob_mean': float(np.mean(max_prob_vals)) if max_prob_vals else 0.0,
        'pref_rewards': np.asarray(pref_rewards, dtype=np.float32) if pref_rewards else np.zeros((0, len(delta_actions_deg)), dtype=np.float32),
        'first_action_id': None if not action_ids else int(action_ids[0]),
        'first_two_prefix': prefix_token(action_ids, delta_actions_deg, 2),
        'first_three_prefix': prefix_token(action_ids, delta_actions_deg, 3),
        'total_reward': total_reward,
        'stats': stats,
    }


def compute_gae(episode_rewards, episode_values, gamma=0.99, gae_lambda=0.95):
    values = np.asarray(episode_values, dtype=np.float32)
    rewards = np.asarray(episode_rewards, dtype=np.float32)
    advantages = np.zeros_like(rewards, dtype=np.float32)
    gae = 0.0
    next_value = 0.0
    for t in reversed(range(len(rewards))):
        delta = float(rewards[t]) + float(gamma) * float(next_value) - float(values[t])
        gae = delta + float(gamma) * float(gae_lambda) * gae
        advantages[t] = float(gae)
        next_value = float(values[t])
    returns = advantages + values
    return advantages.astype(np.float32), returns.astype(np.float32)


def evaluate_episode_set(
    model,
    sim_payload,
    episodes,
    reward_env,
    baseline_cache,
    delta_actions_deg,
    device='cpu',
    deterministic=True,
    sample_temperature=1.0,
):
    model.eval()
    rewards = []
    shaping_vals = []
    terminal_vals = []
    policy_selds = []
    baseline_selds = []
    hist = np.zeros((len(delta_actions_deg),), dtype=np.int64)
    hold_ratios = []
    override_rates = []
    switch_rates = []
    entropy_vals = []
    prob_margin_vals = []
    logit_margin_vals = []
    chosen_prob_vals = []
    max_prob_vals = []
    first_action_hist = np.zeros((len(delta_actions_deg),), dtype=np.int64)
    second_action_hist = np.zeros((len(delta_actions_deg),), dtype=np.int64)
    third_action_hist = np.zeros((len(delta_actions_deg),), dtype=np.int64)
    first_two_prefix_counts = {}
    first_three_prefix_counts = {}
    init_breakdown = {str(normalize_initial_yaw_deg(v)): {
        'episode_count': 0,
        'action_histogram': np.zeros((len(delta_actions_deg),), dtype=np.int64),
        'first_action_histogram': np.zeros((len(delta_actions_deg),), dtype=np.int64),
        'second_action_histogram': np.zeros((len(delta_actions_deg),), dtype=np.int64),
        'third_action_histogram': np.zeros((len(delta_actions_deg),), dtype=np.int64),
        'first_two_prefix_counts': {},
        'first_three_prefix_counts': {},
        'reward_sum': 0.0,
        'policy_seld_sum': 0.0,
        'baseline_seld_sum': 0.0,
        'prob_margin_vals': [],
        'logit_margin_vals': [],
        'chosen_prob_vals': [],
        'max_prob_vals': [],
    } for v in sorted({ep.initial_yaw_deg for ep in episodes})}
    with torch.no_grad():
        for ep in episodes:
            file_payload = sim_payload['files'][ep.file_id]
            traj = collect_episode_trajectory(
                model,
                file_payload,
                ep,
                delta_actions_deg,
                reward_env,
                baseline_cache,
                device=device,
                deterministic=deterministic,
                sample_temperature=sample_temperature,
            )
            rewards.append(float(traj['total_reward']))
            shaping_vals.append(float(traj['shaping_reward_sum']))
            terminal_vals.append(float(traj['terminal_reward']))
            policy_selds.append(float(traj['policy_metrics']['SELD']))
            baseline_selds.append(float(traj['baseline_metrics']['SELD']))
            hold_ratios.append(float(traj['stats']['hold_ratio']))
            override_rates.append(float(traj['stats']['override_rate']))
            switch_rates.append(float(traj['stats']['switch_rate']))
            entropy_vals.extend(traj['entropies'].tolist())
            prob_margin_vals.append(float(traj['prob_margin_mean']))
            logit_margin_vals.append(float(traj['logit_margin_mean']))
            chosen_prob_vals.append(float(traj['chosen_prob_mean']))
            max_prob_vals.append(float(traj['max_prob_mean']))
            hist += np.asarray(traj['stats']['action_histogram'], dtype=np.int64)
            action_ids = traj['action_ids']
            if action_ids:
                first_action_hist[int(action_ids[0])] += 1
            if len(action_ids) > 1:
                second_action_hist[int(action_ids[1])] += 1
            if len(action_ids) > 2:
                third_action_hist[int(action_ids[2])] += 1
            first_two_prefix_counts[traj['first_two_prefix']] = int(first_two_prefix_counts.get(traj['first_two_prefix'], 0)) + 1
            first_three_prefix_counts[traj['first_three_prefix']] = int(first_three_prefix_counts.get(traj['first_three_prefix'], 0)) + 1
            rec = init_breakdown[str(normalize_initial_yaw_deg(ep.initial_yaw_deg))]
            rec['episode_count'] += 1
            rec['action_histogram'] += np.asarray(traj['stats']['action_histogram'], dtype=np.int64)
            if action_ids:
                rec['first_action_histogram'][int(action_ids[0])] += 1
            if len(action_ids) > 1:
                rec['second_action_histogram'][int(action_ids[1])] += 1
            if len(action_ids) > 2:
                rec['third_action_histogram'][int(action_ids[2])] += 1
            rec['first_two_prefix_counts'][traj['first_two_prefix']] = int(rec['first_two_prefix_counts'].get(traj['first_two_prefix'], 0)) + 1
            rec['first_three_prefix_counts'][traj['first_three_prefix']] = int(rec['first_three_prefix_counts'].get(traj['first_three_prefix'], 0)) + 1
            rec['reward_sum'] += float(traj['total_reward'])
            rec['policy_seld_sum'] += float(traj['policy_metrics']['SELD'])
            rec['baseline_seld_sum'] += float(traj['baseline_metrics']['SELD'])
            rec['prob_margin_vals'].append(float(traj['prob_margin_mean']))
            rec['logit_margin_vals'].append(float(traj['logit_margin_mean']))
            rec['chosen_prob_vals'].append(float(traj['chosen_prob_mean']))
            rec['max_prob_vals'].append(float(traj['max_prob_mean']))
    init_summary = {}
    for k, rec in init_breakdown.items():
        count = max(int(rec['episode_count']), 1)
        init_summary[k] = {
            'episode_count': int(rec['episode_count']),
            'mean_reward': float(rec['reward_sum'] / count),
            'mean_policy_seld': float(rec['policy_seld_sum'] / count),
            'mean_baseline_seld': float(rec['baseline_seld_sum'] / count),
            'action_histogram': rec['action_histogram'].astype(int).tolist(),
            'action_entropy': histogram_entropy(rec['action_histogram']),
            'first_action_histogram': rec['first_action_histogram'].astype(int).tolist(),
            'second_action_histogram': rec['second_action_histogram'].astype(int).tolist(),
            'third_action_histogram': rec['third_action_histogram'].astype(int).tolist(),
            'first_two_prefix_histogram': dict(sorted(rec['first_two_prefix_counts'].items())),
            'first_three_prefix_histogram': dict(sorted(rec['first_three_prefix_counts'].items())),
            'prob_margin_summary': summarize_scalar_list(rec['prob_margin_vals']),
            'logit_margin_summary': summarize_scalar_list(rec['logit_margin_vals']),
            'chosen_prob_summary': summarize_scalar_list(rec['chosen_prob_vals']),
            'max_prob_summary': summarize_scalar_list(rec['max_prob_vals']),
        }
    return {
        'mean_total_reward': float(np.mean(rewards)) if rewards else 0.0,
        'mean_terminal_reward': float(np.mean(terminal_vals)) if terminal_vals else 0.0,
        'mean_shaping_reward': float(np.mean(shaping_vals)) if shaping_vals else 0.0,
        'mean_policy_seld': float(np.mean(policy_selds)) if policy_selds else 0.0,
        'mean_baseline_seld': float(np.mean(baseline_selds)) if baseline_selds else 0.0,
        'hold_ratio': float(np.mean(hold_ratios)) if hold_ratios else 0.0,
        'override_rate': float(np.mean(override_rates)) if override_rates else 0.0,
        'switch_rate': float(np.mean(switch_rates)) if switch_rates else 0.0,
        'action_histogram': hist.astype(int).tolist(),
        'action_entropy': histogram_entropy(hist),
        'policy_entropy': float(np.mean(entropy_vals)) if entropy_vals else 0.0,
        'prob_margin_summary': summarize_scalar_list(prob_margin_vals),
        'logit_margin_summary': summarize_scalar_list(logit_margin_vals),
        'chosen_prob_summary': summarize_scalar_list(chosen_prob_vals),
        'max_prob_summary': summarize_scalar_list(max_prob_vals),
        'first_action_histogram': first_action_hist.astype(int).tolist(),
        'second_action_histogram': second_action_hist.astype(int).tolist(),
        'third_action_histogram': third_action_hist.astype(int).tolist(),
        'first_two_prefix_histogram': dict(sorted(first_two_prefix_counts.items())),
        'first_three_prefix_histogram': dict(sorted(first_three_prefix_counts.items())),
        'initial_yaw_breakdown': init_summary,
    }


def preference_ranking_loss(logits, reward_table, margin):
    """Pairwise logistic loss that enforces logit ordering to follow reward ordering."""
    if reward_table is None:
        return torch.tensor(0.0, device=logits.device), 0
    rewards = reward_table
    if rewards.ndim != 2:
        raise ValueError('reward_table must be 2D [batch, action_dim].')
    batch_size, action_dim = rewards.shape
    loss = torch.tensor(0.0, device=logits.device)
    pair_count = 0
    for i in range(action_dim):
        for j in range(action_dim):
            if i == j:
                continue
            diff = rewards[:, i] - rewards[:, j]
            mask = diff > float(margin)
            if mask.any():
                delta = logits[:, i] - logits[:, j]
                loss = loss + torch.nn.functional.softplus(-delta)[mask].sum()
                pair_count += int(mask.sum().item())
    if pair_count == 0:
        return torch.tensor(0.0, device=logits.device), 0
    return loss / float(pair_count), pair_count


def ppo_update(model, optimizer, batch, args, device):
    states = torch.from_numpy(batch['states']).to(device)
    actions = torch.from_numpy(batch['actions']).to(device)
    old_log_probs = torch.from_numpy(batch['log_probs']).to(device)
    returns = torch.from_numpy(batch['returns']).to(device)
    advantages = torch.from_numpy(batch['advantages']).to(device)
    pref_rewards = None
    if 'pref_rewards' in batch:
        pref_rewards = torch.from_numpy(batch['pref_rewards']).to(device)
    advantages = (advantages - advantages.mean()) / torch.clamp(advantages.std(), min=1e-6)

    idxs = np.arange(states.shape[0])
    last_stats = {}
    for _ in range(int(args.ppo_epochs)):
        np.random.shuffle(idxs)
        for start in range(0, len(idxs), int(args.minibatch_size)):
            mb_idx = idxs[start:start + int(args.minibatch_size)]
            mb_states = states[mb_idx]
            mb_actions = actions[mb_idx]
            mb_old_log_probs = old_log_probs[mb_idx]
            mb_returns = returns[mb_idx]
            mb_advantages = advantages[mb_idx]

            logits, values = model(mb_states)
            dist = torch.distributions.Categorical(logits=logits)
            log_probs = dist.log_prob(mb_actions)
            entropy = dist.entropy().mean()
            ratio = torch.exp(log_probs - mb_old_log_probs)
            unclipped = ratio * mb_advantages
            clipped = torch.clamp(ratio, 1.0 - float(args.clip_coef), 1.0 + float(args.clip_coef)) * mb_advantages
            policy_loss = -torch.min(unclipped, clipped).mean()
            value_loss = 0.5 * torch.mean((mb_returns - values) ** 2)
            pref_loss = torch.tensor(0.0, device=device)
            pref_pairs = 0
            if pref_rewards is not None and float(args.pref_coef) > 0.0:
                mb_pref = pref_rewards[mb_idx]
                pref_loss, pref_pairs = preference_ranking_loss(logits, mb_pref, args.pref_margin)
            loss = (
                policy_loss
                + float(args.value_coef) * value_loss
                - float(args.entropy_coef) * entropy
                + float(args.pref_coef) * pref_loss
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))
            optimizer.step()

            approx_kl = torch.mean(mb_old_log_probs - log_probs).item()
            clip_frac = torch.mean((torch.abs(ratio - 1.0) > float(args.clip_coef)).float()).item()
            last_stats = {
                'policy_loss': float(policy_loss.item()),
                'value_loss': float(value_loss.item()),
                'entropy': float(entropy.item()),
                'pref_loss': float(pref_loss.item()),
                'pref_pairs': int(pref_pairs),
                'approx_kl': float(approx_kl),
                'clip_frac': float(clip_frac),
            }
    return last_stats


def train_ppo(args):
    global TASK822_ACTIVE_REWARD_ENV
    global TASK822_STATE_VARIANT
    set_seed(args.seed)
    delta_actions_deg = tuple(float(x) for x in str(args.delta_actions_deg).split(','))
    initial_yaw_choices_deg = parse_float_tuple(args.initial_yaw_choices_deg)
    sim_payload = load_simulator(args.simulator_path)
    reward_env = DenseSeldReward(teacher_task_id=args.teacher_task_id, evaluator_job_id=args.evaluator_job_id, device=args.device)
    TASK822_STATE_VARIANT = str(args.state_variant)
    TASK822_ACTIVE_REWARD_ENV = reward_env
    baseline_cache = {}
    train_rng = np.random.default_rng(int(args.seed))
    val_episodes = build_fixed_eval_episodes(sim_payload, 'val', args.chunk_segments, args.val_episodes, initial_yaw_choices_deg, seed=args.seed + 17)

    sample_file = sim_payload['files'][sim_payload['train_file_ids'][0]]
    sample_state, _ = build_state_vector(sample_file, 0, 0.0, int(np.argmin(np.abs(np.asarray(delta_actions_deg)))), delta_actions_deg)
    input_dim = int(sample_state.shape[0])
    device = pick_device(args.device)
    model = PPOActorCritic(input_dim=input_dim, action_dim=len(delta_actions_deg), hidden_dim=args.hidden_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    train_rows = []
    best_val = -1e9
    for epoch in range(int(args.max_epochs)):
        model.train()
        train_episodes = sample_random_episodes(sim_payload, 'train', args.chunk_segments, args.episodes_per_epoch, initial_yaw_choices_deg, train_rng)
        batch_states = []
        batch_actions = []
        batch_log_probs = []
        batch_returns = []
        batch_advantages = []
        batch_pref_rewards = []
        total_rewards = []
        shaping_rewards = []
        terminal_rewards = []
        entropy_vals = []
        hist = np.zeros((len(delta_actions_deg),), dtype=np.int64)
        init_hist = {str(normalize_initial_yaw_deg(v)): 0 for v in initial_yaw_choices_deg}
        for ep in train_episodes:
            file_payload = sim_payload['files'][ep.file_id]
            traj = collect_episode_trajectory(
                model,
                file_payload,
                ep,
                delta_actions_deg,
                reward_env,
                baseline_cache,
                device=device,
                deterministic=False,
                sample_temperature=args.sample_temperature,
            )
            advantages, returns = compute_gae(traj['rewards'], traj['values'], gamma=args.gamma, gae_lambda=args.gae_lambda)
            batch_states.append(traj['states'])
            batch_actions.append(traj['actions'])
            batch_log_probs.append(traj['log_probs'])
            batch_returns.append(returns)
            batch_advantages.append(advantages)
            batch_pref_rewards.append(traj['pref_rewards'])
            total_rewards.append(float(traj['total_reward']))
            shaping_rewards.append(float(traj['shaping_reward_sum']))
            terminal_rewards.append(float(traj['terminal_reward']))
            entropy_vals.extend(traj['entropies'].tolist())
            hist += np.asarray(traj['stats']['action_histogram'], dtype=np.int64)
            init_hist[str(normalize_initial_yaw_deg(ep.initial_yaw_deg))] += 1

        batch = {
            'states': np.concatenate(batch_states, axis=0).astype(np.float32),
            'actions': np.concatenate(batch_actions, axis=0).astype(np.int64),
            'log_probs': np.concatenate(batch_log_probs, axis=0).astype(np.float32),
            'returns': np.concatenate(batch_returns, axis=0).astype(np.float32),
            'advantages': np.concatenate(batch_advantages, axis=0).astype(np.float32),
            'pref_rewards': np.concatenate(batch_pref_rewards, axis=0).astype(np.float32),
        }
        update_stats = ppo_update(model, optimizer, batch, args, device)

        greedy_val = evaluate_episode_set(
            model, sim_payload, val_episodes, reward_env, baseline_cache, delta_actions_deg,
            device=device, deterministic=True, sample_temperature=1.0,
        )
        sampled_val = evaluate_episode_set(
            model, sim_payload, val_episodes, reward_env, baseline_cache, delta_actions_deg,
            device=device, deterministic=False, sample_temperature=args.sample_temperature,
        )
        row = {
            'epoch': int(epoch),
            'train_total_reward': float(np.mean(total_rewards)) if total_rewards else 0.0,
            'train_terminal_reward': float(np.mean(terminal_rewards)) if terminal_rewards else 0.0,
            'train_shaping_reward': float(np.mean(shaping_rewards)) if shaping_rewards else 0.0,
            'train_entropy': float(np.mean(entropy_vals)) if entropy_vals else 0.0,
            'train_action_histogram': hist.astype(int).tolist(),
            'train_initial_yaw_hist': init_hist,
            'val_greedy_total_reward': float(greedy_val['mean_total_reward']),
            'val_greedy_terminal_reward': float(greedy_val['mean_terminal_reward']),
            'val_greedy_policy_seld': float(greedy_val['mean_policy_seld']),
            'val_sampled_total_reward': float(sampled_val['mean_total_reward']),
            'val_sampled_policy_seld': float(sampled_val['mean_policy_seld']),
            'val_greedy_action_entropy': float(greedy_val['action_entropy']),
            'val_sampled_action_entropy': float(sampled_val['action_entropy']),
            **update_stats,
        }
        train_rows.append(row)
        if float(greedy_val['mean_total_reward']) > best_val:
            best_val = float(greedy_val['mean_total_reward'])
            ckpt = {
                'state_dict': model.state_dict(),
                'input_dim': input_dim,
                'hidden_dim': int(args.hidden_dim),
                'delta_actions_deg': list(delta_actions_deg),
                'teacher_task_id': str(args.teacher_task_id),
                'simulator_path': args.simulator_path,
                'chunk_segments': int(args.chunk_segments),
                'episodes_per_epoch': int(args.episodes_per_epoch),
                'initial_yaw_choices_deg': list(initial_yaw_choices_deg),
                'algorithm': 'one_step_discrete_ppo_pairwise_pref',
                'preference_loss': {
                    'pref_coef': float(args.pref_coef),
                    'pref_margin': float(args.pref_margin),
                },
                'reward_config': {
                    'immediate_reward': 'segment_loss(current_yaw) - segment_loss(next_yaw)',
                    'baseline_reference': 'same state with 0 action / current yaw',
                },
                'best_val_reward': float(best_val),
                'seed': int(args.seed),
            }
            ensure_dir(os.path.dirname(args.checkpoint_path))
            torch.save(ckpt, args.checkpoint_path)

    final_greedy = evaluate_episode_set(
        model, sim_payload, val_episodes, reward_env, baseline_cache, delta_actions_deg,
        device=device, deterministic=True, sample_temperature=1.0,
    )
    final_sampled = evaluate_episode_set(
        model, sim_payload, val_episodes, reward_env, baseline_cache, delta_actions_deg,
        device=device, deterministic=False, sample_temperature=args.sample_temperature,
    )
    ensure_dir(os.path.dirname(args.summary_json))
    summary = {
        'task': 'task822',
        'branch_type': 'rl_only_first_step_bandit_ppo_pairwise_pref',
        'teacher_task_id': str(args.teacher_task_id),
        'simulator_path': args.simulator_path,
        'delta_actions_deg': list(delta_actions_deg),
        'initial_yaw_choices_deg': list(initial_yaw_choices_deg),
        'chunk_segments': int(args.chunk_segments),
        'episodes_per_epoch': int(args.episodes_per_epoch),
        'state_definition': 'baseline task820 state + State-A+ candidate contrasts and current-yaw improvements from current segment',
        'preference_loss': {
            'pref_coef': float(args.pref_coef),
            'pref_margin': float(args.pref_margin),
        },
        'reward_definition': {
            'immediate_reward': 'segment_loss(current_yaw) - segment_loss(next_yaw)',
            'baseline_reference': 'same state with 0 action / current yaw',
        },
        'algorithm': 'one_step_discrete_ppo_pairwise_pref',
        'training_rows': train_rows,
        'best_val_reward': float(best_val),
        'checkpoint_path': args.checkpoint_path,
        'val_greedy_preview': final_greedy,
        'val_sampled_preview': final_sampled,
    }
    with open(args.summary_json, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    with open(args.summary_md, 'w', encoding='utf-8') as f:
        f.write('# Task822 RL-only First-Step Bandit PPO + Pairwise Preference\n\n')
        f.write('- branch_type: `rl_only_first_step_bandit_ppo_pairwise_pref`\n')
        f.write(f'- state_variant: `{str(args.state_variant)}`\n')
        f.write(f'- pref_coef: `{float(args.pref_coef)}`\n')
        f.write(f'- pref_margin: `{float(args.pref_margin)}`\n')
        f.write(f'- chunk_segments: `{int(args.chunk_segments)}`\n')
        f.write(f'- delta_actions_deg: `{list(delta_actions_deg)}`\n')
        f.write(f'- initial_yaw_choices_deg: `{list(initial_yaw_choices_deg)}`\n')
        f.write('- immediate_reward: `segment_loss(current_yaw) - segment_loss(next_yaw)`\n')
        f.write('- baseline_reference: `same state with 0 action / current yaw`\n')
        f.write(f'- best_val_reward: `{float(best_val):.6f}`\n')
    with open(args.train_csv, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(train_rows[0].keys()) if train_rows else ['epoch'])
        writer.writeheader()
        writer.writerows(train_rows)
    print(json.dumps({'checkpoint_path': args.checkpoint_path, 'best_val_reward': float(best_val), 'train_rows': len(train_rows)}, indent=2))


def load_policy(checkpoint_path, device='cpu'):
    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    model = PPOActorCritic(ckpt['input_dim'], len(ckpt['delta_actions_deg']), ckpt['hidden_dim']).to(device)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    return ckpt, model


def rollout_full_file(
    model,
    file_payload,
    file_id,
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
    nseg_total = int(np.asarray(file_payload['segment_idx']).shape[0])
    if max_segments is not None:
        nseg_total = min(nseg_total, int(max_segments))
    for seg_idx in range(nseg_total):
        state_np, _ = build_state_vector(file_payload, int(seg_idx), current_yaw, prev_action_idx, delta_actions_deg)
        state = torch.from_numpy(state_np).unsqueeze(0).to(device)
        with torch.no_grad():
            logits, _ = model(state)
        logits_np = logits.cpu().numpy()[0].astype(np.float32, copy=False)
        if deterministic:
            action_idx = int(torch.argmax(logits, dim=-1).item())
        else:
            probs = torch.softmax(logits / max(float(sample_temperature), EPS), dim=-1).cpu().numpy()[0]
            action_idx = int(rng.choice(len(delta_actions_deg), p=probs))
        probs_state = torch.softmax(logits, dim=-1).cpu().numpy()[0]
        order = np.argsort(probs_state)[::-1]
        top1 = int(order[0])
        top2 = int(order[1]) if probs_state.shape[0] > 1 else int(order[0])
        entropy_vals.append(float(-(probs_state * np.log(np.clip(probs_state, EPS, None))).sum()))
        prob_margin_vals.append(float(probs_state[top1] - probs_state[top2]))
        logit_margin_vals.append(float(logits_np[top1] - logits_np[top2]))
        chosen_prob_vals.append(float(probs_state[action_idx]))
        max_prob_vals.append(float(probs_state[top1]))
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
    stats['first_action_id'] = None if not action_ids else int(action_ids[0])
    stats['second_action_id'] = None if len(action_ids) < 2 else int(action_ids[1])
    stats['third_action_id'] = None if len(action_ids) < 3 else int(action_ids[2])
    stats['first_two_prefix'] = prefix_token(action_ids, delta_actions_deg, 2)
    stats['first_three_prefix'] = prefix_token(action_ids, delta_actions_deg, 3)
    return action_ids, np.asarray(yaw_schedule, dtype=np.float32), stats


def write_policy_rollout_csv(
    sim_payload,
    file_ids,
    model,
    delta_actions_deg,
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
    init_breakdown = {str(normalize_initial_yaw_deg(v)): {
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
    } for v in initial_yaw_choices_deg}
    entropy_vals = []
    first_action_hist = np.zeros((len(delta_actions_deg),), dtype=np.int64)
    second_action_hist = np.zeros((len(delta_actions_deg),), dtype=np.int64)
    third_action_hist = np.zeros((len(delta_actions_deg),), dtype=np.int64)
    first_two_prefix_counts = {}
    first_three_prefix_counts = {}
    prob_margin_vals = []
    logit_margin_vals = []
    chosen_prob_vals = []
    max_prob_vals = []
    for file_id in file_ids:
        file_payload = sim_payload['files'][file_id]
        initial_yaw_deg = deterministic_initial_yaw_deg(file_id, seed, initial_yaw_choices_deg, split_name=split_name)
        action_ids, yaw_schedule, stats = rollout_full_file(
            model,
            file_payload,
            file_id,
            delta_actions_deg,
            initial_yaw_deg,
            deterministic=deterministic,
            device=device,
            sample_temperature=sample_temperature,
            seed=seed,
            split_name=split_name,
        )
        entropy_vals.append(float(stats['state_policy_entropy']))
        prob_margin_vals.append(float(stats['prob_margin_summary']['mean']))
        logit_margin_vals.append(float(stats['logit_margin_summary']['mean']))
        chosen_prob_vals.append(float(stats['chosen_prob_summary']['mean']))
        max_prob_vals.append(float(stats['max_prob_summary']['mean']))
        overall_action_ids.extend(action_ids)
        overall_yaw.extend(yaw_schedule.tolist())
        init_rec = init_breakdown[str(normalize_initial_yaw_deg(initial_yaw_deg))]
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
    stats = rollout_stats_from_action_ids(overall_action_ids, overall_yaw, delta_actions_deg)
    stats['state_policy_entropy'] = float(np.mean(entropy_vals)) if entropy_vals else 0.0
    stats['prob_margin_summary'] = summarize_scalar_list(prob_margin_vals)
    stats['logit_margin_summary'] = summarize_scalar_list(logit_margin_vals)
    stats['chosen_prob_summary'] = summarize_scalar_list(chosen_prob_vals)
    stats['max_prob_summary'] = summarize_scalar_list(max_prob_vals)
    stats['first_action_histogram'] = first_action_hist.astype(int).tolist()
    stats['second_action_histogram'] = second_action_hist.astype(int).tolist()
    stats['third_action_histogram'] = third_action_hist.astype(int).tolist()
    stats['first_two_prefix_histogram'] = dict(sorted(first_two_prefix_counts.items()))
    stats['first_three_prefix_histogram'] = dict(sorted(first_three_prefix_counts.items()))
    stats['initial_yaw_breakdown'] = {
        key: {
            'file_count': int(rec['file_count']),
            'action_histogram': rec['action_histogram'].astype(int).tolist(),
            'action_entropy': histogram_entropy(rec['action_histogram']),
            'first_action_histogram': rec['first_action_histogram'].astype(int).tolist(),
            'second_action_histogram': rec['second_action_histogram'].astype(int).tolist(),
            'third_action_histogram': rec['third_action_histogram'].astype(int).tolist(),
            'first_two_prefix_histogram': dict(sorted(rec['first_two_prefix_counts'].items())),
            'first_three_prefix_histogram': dict(sorted(rec['first_three_prefix_counts'].items())),
            'prob_margin_summary': summarize_scalar_list(rec['prob_margin_vals']),
            'logit_margin_summary': summarize_scalar_list(rec['logit_margin_vals']),
            'chosen_prob_summary': summarize_scalar_list(rec['chosen_prob_vals']),
            'max_prob_summary': summarize_scalar_list(rec['max_prob_vals']),
        }
        for key, rec in init_breakdown.items()
    }
    return stats


def write_constant_rollout_csv(sim_payload, file_ids, rollout_dir, yaw_deg_by_file):
    ensure_dir(rollout_dir)
    meta = sim_payload['meta']
    overall_yaw = []
    overall_action_ids = []
    zero_idx = int(np.argmin(np.abs(np.asarray(DEFAULT_DELTA_ACTIONS_DEG, dtype=np.float32))))
    for file_id in file_ids:
        file_payload = sim_payload['files'][file_id]
        yaw_deg = float(yaw_deg_by_file[file_id])
        yaw_rad = math.radians(yaw_deg)
        yaw_bin = int(yaw_deg_to_bin(yaw_deg, meta['bin_step_deg'], meta['nb_bins']))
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
                overall_yaw.append(float(yaw_rad))
                overall_action_ids.append(zero_idx)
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


def analyze_shortcut_counterfactuals(
    sim_payload,
    file_ids,
    model,
    delta_actions_deg,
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
            first_hist = np.zeros((len(delta_actions_deg),), dtype=np.int64)
            second_hist = np.zeros((len(delta_actions_deg),), dtype=np.int64)
            third_hist = np.zeros((len(delta_actions_deg),), dtype=np.int64)
            first_two_counts = {}
            first_three_counts = {}
            prob_margin_vals = []
            logit_margin_vals = []
            chosen_prob_vals = []
            max_prob_vals = []
            for file_id in file_ids:
                file_payload = sim_payload['files'][file_id]
                _, _, stats = rollout_full_file(
                    model,
                    file_payload,
                    file_id,
                    delta_actions_deg,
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
    eval_params['oracle_suffix'] = sanitize_tag(oracle_suffix_tag or f'task822_{subset_tag}')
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

    data_gen_test = cls_data_generator.DataGenerator(params=eval_params, split=eval_splits, shuffle=False, per_file=True)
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
    global TASK822_ACTIVE_REWARD_ENV
    global TASK822_STATE_VARIANT
    set_seed(args.seed)
    device = pick_device(args.device)
    ckpt, model = load_policy(args.checkpoint_path, device=device)
    delta_actions_deg = tuple(float(x) for x in ckpt['delta_actions_deg'])
    initial_yaw_choices_deg = tuple(float(x) for x in ckpt.get('initial_yaw_choices_deg', parse_float_tuple(args.initial_yaw_choices_deg)))
    rows = []
    summaries = {}
    for split_name in ['smoke'] + (['smallval'] if args.run_smallval else []):
        defaults = default_paths(split_name, args.teacher_task_id)
        sim_payload = load_simulator(defaults['simulator_path'])
        file_ids = list(sim_payload.get('val_file_ids', []))
        feat_cache_root = os.path.join(args.eval_root, split_name, '_feat_label_cache')
        greedy_rollout_dir = os.path.join(args.eval_root, split_name, 'greedy_rollouts')
        sampled_rollout_dir = os.path.join(args.eval_root, split_name, 'sampled_rollouts')
        fixed_yaw0_rollout_dir = os.path.join(args.eval_root, split_name, 'fixed_yaw0_rollouts')
        matched_fixed_rollout_dir = os.path.join(args.eval_root, split_name, 'matched_init_fixed_rollouts')
        reward_env = DenseSeldReward(teacher_task_id=args.teacher_task_id, evaluator_job_id=args.evaluator_job_id, device=args.device)
        TASK822_STATE_VARIANT = str(args.state_variant)
        TASK822_ACTIVE_REWARD_ENV = reward_env
        greedy_stats = write_policy_rollout_csv(
            sim_payload, file_ids, model, delta_actions_deg, greedy_rollout_dir,
            initial_yaw_choices_deg, deterministic=True, device=device,
            sample_temperature=1.0, seed=args.seed, split_name=f'greedy_{split_name}',
        )
        sampled_stats = write_policy_rollout_csv(
            sim_payload, file_ids, model, delta_actions_deg, sampled_rollout_dir,
            initial_yaw_choices_deg, deterministic=False, device=device,
            sample_temperature=args.sample_temperature, seed=args.sampled_seed, split_name=f'sampled_{split_name}',
        )
        yaw0_map = {file_id: 0.0 for file_id in file_ids}
        matched_map = {file_id: deterministic_initial_yaw_deg(file_id, args.seed, initial_yaw_choices_deg, split_name=f'greedy_{split_name}') for file_id in file_ids}
        fixed_yaw0_stats = write_constant_rollout_csv(sim_payload, file_ids, fixed_yaw0_rollout_dir, yaw0_map)
        matched_fixed_stats = write_constant_rollout_csv(sim_payload, file_ids, matched_fixed_rollout_dir, matched_map)

        greedy_induced = evaluate_induced_seld_local(
            rollout_dir=greedy_rollout_dir,
            evaluator_task_id=args.teacher_task_id,
            evaluator_job_id=args.evaluator_job_id,
            device=device,
            subset_file_ids=file_ids,
            subset_tag=defaults['subset_name'],
            oracle_suffix_tag=f'task822_greedy_{split_name}',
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
            oracle_suffix_tag=f'task822_sampled_{split_name}',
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
            oracle_suffix_tag=f'task822_fixed0_{split_name}',
            induced_output_dir=os.path.join(args.eval_root, split_name, 'fixed_yaw0_induced'),
            feat_label_root=feat_cache_root,
        )
        matched_fixed_induced = evaluate_induced_seld_local(
            rollout_dir=matched_fixed_rollout_dir,
            evaluator_task_id=args.teacher_task_id,
            evaluator_job_id=args.evaluator_job_id,
            device=device,
            subset_file_ids=file_ids,
            subset_tag=defaults['subset_name'],
            oracle_suffix_tag=f'task822_matchedfixed_{split_name}',
            induced_output_dir=os.path.join(args.eval_root, split_name, 'matched_fixed_induced'),
            feat_label_root=feat_cache_root,
        )
        task640_ref = read_ref_summary(defaults['task640v2_ref'])
        task702_ref = read_ref_summary(defaults['task702_ref'])
        task640_seld = extract_seld_scalar(task640_ref)
        task702_seld = extract_seld_scalar(task702_ref)
        shortcut_analysis = analyze_shortcut_counterfactuals(
            sim_payload,
            file_ids,
            model,
            delta_actions_deg,
            initial_yaw_choices_deg,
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
                'matched_fixed_init_seld': float(matched_fixed_induced['SELD']),
                'gap_vs_fixed_yaw0': float(induced['SELD'] - fixed_yaw0_induced['SELD']),
                'gap_vs_matched_fixed_init': float(induced['SELD'] - matched_fixed_induced['SELD']),
                'task640v2_both_seld': task640_seld,
                'gap_vs_task640v2_both': None if task640_seld is None else float(induced['SELD'] - task640_seld),
                'task702_best_seld': task702_seld,
                'gap_vs_task702_best': None if task702_seld is None else float(induced['SELD'] - task702_seld),
                'gap_vs_lag_prev_teacher': float(induced['gap_to_teacher_SELD']) if induced['gap_to_teacher_SELD'] is not None else None,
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
                'second_action_histogram': stats['second_action_histogram'],
                'third_action_histogram': stats['third_action_histogram'],
            })
        summaries[split_name] = {
            'greedy_induced': greedy_induced,
            'sampled_induced': sampled_induced,
            'fixed_yaw0_induced': fixed_yaw0_induced,
            'matched_fixed_induced': matched_fixed_induced,
            'greedy_rollout_stats': greedy_stats,
            'sampled_rollout_stats': sampled_stats,
            'fixed_yaw0_rollout_stats': fixed_yaw0_stats,
            'matched_fixed_rollout_stats': matched_fixed_stats,
            'task640v2_ref': task640_ref,
            'task702_ref': task702_ref,
            'shortcut_analysis': shortcut_analysis,
        }
    ensure_dir(os.path.dirname(args.summary_json))
    out = {
        'task': 'task822',
        'branch_type': 'rl_only_first_step_bandit_eval_pairwise_pref',
        'checkpoint_path': args.checkpoint_path,
        'delta_actions_deg': list(delta_actions_deg),
        'initial_yaw_choices_deg': list(initial_yaw_choices_deg),
        'state_variant': str(args.state_variant),
        'summaries': summaries,
        'comparison_rows': rows,
    }
    with open(args.summary_json, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2)
    with open(args.summary_md, 'w', encoding='utf-8') as f:
        f.write('# Task822 RL-only Eval\n\n')
        f.write(f'- state_variant: `{str(args.state_variant)}`\n')
        for row in rows:
            f.write(
                f"- {row['split']} {row['policy_mode']}: RL `{row['rl_seld']:.6f}`, fixed_yaw0 `{row['fixed_yaw0_seld']:.6f}`, "
                f"matched_init `{row['matched_fixed_init_seld']:.6f}`, gap_vs_task640 `{row['gap_vs_task640v2_both']}`, "
                f"action_entropy `{row['action_entropy']:.4f}`, prob_margin `{row['prob_margin_mean']:.4f}`\n"
            )
    with open(args.results_csv, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ['split'])
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({'summary_json': args.summary_json, 'rows': rows}, indent=2))


def main():
    parser = argparse.ArgumentParser(description='Task822 RL-only first-step bandit PPO with pairwise preference')
    sub = parser.add_subparsers(dest='cmd', required=True)

    train = sub.add_parser('train')
    train.add_argument('--teacher-task-id', default='612')
    train.add_argument('--simulator-path', required=True)
    train.add_argument('--evaluator-job-id', default='oracle612')
    train.add_argument('--device', default='auto')
    train.add_argument('--chunk-segments', type=int, default=1)
    train.add_argument('--delta-actions-deg', default='-15,0,15')
    train.add_argument('--initial-yaw-choices-deg', default='-30,0,30')
    train.add_argument('--hidden-dim', type=int, default=128)
    train.add_argument('--episodes-per-epoch', type=int, default=128)
    train.add_argument('--val-episodes', type=int, default=64)
    train.add_argument('--max-epochs', type=int, default=4)
    train.add_argument('--lr', type=float, default=2.5e-4)
    train.add_argument('--weight-decay', type=float, default=1e-4)
    train.add_argument('--gamma', type=float, default=0.99)
    train.add_argument('--gae-lambda', type=float, default=0.95)
    train.add_argument('--clip-coef', type=float, default=0.2)
    train.add_argument('--value-coef', type=float, default=0.5)
    train.add_argument('--entropy-coef', type=float, default=0.02)
    train.add_argument('--ppo-epochs', type=int, default=4)
    train.add_argument('--minibatch-size', type=int, default=64)
    train.add_argument('--sample-temperature', type=float, default=1.25)
    train.add_argument('--grad-clip', type=float, default=1.0)
    train.add_argument('--pref-coef', type=float, default=0.2)
    train.add_argument('--pref-margin', type=float, default=1e-4)
    train.add_argument('--state-variant', default='state_aplus')
    train.add_argument('--checkpoint-path', required=True)
    train.add_argument('--summary-json', required=True)
    train.add_argument('--summary-md', required=True)
    train.add_argument('--train-csv', required=True)
    train.add_argument('--seed', type=int, default=7)

    evalp = sub.add_parser('eval')
    evalp.add_argument('--teacher-task-id', default='612')
    evalp.add_argument('--checkpoint-path', required=True)
    evalp.add_argument('--evaluator-job-id', default='oracle612')
    evalp.add_argument('--device', default='auto')
    evalp.add_argument('--run-smallval', action='store_true')
    evalp.add_argument('--initial-yaw-choices-deg', default='-30,0,30')
    evalp.add_argument('--sample-temperature', type=float, default=1.25)
    evalp.add_argument('--sampled-seed', type=int, default=19)
    evalp.add_argument('--analysis-steps', type=int, default=3)
    evalp.add_argument('--state-variant', default='state_aplus')
    evalp.add_argument('--eval-root', required=True)
    evalp.add_argument('--summary-json', required=True)
    evalp.add_argument('--summary-md', required=True)
    evalp.add_argument('--results-csv', required=True)
    evalp.add_argument('--seed', type=int, default=7)

    args = parser.parse_args()
    if args.cmd == 'train':
        train_ppo(args)
    elif args.cmd == 'eval':
        summarize_eval(args)


if __name__ == '__main__':
    main()
