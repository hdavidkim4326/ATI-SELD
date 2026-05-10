import argparse
import csv
import hashlib
import json
import math
import os
from collections import Counter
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
DEFAULT_DELTA_ACTIONS_DEG = (-30.0, -15.0, 0.0, 15.0, 30.0)
DEFAULT_ABSOLUTE_ACTIONS_DEG = (-90.0, 0.0, 90.0)
DEFAULT_CURRICULUM_STAGES = (0.3, 0.6, 1.0)
DEFAULT_DIFFICULTY_MODE = 'teacher_guided'
DEFAULT_ACTION_MODE = 'delta'
DEFAULT_INITIAL_YAW_MODE = 'fixed'
DEFAULT_INITIAL_YAW_CHOICES_DEG = (0.0,)
DEFAULT_REWARD_MODE = 'chunk_seld'
DEFAULT_STATIC_ADV_WEIGHT = 1.0
DEFAULT_TRACKING_REWARD_WEIGHT = 1.0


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


def wrap_angle_deg(x):
    return float(((float(x) + 180.0) % 360.0) - 180.0)


def normalize_initial_yaw_deg(yaw_deg):
    return float(round(float(yaw_deg), 6))


def normalize_initial_yaw_mode(mode):
    mode = str(mode or DEFAULT_INITIAL_YAW_MODE).strip().lower().replace('-', '_')
    aliases = {
        'fixed': 'fixed',
        'random': 'random',
        'rand': 'random',
    }
    if mode not in aliases:
        raise ValueError('unsupported initial_yaw_mode: {}'.format(mode))
    return aliases[mode]


def parse_initial_yaw_choices_deg(text=''):
    text = str(text or '').strip()
    values = parse_csv_floats(text) if text else list(DEFAULT_INITIAL_YAW_CHOICES_DEG)
    if not values:
        values = list(DEFAULT_INITIAL_YAW_CHOICES_DEG)
    return tuple(normalize_initial_yaw_deg(v) for v in values)


def deterministic_initial_yaw_deg(key, seed, initial_yaw_choices_deg, split_name='eval'):
    choices = tuple(normalize_initial_yaw_deg(v) for v in initial_yaw_choices_deg)
    if not choices:
        return 0.0
    token = f'{int(seed)}:{split_name}:{key}'
    idx = int(hashlib.md5(token.encode('utf-8')).hexdigest()[:8], 16) % len(choices)
    return normalize_initial_yaw_deg(choices[idx])


def normalize_action_mode(mode):
    mode = str(mode or DEFAULT_ACTION_MODE).strip().lower().replace('-', '_')
    aliases = {
        'delta': 'delta',
        'relative': 'delta',
        'absolute': 'absolute',
        'abs': 'absolute',
    }
    if mode not in aliases:
        raise ValueError('unsupported action_mode: {}'.format(mode))
    return aliases[mode]


def normalize_reward_mode(mode):
    mode = str(mode or DEFAULT_REWARD_MODE).strip().lower().replace('-', '_')
    aliases = {
        'chunk': 'chunk_seld',
        'chunk_seld': 'chunk_seld',
        'oracle': 'oracle_only',
        'oracle_only': 'oracle_only',
        'oracle_plus_chunk': 'oracle_plus_chunk',
        'hybrid': 'oracle_plus_chunk',
        'oracle_static_tracking': 'oracle_static_tracking',
        'static_tracking': 'oracle_static_tracking',
        'anti_static': 'oracle_static_tracking',
    }
    if mode not in aliases:
        raise ValueError('unsupported reward_mode: {}'.format(mode))
    return aliases[mode]


def parse_action_values_deg(action_mode, delta_actions_deg_text='', absolute_actions_deg_text=''):
    action_mode = normalize_action_mode(action_mode)
    if action_mode == 'absolute':
        text = str(absolute_actions_deg_text or '').strip()
        values = parse_csv_floats(text) if text else list(DEFAULT_ABSOLUTE_ACTIONS_DEG)
    else:
        text = str(delta_actions_deg_text or '').strip()
        values = parse_csv_floats(text) if text else list(DEFAULT_DELTA_ACTIONS_DEG)
    if not values:
        raise ValueError('action values are empty for action_mode={}'.format(action_mode))
    return tuple(float(x) for x in values)


def action_zero_idx(action_values_deg):
    return int(np.argmin(np.abs(np.asarray(action_values_deg, dtype=np.float32))))


def apply_action_to_yaw(current_yaw_rad, action_idx, action_values_deg, action_mode):
    action_mode = normalize_action_mode(action_mode)
    action_value_deg = float(action_values_deg[int(action_idx)])
    if action_mode == 'absolute':
        return wrap_angle_rad(math.radians(action_value_deg))
    return clip_angle_rad_to_range(current_yaw_rad + math.radians(action_value_deg), -90.0, 90.0)


def yaw_change_rad_sequence(yaw_schedule_rad, initial_yaw_rad=0.0):
    yaw_schedule_rad = np.asarray(yaw_schedule_rad, dtype=np.float32)
    if yaw_schedule_rad.size == 0:
        return np.zeros((0,), dtype=np.float32)
    prev = np.concatenate((np.asarray([float(initial_yaw_rad)], dtype=np.float32), yaw_schedule_rad[:-1]), axis=0)
    return np.asarray([wrap_angle_rad(float(cur) - float(prev_yaw)) for cur, prev_yaw in zip(yaw_schedule_rad, prev)], dtype=np.float32)


def action_config_from_checkpoint(ckpt):
    action_mode = normalize_action_mode(ckpt.get('action_mode', DEFAULT_ACTION_MODE))
    action_values_deg = ckpt.get('action_values_deg')
    if action_values_deg is None:
        action_values_deg = ckpt.get('delta_actions_deg', DEFAULT_DELTA_ACTIONS_DEG)
    return action_mode, tuple(float(x) for x in action_values_deg)


def warn_if_action_values_outside_state_grid(sim_payload, action_mode, action_values_deg):
    action_mode = normalize_action_mode(action_mode)
    if action_mode != 'absolute':
        return
    train_ids = list(sim_payload.get('train_file_ids', []))
    if not train_ids:
        return
    file_payload = sim_payload['files'][train_ids[0]]
    prev_yaw_deg = np.rad2deg(np.asarray(file_payload['task640_prev_yaw_rad'], dtype=np.float32))
    lo = float(np.min(prev_yaw_deg))
    hi = float(np.max(prev_yaw_deg))
    outside = [float(x) for x in action_values_deg if float(x) < lo - 1e-6 or float(x) > hi + 1e-6]
    if outside:
        print('[task800] warning: absolute action values {} are outside simulator prev_yaw grid [{:.1f}, {:.1f}] deg; state lookup will fall back to nearest available yaw.'.format(outside, lo, hi))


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
    initial_yaw_deg: float = 0.0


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
        event_count = 0
        end_label = int(start_label_frame) + int(nb_label_frames)
        for frame_idx, events in desc_file.items():
            if int(frame_idx) < int(start_label_frame) or int(frame_idx) >= end_label:
                continue
            rel = int(frame_idx) - int(start_label_frame)
            copied = [list(ev) for ev in events]
            out[rel] = copied
            event_count += int(len(copied))
        return out, int(event_count)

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

    @staticmethod
    def _invalid_reward_metrics(gt_event_count):
        return {
            'SELD': float('nan'),
            'ER': float('nan'),
            'F_score': float('nan'),
            'AngularError': float('nan'),
            'DistanceError': float('nan'),
            'RelativeDistanceError': float('nan'),
            'LR': float('nan'),
            'valid_for_reward': False,
            'gt_event_count': int(gt_event_count),
        }

    def evaluate_episode(self, file_id, seg_start, duration_frames_arr, yaw_schedule_rad):
        spec_full, desc_file = self._load_file_assets(file_id)
        start_label_frame = int(seg_start)
        chunk_spec, nb_label_frames = self._apply_schedule_to_chunk(spec_full, start_label_frame, duration_frames_arr, yaw_schedule_rad)
        pred_dict = self._predict_output_dict(chunk_spec)
        gt_desc, gt_event_count = self._build_chunk_desc(desc_file, start_label_frame, nb_label_frames)
        if int(gt_event_count) <= 0:
            return self._invalid_reward_metrics(gt_event_count)
        metrics = self._compute_seld(pred_dict, gt_desc, nb_label_frames)
        metrics['valid_for_reward'] = True
        metrics['gt_event_count'] = int(gt_event_count)
        return metrics


class EpisodeDifficultyBuilder:
    def __init__(self, teacher_task_id='612', difficulty_mode=DEFAULT_DIFFICULTY_MODE):
        self.teacher_task_id = str(teacher_task_id)
        self.difficulty_mode = normalize_difficulty_mode(difficulty_mode)
        self.params = parameters.get_params(self.teacher_task_id)
        self.feature_cls = cls_feature_class.FeatureClass(self.params, is_eval=False)
        self.desc_cache = {}

    def _load_desc(self, file_id):
        if file_id not in self.desc_cache:
            self.desc_cache[file_id] = self.feature_cls._load_gt_desc_cartesian_for_file(file_id)
        return self.desc_cache[file_id]

    def compute_label_stats(self, file_id, start_label_frame, nb_label_frames):
        desc_file = self._load_desc(file_id)
        total_frames = int(nb_label_frames)
        active_frames = 0
        multi_source_frames = 0
        multi_class_frames = 0
        same_class_overlap_frames = 0
        polyphony_active = []
        unique_class_active = []
        same_class_extra_active = []
        for frame_idx in range(int(start_label_frame), int(start_label_frame) + total_frames):
            events = list(desc_file.get(int(frame_idx), []))
            source_count = len(events)
            class_counter = Counter(int(ev[0]) for ev in events)
            unique_class_count = len(class_counter)
            same_class_extra = int(sum(max(0, int(count) - 1) for count in class_counter.values()))
            if source_count > 0:
                active_frames += 1
                polyphony_active.append(float(source_count))
                unique_class_active.append(float(unique_class_count))
                same_class_extra_active.append(float(same_class_extra))
            if source_count >= 2:
                multi_source_frames += 1
            if unique_class_count >= 2:
                multi_class_frames += 1
            if same_class_extra > 0:
                same_class_overlap_frames += 1
        return {
            'total_label_frames': int(total_frames),
            'active_frame_ratio': float(active_frames / max(total_frames, 1)),
            'silence_frame_ratio': float((total_frames - active_frames) / max(total_frames, 1)),
            'mean_polyphony_active': mean_or_zero(polyphony_active),
            'mean_unique_classes_active': mean_or_zero(unique_class_active),
            'mean_same_class_extra_active': mean_or_zero(same_class_extra_active),
            'multi_source_frame_ratio': float(multi_source_frames / max(total_frames, 1)),
            'multi_class_frame_ratio': float(multi_class_frames / max(total_frames, 1)),
            'same_class_overlap_ratio': float(same_class_overlap_frames / max(total_frames, 1)),
            'same_class_overlap_ratio_active': float(same_class_overlap_frames / max(active_frames, 1)),
        }

    def build_records(self, sim_payload, episodes):
        meta = sim_payload.get('meta', {})
        neutral_bin = int(meta.get('neutral_bin', meta.get('nb_bins', 1) // 2))
        records = []
        for episode in episodes:
            file_payload = sim_payload['files'][episode.file_id]
            start_label_frame = int(file_payload['start_label_frame'][episode.start_seg])
            duration_frames_arr = np.asarray(file_payload['duration_frames'][episode.start_seg:episode.end_seg], dtype=np.int64)
            nb_label_frames = int(np.sum(duration_frames_arr))
            label_stats = self.compute_label_stats(episode.file_id, start_label_frame, nb_label_frames)
            record = {
                'episode_key': episode_key(episode),
                'split': str(episode.split),
                'file_id': str(episode.file_id),
                'start_seg': int(episode.start_seg),
                'end_seg': int(episode.end_seg),
                'segment_count': int(len(episode.seg_indices)),
                'start_label_frame': int(start_label_frame),
                'duration_frames': int(nb_label_frames),
                'teacher_top1_top2_margin_mean': payload_segment_mean(file_payload, 'task640_teacher_top1_margin', episode.seg_indices, neutral_bin),
                'teacher_top1_hold_margin_mean': payload_segment_mean(file_payload, 'task640_teacher_top1_hold_margin', episode.seg_indices, neutral_bin),
                'teacher_best_gain_mean': payload_segment_mean(file_payload, 'task640_best_gain', episode.seg_indices, neutral_bin),
                'teacher_hold_near_best_rate': payload_segment_mean(file_payload, 'task640_hold_near_best', episode.seg_indices, neutral_bin),
                'ambiguity_mean': payload_segment_mean(file_payload, 'ambiguity', episode.seg_indices, neutral_bin),
            }
            record.update(label_stats)
            records.append(record)

        poly_hard = minmax_normalize([rec['mean_polyphony_active'] for rec in records])
        same_class_hard = minmax_normalize([rec['same_class_overlap_ratio_active'] for rec in records])
        margin_easy = minmax_normalize([0.0 if rec['teacher_top1_top2_margin_mean'] is None else rec['teacher_top1_top2_margin_mean'] for rec in records])
        hold_easy = minmax_normalize([0.0 if rec['teacher_top1_hold_margin_mean'] is None else rec['teacher_top1_hold_margin_mean'] for rec in records])
        for idx, record in enumerate(records):
            record['difficulty_components'] = {
                'polyphony': float(poly_hard[idx]),
                'same_class_overlap': float(same_class_hard[idx]),
                'teacher_margin_hardness': float(1.0 - margin_easy[idx]),
                'teacher_hold_margin_hardness': float(1.0 - hold_easy[idx]),
            }
            if self.difficulty_mode == 'gt_only':
                record['difficulty_score'] = float(
                    0.60 * record['difficulty_components']['polyphony'] +
                    0.40 * record['difficulty_components']['same_class_overlap']
                )
            else:
                record['difficulty_score'] = float(
                    0.30 * record['difficulty_components']['polyphony'] +
                    0.20 * record['difficulty_components']['same_class_overlap'] +
                    0.25 * record['difficulty_components']['teacher_margin_hardness'] +
                    0.25 * record['difficulty_components']['teacher_hold_margin_hardness']
                )
            record['difficulty_mode'] = self.difficulty_mode
        return records


class RLPolicy(nn.Module):
    def __init__(self, input_dim, action_dim, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x):
        return self.net(x)


def load_simulator(simulator_path):
    return torch.load(simulator_path, map_location='cpu', weights_only=False)


def build_episodes(sim_payload, split_name='train', chunk_segments=10):
    file_ids = list(sim_payload.get(f'{split_name}_file_ids', []))
    episodes = []
    for file_id in file_ids:
        file_payload = sim_payload['files'][file_id]
        nseg = int(np.asarray(file_payload['segment_idx']).shape[0])
        for start in range(0, max(0, nseg - chunk_segments + 1), int(chunk_segments)):
            end = start + int(chunk_segments)
            episodes.append(EpisodeSpec(split=split_name, file_id=file_id, start_seg=start, end_seg=end, seg_indices=np.arange(start, end, dtype=np.int64)))
    return episodes


def episode_key(episode):
    return '{}:{}:{}:{}'.format(str(episode.split), str(episode.file_id), int(episode.start_seg), int(episode.end_seg))


def baseline_key(episode):
    return (
        str(episode.split),
        str(episode.file_id),
        int(episode.start_seg),
        int(episode.end_seg),
        normalize_initial_yaw_deg(getattr(episode, 'initial_yaw_deg', 0.0)),
    )


def oracle_alignment_score(yaw_rad, target_yaw_rad):
    return float(1.0 - (angular_distance_rad(float(yaw_rad), float(target_yaw_rad)) / math.pi))


def compute_oracle_episode_metrics(file_payload, episode, yaw_schedule_rad, duration_frames_arr):
    yaw_schedule_rad = np.asarray(yaw_schedule_rad, dtype=np.float32)
    duration_frames_arr = np.asarray(duration_frames_arr, dtype=np.float32)
    if yaw_schedule_rad.size == 0:
        return {
            'mean_alignment': 0.0,
            'mean_prev_alignment': 0.0,
            'mean_progress': 0.0,
            'mean_target_yaw_mae_deg': 0.0,
            'final_target_yaw_mae_deg': 0.0,
        }
    weights = duration_frames_arr.astype(np.float32, copy=False)
    if weights.size != yaw_schedule_rad.size:
        weights = np.ones_like(yaw_schedule_rad, dtype=np.float32)
    weight_sum = float(np.clip(np.sum(weights), EPS, None))
    prev_yaw = math.radians(float(getattr(episode, 'initial_yaw_deg', 0.0)))
    align_vals = []
    prev_align_vals = []
    progress_vals = []
    mae_deg_vals = []
    final_mae_deg = 0.0
    for local_idx, seg_idx in enumerate(np.asarray(episode.seg_indices, dtype=np.int64).tolist()):
        curr_yaw = float(yaw_schedule_rad[local_idx])
        target_yaw = float(np.asarray(file_payload['teacher_yaw_rad'], dtype=np.float32)[int(seg_idx)])
        prev_align = oracle_alignment_score(prev_yaw, target_yaw)
        curr_align = oracle_alignment_score(curr_yaw, target_yaw)
        dist_deg = float(np.rad2deg(angular_distance_rad(curr_yaw, target_yaw)))
        align_vals.append(curr_align)
        prev_align_vals.append(prev_align)
        progress_vals.append(curr_align - prev_align)
        mae_deg_vals.append(dist_deg)
        final_mae_deg = dist_deg
        prev_yaw = curr_yaw
    weights = weights[:len(align_vals)]
    return {
        'mean_alignment': float(np.sum(np.asarray(align_vals, dtype=np.float32) * weights) / weight_sum),
        'mean_prev_alignment': float(np.sum(np.asarray(prev_align_vals, dtype=np.float32) * weights) / weight_sum),
        'mean_progress': float(np.sum(np.asarray(progress_vals, dtype=np.float32) * weights) / weight_sum),
        'mean_target_yaw_mae_deg': float(np.sum(np.asarray(mae_deg_vals, dtype=np.float32) * weights) / weight_sum),
        'final_target_yaw_mae_deg': float(final_mae_deg),
    }


def compute_tracking_episode_metrics(file_payload, episode, yaw_schedule_rad, duration_frames_arr):
    yaw_schedule_rad = np.asarray(yaw_schedule_rad, dtype=np.float32)
    duration_frames_arr = np.asarray(duration_frames_arr, dtype=np.float32)
    if yaw_schedule_rad.size <= 1:
        return {
            'mean_tracking_score': 0.0,
            'mean_tracking_error_deg': 0.0,
            'mean_teacher_change_deg': 0.0,
            'active_teacher_change_ratio': 0.0,
            'effective_weight_sum': 0.0,
        }
    teacher_yaw = np.asarray(file_payload['teacher_yaw_rad'], dtype=np.float32)[np.asarray(episode.seg_indices, dtype=np.int64)]
    if teacher_yaw.size != yaw_schedule_rad.size:
        teacher_yaw = teacher_yaw[:yaw_schedule_rad.size]
    policy_delta = np.asarray(
        [wrap_angle_rad(float(cur) - float(prev)) for prev, cur in zip(yaw_schedule_rad[:-1], yaw_schedule_rad[1:])],
        dtype=np.float32,
    )
    teacher_delta = np.asarray(
        [wrap_angle_rad(float(cur) - float(prev)) for prev, cur in zip(teacher_yaw[:-1], teacher_yaw[1:])],
        dtype=np.float32,
    )
    delta_error = np.asarray(
        [angular_distance_rad(float(policy_d), float(teacher_d)) for policy_d, teacher_d in zip(policy_delta, teacher_delta)],
        dtype=np.float32,
    )
    tracking_score = 1.0 - (delta_error / math.pi)
    teacher_change_norm = np.clip(np.abs(teacher_delta) / math.pi, 0.0, 1.0)
    weights = duration_frames_arr[1:1 + tracking_score.size].astype(np.float32, copy=False)
    if weights.size != tracking_score.size:
        weights = np.ones_like(tracking_score, dtype=np.float32)
    effective_weights = weights * teacher_change_norm
    weight_sum = float(np.sum(effective_weights))
    if weight_sum < EPS:
        return {
            'mean_tracking_score': 0.0,
            'mean_tracking_error_deg': 0.0,
            'mean_teacher_change_deg': float(np.mean(np.rad2deg(np.abs(teacher_delta)))) if teacher_delta.size else 0.0,
            'active_teacher_change_ratio': 0.0,
            'effective_weight_sum': 0.0,
        }
    return {
        'mean_tracking_score': float(np.sum(tracking_score * effective_weights) / weight_sum),
        'mean_tracking_error_deg': float(np.sum(np.rad2deg(delta_error) * effective_weights) / weight_sum),
        'mean_teacher_change_deg': float(np.sum(np.rad2deg(np.abs(teacher_delta)) * effective_weights) / weight_sum),
        'active_teacher_change_ratio': float(np.mean(teacher_change_norm > 1e-6)),
        'effective_weight_sum': weight_sum,
    }


def compute_static_episode_baselines(file_payload, episode, duration_frames_arr):
    duration_frames_arr = np.asarray(duration_frames_arr, dtype=np.int64)
    if duration_frames_arr.size == 0:
        empty_oracle = {
            'yaw_rad': 0.0,
            'yaw_deg': 0.0,
            'mean_alignment': 0.0,
            'mean_prev_alignment': 0.0,
            'mean_progress': 0.0,
            'mean_target_yaw_mae_deg': 0.0,
            'final_target_yaw_mae_deg': 0.0,
        }
        empty_tracking = {
            'mean_tracking_score': 0.0,
            'mean_tracking_error_deg': 0.0,
            'mean_teacher_change_deg': 0.0,
            'active_teacher_change_ratio': 0.0,
            'effective_weight_sum': 0.0,
        }
        return empty_oracle, empty_tracking
    candidates = np.asarray(file_payload.get('task640_prev_yaw_rad', []), dtype=np.float32)
    if candidates.size == 0:
        candidates = np.asarray([math.radians(float(getattr(episode, 'initial_yaw_deg', 0.0)))], dtype=np.float32)
    best_static = None
    for yaw_rad in candidates.tolist():
        static_schedule = np.full((duration_frames_arr.shape[0],), float(yaw_rad), dtype=np.float32)
        oracle_metrics = compute_oracle_episode_metrics(file_payload, episode, static_schedule, duration_frames_arr)
        candidate = dict(oracle_metrics)
        candidate['yaw_rad'] = float(yaw_rad)
        candidate['yaw_deg'] = float(np.rad2deg(yaw_rad))
        if best_static is None or float(candidate['mean_alignment']) > float(best_static['mean_alignment']) + 1e-12:
            best_static = candidate
    static_schedule = np.full((duration_frames_arr.shape[0],), float(best_static['yaw_rad']), dtype=np.float32)
    static_tracking = compute_tracking_episode_metrics(file_payload, episode, static_schedule, duration_frames_arr)
    return best_static, static_tracking


def compute_reward_terms(
    reward_mode,
    base_seld,
    policy_seld,
    base_oracle,
    policy_oracle,
    best_static_oracle,
    static_tracking,
    policy_tracking,
    oracle_reward_weight=1.0,
    chunk_reward_weight=1.0,
    static_adv_weight=DEFAULT_STATIC_ADV_WEIGHT,
    tracking_reward_weight=DEFAULT_TRACKING_REWARD_WEIGHT,
):
    reward_mode = normalize_reward_mode(reward_mode)
    chunk_delta = float(base_seld - policy_seld)
    oracle_delta = float(policy_oracle['mean_alignment'] - base_oracle['mean_alignment'])
    static_advantage = float(policy_oracle['mean_alignment'] - best_static_oracle['mean_alignment'])
    tracking_advantage = float(policy_tracking['mean_tracking_score'] - static_tracking['mean_tracking_score'])
    if reward_mode == 'chunk_seld':
        reward_main = chunk_delta
    elif reward_mode == 'oracle_only':
        reward_main = oracle_delta
    elif reward_mode == 'oracle_plus_chunk':
        reward_main = float(oracle_reward_weight) * oracle_delta + float(chunk_reward_weight) * chunk_delta
    elif reward_mode == 'oracle_static_tracking':
        reward_main = float(static_adv_weight) * static_advantage + float(tracking_reward_weight) * tracking_advantage
    else:
        raise ValueError('unsupported reward_mode: {}'.format(reward_mode))
    return {
        'reward_main': float(reward_main),
        'chunk_delta': chunk_delta,
        'oracle_delta': oracle_delta,
        'static_advantage': static_advantage,
        'tracking_advantage': tracking_advantage,
    }


def clone_episode_with_initial_yaw(episode, initial_yaw_deg):
    return EpisodeSpec(
        split=str(episode.split),
        file_id=str(episode.file_id),
        start_seg=int(episode.start_seg),
        end_seg=int(episode.end_seg),
        seg_indices=np.asarray(episode.seg_indices, dtype=np.int64),
        initial_yaw_deg=normalize_initial_yaw_deg(initial_yaw_deg),
    )


def assign_initial_yaws(episodes, initial_yaw_mode, initial_yaw_choices_deg, seed=7, split_name='train'):
    initial_yaw_mode = normalize_initial_yaw_mode(initial_yaw_mode)
    choices = tuple(normalize_initial_yaw_deg(v) for v in initial_yaw_choices_deg)
    if not choices:
        choices = tuple(DEFAULT_INITIAL_YAW_CHOICES_DEG)
    if initial_yaw_mode == 'fixed':
        return [clone_episode_with_initial_yaw(ep, choices[0]) for ep in episodes]
    return [
        clone_episode_with_initial_yaw(
            ep,
            deterministic_initial_yaw_deg(episode_key(ep), seed, choices, split_name=split_name),
        )
        for ep in episodes
    ]


def expand_episodes_with_initial_yaws(episodes, initial_yaw_choices_deg):
    choices = tuple(normalize_initial_yaw_deg(v) for v in initial_yaw_choices_deg)
    if not choices:
        choices = tuple(DEFAULT_INITIAL_YAW_CHOICES_DEG)
    expanded = []
    for ep in episodes:
        for yaw_deg in choices:
            expanded.append(clone_episode_with_initial_yaw(ep, yaw_deg))
    return expanded


def aggregate_sequence_stats(action_sequences, yaw_sequences, initial_yaw_degs, action_values_deg, action_mode=DEFAULT_ACTION_MODE):
    hist = np.zeros((len(action_values_deg),), dtype=np.int64)
    hold_vals = []
    override_vals = []
    switch_vals = []
    avg_yaw_change_vals = []
    for action_ids, yaw_schedule, initial_yaw_deg in zip(action_sequences, yaw_sequences, initial_yaw_degs):
        stats = rollout_stats_from_action_ids(
            action_ids,
            yaw_schedule,
            action_values_deg,
            action_mode=action_mode,
            initial_yaw_rad=math.radians(float(initial_yaw_deg)),
        )
        hist += np.asarray(stats['action_histogram'], dtype=np.int64)
        hold_vals.append(float(stats['hold_ratio']))
        override_vals.append(float(stats['override_rate']))
        switch_vals.append(float(stats['switch_rate']))
        avg_yaw_change_vals.append(float(stats['avg_yaw_change_deg']))
    out = {
        'action_histogram': hist.astype(int).tolist(),
        'hold_ratio': float(np.mean(hold_vals)) if hold_vals else 0.0,
        'override_rate': float(np.mean(override_vals)) if override_vals else 0.0,
        'switch_rate': float(np.mean(switch_vals)) if switch_vals else 0.0,
        'avg_yaw_change_deg': float(np.mean(avg_yaw_change_vals)) if avg_yaw_change_vals else 0.0,
    }
    out.update(summarize_action_prefix_sequences(action_sequences, action_values_deg, action_mode=action_mode))
    return out


def resolve_initial_yaw_for_eval(unit_key, initial_yaw_mode, initial_yaw_choices_deg, seed=7, split_name='eval'):
    initial_yaw_mode = normalize_initial_yaw_mode(initial_yaw_mode)
    choices = tuple(normalize_initial_yaw_deg(v) for v in initial_yaw_choices_deg)
    if not choices:
        choices = tuple(DEFAULT_INITIAL_YAW_CHOICES_DEG)
    if initial_yaw_mode == 'fixed':
        return choices[0]
    return deterministic_initial_yaw_deg(unit_key, seed, choices, split_name=split_name)


def parse_csv_floats(text):
    return [float(x) for x in str(text).split(',') if str(x).strip()]


def parse_csv_ints(text):
    return [int(float(x)) for x in str(text).split(',') if str(x).strip()]


def stage_fraction_key(value):
    return '{:.3f}'.format(float(value))


def mean_or_zero(values):
    return float(np.mean(values)) if values else 0.0


def normalize_difficulty_mode(mode):
    mode = str(mode or DEFAULT_DIFFICULTY_MODE).strip().lower().replace('-', '_')
    aliases = {
        'teacher': 'teacher_guided',
        'teacher_guided': 'teacher_guided',
        'gt': 'gt_only',
        'gt_only': 'gt_only',
    }
    if mode not in aliases:
        raise ValueError('unsupported difficulty_mode: {}'.format(mode))
    return aliases[mode]


def difficulty_definition_payload(mode):
    mode = normalize_difficulty_mode(mode)
    if mode == 'gt_only':
        return {
            'difficulty_mode': mode,
            'easy_signals': [
                '낮은 polyphony',
                '낮은 same-class overlap',
            ],
            'difficulty_score': '0.60*polyphony + 0.40*same_class_overlap',
        }
    return {
        'difficulty_mode': mode,
        'easy_signals': [
            '낮은 polyphony',
            '낮은 same-class overlap',
            '큰 teacher top1-top2 margin',
            '큰 teacher hold-vs-best margin',
        ],
        'difficulty_score': '0.30*polyphony + 0.20*same_class_overlap + 0.25*(1-margin_norm) + 0.25*(1-hold_margin_norm)',
    }


def minmax_normalize(values):
    arr = np.asarray(values, dtype=np.float32)
    if arr.size == 0:
        return arr
    lo = float(np.min(arr))
    hi = float(np.max(arr))
    if hi - lo < EPS:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr - lo) / float(hi - lo)


def allocate_stage_epochs(max_epochs, stage_count, explicit=''):
    max_epochs = int(max_epochs)
    stage_count = int(stage_count)
    explicit = str(explicit or '').strip()
    if explicit:
        values = parse_csv_ints(explicit)
        if len(values) != stage_count:
            raise ValueError('stage-epochs 길이({})가 curriculum stage 수({})와 다릅니다.'.format(len(values), stage_count))
        if sum(values) != max_epochs:
            raise ValueError('stage-epochs 합({})이 max-epochs({})와 다릅니다.'.format(sum(values), max_epochs))
        return values
    base = max_epochs // max(stage_count, 1)
    rem = max_epochs % max(stage_count, 1)
    return [base + (1 if idx < rem else 0) for idx in range(stage_count)]


def action_label_from_idx(action_idx, action_values_deg, action_mode=DEFAULT_ACTION_MODE):
    if action_idx is None:
        return 'NA'
    action_mode = normalize_action_mode(action_mode)
    value_deg = float(action_values_deg[int(action_idx)])
    if action_mode == 'absolute':
        if abs(value_deg) < 1e-6:
            return 'yaw0'
        if float(value_deg).is_integer():
            return 'yaw{:+d}'.format(int(value_deg))
        return 'yaw{:+.1f}'.format(value_deg)
    if abs(value_deg) < 1e-6:
        return '0'
    if float(value_deg).is_integer():
        return '{:+d}'.format(int(value_deg))
    return '{:+.1f}'.format(value_deg)


def summarize_action_prefix_sequences(action_sequences, action_values_deg, action_mode=DEFAULT_ACTION_MODE):
    first_hist = np.zeros((len(action_values_deg),), dtype=np.int64)
    second_hist = np.zeros((len(action_values_deg),), dtype=np.int64)
    third_hist = np.zeros((len(action_values_deg),), dtype=np.int64)
    first_two_counts = {}
    first_three_counts = {}
    total_sequences = 0
    for action_ids in action_sequences:
        seq = [int(x) for x in np.asarray(action_ids, dtype=np.int64).tolist()]
        if not seq:
            continue
        total_sequences += 1
        first_hist[seq[0]] += 1
        if len(seq) > 1:
            second_hist[seq[1]] += 1
        if len(seq) > 2:
            third_hist[seq[2]] += 1
        prefix2 = ' '.join(action_label_from_idx(idx, action_values_deg, action_mode) for idx in seq[:2])
        prefix3 = ' '.join(action_label_from_idx(idx, action_values_deg, action_mode) for idx in seq[:3])
        first_two_counts[prefix2] = int(first_two_counts.get(prefix2, 0)) + 1
        first_three_counts[prefix3] = int(first_three_counts.get(prefix3, 0)) + 1
    dominant_three_prefix = None
    dominant_three_rate = 0.0
    if first_three_counts:
        dominant_three_prefix = max(first_three_counts.items(), key=lambda kv: kv[1])[0]
        dominant_three_rate = float(max(first_three_counts.values()) / max(total_sequences, 1))
    return {
        'first_action_histogram': first_hist.astype(int).tolist(),
        'second_action_histogram': second_hist.astype(int).tolist(),
        'third_action_histogram': third_hist.astype(int).tolist(),
        'first_two_prefix_histogram': dict(sorted(first_two_counts.items())),
        'first_three_prefix_histogram': dict(sorted(first_three_counts.items())),
        'dominant_first_three_prefix': dominant_three_prefix,
        'dominant_first_three_prefix_rate': dominant_three_rate,
    }


def payload_segment_mean(file_payload, field_name, seg_indices, prev_bin=None):
    if field_name not in file_payload:
        return None
    arr = np.asarray(file_payload[field_name])
    if arr.ndim == 0:
        return float(arr)
    seg_indices = np.asarray(seg_indices, dtype=np.int64)
    arr = arr[seg_indices]
    if arr.ndim >= 2:
        idx = int(prev_bin if prev_bin is not None else 0)
        idx = min(max(idx, 0), int(arr.shape[1]) - 1)
        arr = arr[:, idx]
    return float(np.mean(arr.astype(np.float32))) if arr.size else None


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


def heuristic_action_from_context(file_payload, seg_idx, prev_idx, current_yaw_rad, action_values_deg, action_mode):
    context = np.asarray(file_payload['context_table'][seg_idx, prev_idx], dtype=np.float32)
    # task650 context base starts with 16 obs; last two obs are dom_doa_sin/cos.
    dom_sin = float(context[14]) if context.shape[0] > 15 else 0.0
    dom_cos = float(context[15]) if context.shape[0] > 15 else 1.0
    target_deg_rel = math.degrees(math.atan2(dom_sin, dom_cos))
    action_mode = normalize_action_mode(action_mode)
    if action_mode == 'absolute':
        target_deg = wrap_angle_deg(math.degrees(float(current_yaw_rad)) + target_deg_rel)
    else:
        target_deg = target_deg_rel
    idx = int(np.argmin(np.abs(np.asarray(action_values_deg, dtype=np.float32) - float(target_deg))))
    return idx


def rollout_stats_from_action_ids(action_ids, yaw_schedule_rad, action_values_deg, action_mode=DEFAULT_ACTION_MODE, initial_yaw_rad=0.0):
    action_mode = normalize_action_mode(action_mode)
    action_ids = np.asarray(action_ids, dtype=np.int64)
    yaw_schedule_rad = np.asarray(yaw_schedule_rad, dtype=np.float32)
    zero_idx = action_zero_idx(action_values_deg)
    hist = np.bincount(action_ids, minlength=len(action_values_deg)) if action_ids.size else np.zeros((len(action_values_deg),), dtype=np.int64)
    if action_mode == 'absolute':
        yaw_change_rad = yaw_change_rad_sequence(yaw_schedule_rad, initial_yaw_rad=float(initial_yaw_rad))
        hold_ratio = float(np.mean(np.abs(yaw_change_rad) < 1e-6)) if yaw_change_rad.size else 0.0
        override_rate = float(np.mean(np.abs(yaw_change_rad) >= 1e-6)) if yaw_change_rad.size else 0.0
        avg_yaw_change_deg = float(np.rad2deg(np.mean(np.abs(yaw_change_rad)))) if yaw_change_rad.size else 0.0
    else:
        hold_ratio = float(np.mean(action_ids == zero_idx)) if action_ids.size else 0.0
        override_rate = float(np.mean(action_ids != zero_idx)) if action_ids.size else 0.0
        avg_yaw_change_deg = float(np.rad2deg(np.mean(np.abs(np.diff(yaw_schedule_rad))))) if yaw_schedule_rad.size > 1 else 0.0
    switch_rate = float(np.mean(action_ids[1:] != action_ids[:-1])) if action_ids.size > 1 else 0.0
    return {
        'action_histogram': hist.astype(int).tolist(),
        'hold_ratio': hold_ratio,
        'override_rate': override_rate,
        'switch_rate': switch_rate,
        'avg_yaw_change_deg': avg_yaw_change_deg,
    }


def rollout_episode(policy, file_payload, episode, action_values_deg, action_mode=DEFAULT_ACTION_MODE, deterministic=False, device='cpu'):
    action_mode = normalize_action_mode(action_mode)
    current_yaw = math.radians(float(getattr(episode, 'initial_yaw_deg', 0.0)))
    prev_action_idx = action_zero_idx(action_values_deg)
    log_probs = []
    entropies = []
    action_ids = []
    yaw_schedule = []
    duration_frames_arr = []
    for seg_idx in episode.seg_indices.tolist():
        state_np, prev_idx = build_state_vector(file_payload, seg_idx, current_yaw, prev_action_idx, action_values_deg)
        state = torch.from_numpy(state_np).unsqueeze(0).to(device)
        logits = policy(state)
        dist = torch.distributions.Categorical(logits=logits)
        action = torch.argmax(logits, dim=-1) if deterministic else dist.sample()
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        current_yaw = apply_action_to_yaw(current_yaw, int(action.item()), action_values_deg, action_mode)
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
    }


def no_control_schedule(file_payload, episode):
    duration_frames_arr = np.asarray(file_payload['duration_frames'][episode.start_seg:episode.end_seg], dtype=np.int64)
    yaw_schedule = np.full(
        (duration_frames_arr.shape[0],),
        math.radians(float(getattr(episode, 'initial_yaw_deg', 0.0))),
        dtype=np.float32,
    )
    return yaw_schedule, duration_frames_arr


def heuristic_schedule(file_payload, episode, action_values_deg, action_mode=DEFAULT_ACTION_MODE):
    action_mode = normalize_action_mode(action_mode)
    current_yaw = math.radians(float(getattr(episode, 'initial_yaw_deg', 0.0)))
    yaw_schedule = []
    duration_frames_arr = []
    for seg_idx in episode.seg_indices.tolist():
        _, prev_idx = build_state_vector(file_payload, seg_idx, current_yaw, action_zero_idx(action_values_deg), action_values_deg)
        action_idx = heuristic_action_from_context(file_payload, seg_idx, prev_idx, current_yaw, action_values_deg, action_mode)
        current_yaw = apply_action_to_yaw(current_yaw, action_idx, action_values_deg, action_mode)
        yaw_schedule.append(float(current_yaw))
        duration_frames_arr.append(int(file_payload['duration_frames'][seg_idx]))
    return np.asarray(yaw_schedule, dtype=np.float32), np.asarray(duration_frames_arr, dtype=np.int64)


def precompute_baselines(sim_payload, episodes_by_split, reward_env, action_values_deg, action_mode=DEFAULT_ACTION_MODE):
    cache = {}
    for split_name, episodes in episodes_by_split.items():
        for ep in episodes:
            key = baseline_key(ep)
            file_payload = sim_payload['files'][ep.file_id]
            chunk_start = int(file_payload['start_label_frame'][ep.start_seg])
            yaw_zero, duration_arr = no_control_schedule(file_payload, ep)
            zero_metrics = reward_env.evaluate_episode(ep.file_id, chunk_start, duration_arr, yaw_zero)
            zero_oracle = compute_oracle_episode_metrics(file_payload, ep, yaw_zero, duration_arr)
            best_static_oracle, static_tracking = compute_static_episode_baselines(file_payload, ep, duration_arr)
            valid_for_reward = bool(zero_metrics.get('valid_for_reward', True))
            if valid_for_reward:
                yaw_heur, duration_arr2 = heuristic_schedule(file_payload, ep, action_values_deg, action_mode)
                heur_metrics = reward_env.evaluate_episode(ep.file_id, chunk_start, duration_arr2, yaw_heur)
                heur_oracle = compute_oracle_episode_metrics(file_payload, ep, yaw_heur, duration_arr2)
            else:
                heur_metrics = dict(zero_metrics)
                heur_oracle = dict(zero_oracle)
            cache[key] = {
                'valid_for_reward': valid_for_reward,
                'gt_event_count': int(zero_metrics.get('gt_event_count', 0)),
                'no_control': zero_metrics,
                'heuristic': heur_metrics,
                'oracle_no_control': zero_oracle,
                'oracle_heuristic': heur_oracle,
                'oracle_best_static': best_static_oracle,
                'oracle_static_tracking': static_tracking,
            }
    return cache


def load_curriculum_manifest(manifest_path):
    with open(manifest_path, 'r', encoding='utf-8') as f:
        manifest = json.load(f)
    return manifest


def stage_keys_from_sorted_records(sorted_records, stage_values):
    stage_map = {}
    for fraction in stage_values:
        count = int(math.ceil(len(sorted_records) * float(fraction)))
        count = min(max(count, 1), len(sorted_records)) if sorted_records else 0
        stage_map[stage_fraction_key(fraction)] = [rec['episode_key'] for rec in sorted_records[:count]]
    return stage_map


def select_manifest_stage_episodes(manifest, split_name, stage_fraction, available_episodes):
    split_name = str(split_name)
    stage_fraction = float(stage_fraction)
    key = stage_fraction_key(stage_fraction)
    episode_by_key = {episode_key(ep): ep for ep in available_episodes}
    stage_bucket = dict(manifest.get('{}_stage_keys'.format(split_name), {}))
    selected_keys = list(stage_bucket.get(key, []))
    if not selected_keys:
        sorted_keys = list(manifest.get('{}_sorted_episode_keys'.format(split_name), []))
        if sorted_keys:
            count = int(math.ceil(len(sorted_keys) * float(stage_fraction)))
            count = min(max(count, 1), len(sorted_keys))
            selected_keys = list(sorted_keys[:count])
    if not selected_keys and abs(float(stage_fraction) - 1.0) < 1e-6:
        selected_keys = list(manifest.get('{}_sorted_episode_keys'.format(split_name), []))
    if not selected_keys:
        raise ValueError('curriculum manifest에 {} stage {} key가 없습니다.'.format(split_name, key))
    selected_eps = [episode_by_key[k] for k in selected_keys if k in episode_by_key]
    if not selected_eps:
        raise ValueError('curriculum manifest {} stage {}에 대응되는 episode가 없습니다.'.format(split_name, key))
    return selected_eps, selected_keys


def build_curriculum_manifest(args):
    sim_payload = load_simulator(args.simulator_path)
    train_eps = build_episodes(sim_payload, 'train', args.chunk_segments)
    val_eps = build_episodes(sim_payload, 'val', args.chunk_segments)
    difficulty_mode = normalize_difficulty_mode(getattr(args, 'difficulty_mode', DEFAULT_DIFFICULTY_MODE))
    analyzer = EpisodeDifficultyBuilder(teacher_task_id=args.teacher_task_id, difficulty_mode=difficulty_mode)
    records = analyzer.build_records(sim_payload, train_eps + val_eps)
    train_records = sorted([rec for rec in records if rec['split'] == 'train'], key=lambda rec: (float(rec['difficulty_score']), rec['episode_key']))
    val_records = sorted([rec for rec in records if rec['split'] == 'val'], key=lambda rec: (float(rec['difficulty_score']), rec['episode_key']))

    stage_values = parse_csv_floats(args.curriculum_stages) if str(args.curriculum_stages).strip() else list(DEFAULT_CURRICULUM_STAGES)
    if not stage_values:
        stage_values = list(DEFAULT_CURRICULUM_STAGES)
    stage_values = [float(np.clip(val, EPS, 1.0)) for val in stage_values]
    train_stage_keys = stage_keys_from_sorted_records(train_records, stage_values)
    val_stage_keys = stage_keys_from_sorted_records(val_records, stage_values)

    payload = {
        'task': 'task800_curriculum_manifest',
        'teacher_task_id': str(args.teacher_task_id),
        'simulator_path': args.simulator_path,
        'chunk_segments': int(args.chunk_segments),
        'difficulty_mode': difficulty_mode,
        'stage_fractions': [float(x) for x in stage_values],
        'train_episode_count': int(len(train_records)),
        'val_episode_count': int(len(val_records)),
        'difficulty_definition': difficulty_definition_payload(difficulty_mode),
        'train_stage_keys': train_stage_keys,
        'val_stage_keys': val_stage_keys,
        'train_sorted_episode_keys': [rec['episode_key'] for rec in train_records],
        'val_sorted_episode_keys': [rec['episode_key'] for rec in val_records],
        'episodes': records,
    }
    ensure_dir(os.path.dirname(args.output_json))
    with open(args.output_json, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2)
    if args.output_csv:
        with open(args.output_csv, 'w', encoding='utf-8', newline='') as f:
            fieldnames = list(records[0].keys()) if records else ['episode_key']
            flat_rows = []
            for rec in records:
                row = dict(rec)
                row['difficulty_components'] = json.dumps(rec.get('difficulty_components', {}), ensure_ascii=False, sort_keys=True)
                flat_rows.append(row)
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(flat_rows)
    with open(args.output_md, 'w', encoding='utf-8') as f:
        f.write('# Task800 Curriculum Manifest\n\n')
        f.write(f'- simulator_path: `{args.simulator_path}`\n')
        f.write(f'- teacher_task_id: `{str(args.teacher_task_id)}`\n')
        f.write(f'- chunk_segments: `{int(args.chunk_segments)}`\n')
        f.write(f'- difficulty_mode: `{difficulty_mode}`\n')
        f.write(f'- train_episode_count: `{int(len(train_records))}`\n')
        f.write(f'- val_episode_count: `{int(len(val_records))}`\n')
        for key, ep_keys in train_stage_keys.items():
            f.write(f'- easiest_{key}: `{len(ep_keys)}` episodes\n')
        for key, ep_keys in val_stage_keys.items():
            f.write(f'- val_easiest_{key}: `{len(ep_keys)}` episodes\n')
        if train_records:
            easiest = train_records[0]
            hardest = train_records[-1]
            f.write('\n## Train Extremes\n\n')
            f.write(
                '- easiest: `{}` score `{:.6f}` poly `{:.3f}` overlap `{:.3f}` margin `{}` hold_margin `{}`\n'.format(
                    easiest['episode_key'],
                    float(easiest['difficulty_score']),
                    float(easiest['mean_polyphony_active']),
                    float(easiest['same_class_overlap_ratio_active']),
                    easiest['teacher_top1_top2_margin_mean'],
                    easiest['teacher_top1_hold_margin_mean'],
                )
            )
            f.write(
                '- hardest: `{}` score `{:.6f}` poly `{:.3f}` overlap `{:.3f}` margin `{}` hold_margin `{}`\n'.format(
                    hardest['episode_key'],
                    float(hardest['difficulty_score']),
                    float(hardest['mean_polyphony_active']),
                    float(hardest['same_class_overlap_ratio_active']),
                    hardest['teacher_top1_top2_margin_mean'],
                    hardest['teacher_top1_hold_margin_mean'],
                )
            )
    print(json.dumps({'output_json': args.output_json, 'train_episode_count': len(train_records), 'val_episode_count': len(val_records)}, indent=2))


def train_reinforce(args):
    set_seed(args.seed)
    action_mode = normalize_action_mode(getattr(args, 'action_mode', DEFAULT_ACTION_MODE))
    reward_mode = normalize_reward_mode(getattr(args, 'reward_mode', DEFAULT_REWARD_MODE))
    action_values_deg = parse_action_values_deg(
        action_mode,
        delta_actions_deg_text=getattr(args, 'delta_actions_deg', ''),
        absolute_actions_deg_text=getattr(args, 'absolute_actions_deg', ''),
    )
    initial_yaw_mode = normalize_initial_yaw_mode(getattr(args, 'initial_yaw_mode', DEFAULT_INITIAL_YAW_MODE))
    initial_yaw_choices_deg = parse_initial_yaw_choices_deg(getattr(args, 'initial_yaw_choices_deg', ''))
    sim_payload = load_simulator(args.simulator_path)
    warn_if_action_values_outside_state_grid(sim_payload, action_mode, action_values_deg)
    reward_env = ChunkSeldReward(teacher_task_id=args.teacher_task_id, evaluator_job_id=args.evaluator_job_id, device=args.device)
    train_eps_base = build_episodes(sim_payload, 'train', args.chunk_segments)
    val_eps_base = build_episodes(sim_payload, 'val', args.chunk_segments)
    episodes_by_split = {
        'train': expand_episodes_with_initial_yaws(train_eps_base, initial_yaw_choices_deg),
        'val': expand_episodes_with_initial_yaws(val_eps_base, initial_yaw_choices_deg),
    }
    baseline_cache = precompute_baselines(sim_payload, episodes_by_split, reward_env, action_values_deg, action_mode)
    baseline_probe_yaw = float(initial_yaw_choices_deg[0])
    train_eps_valid = [
        ep for ep in train_eps_base
        if baseline_cache[baseline_key(clone_episode_with_initial_yaw(ep, baseline_probe_yaw))].get('valid_for_reward', True)
    ]
    val_eps_valid = [
        ep for ep in val_eps_base
        if baseline_cache[baseline_key(clone_episode_with_initial_yaw(ep, baseline_probe_yaw))].get('valid_for_reward', True)
    ]
    val_eps_eval = assign_initial_yaws(val_eps_valid, initial_yaw_mode, initial_yaw_choices_deg, seed=int(args.seed) + 17, split_name='val_eval')

    curriculum_summary = None
    stage_plan = [{
        'stage_index': 0,
        'stage_fraction': 1.0,
        'epochs': int(args.max_epochs),
        'episodes': list(train_eps_valid),
        'episode_keys': [episode_key(ep) for ep in train_eps_valid],
    }]
    if str(args.curriculum_manifest or '').strip():
        manifest = load_curriculum_manifest(args.curriculum_manifest)
        manifest_sim_path = str(manifest.get('simulator_path', ''))
        manifest_chunk_segments = int(manifest.get('chunk_segments', args.chunk_segments))
        if manifest_sim_path and os.path.abspath(manifest_sim_path) != os.path.abspath(args.simulator_path):
            raise ValueError('curriculum manifest simulator_path가 현재 simulator_path와 다릅니다.')
        if manifest_chunk_segments != int(args.chunk_segments):
            raise ValueError('curriculum manifest chunk_segments({})가 현재 chunk_segments({})와 다릅니다.'.format(manifest_chunk_segments, int(args.chunk_segments)))
        stage_values = parse_csv_floats(args.curriculum_stages) if str(args.curriculum_stages).strip() else [float(x) for x in manifest.get('stage_fractions', list(DEFAULT_CURRICULUM_STAGES))]
        if not stage_values:
            stage_values = list(DEFAULT_CURRICULUM_STAGES)
        stage_epochs = allocate_stage_epochs(args.max_epochs, len(stage_values), explicit=args.stage_epochs)
        train_by_key = {episode_key(ep): ep for ep in train_eps_valid}
        stage_plan = []
        for stage_index, (stage_fraction, epoch_count) in enumerate(zip(stage_values, stage_epochs)):
            stage_key = stage_fraction_key(stage_fraction)
            key_list = list(manifest.get('train_stage_keys', {}).get(stage_key, []))
            if not key_list:
                raise ValueError('curriculum manifest에 train_stage_keys[{}]가 없습니다.'.format(stage_key))
            stage_episodes = [train_by_key[key] for key in key_list if key in train_by_key]
            if not stage_episodes:
                raise ValueError('stage {}에 사용할 train episode가 없습니다.'.format(stage_key))
            stage_plan.append({
                'stage_index': int(stage_index),
                'stage_fraction': float(stage_fraction),
                'epochs': int(epoch_count),
                'episodes': stage_episodes,
                'episode_keys': key_list,
            })
        curriculum_summary = {
            'manifest_path': args.curriculum_manifest,
            'stage_fractions': [float(x) for x in stage_values],
            'stage_epochs': [int(x) for x in stage_epochs],
            'train_stage_episode_counts': [int(len(stage['episodes'])) for stage in stage_plan],
            'invalid_train_episode_count': int(len(train_eps_base) - len(train_eps_valid)),
            'invalid_val_episode_count': int(len(val_eps_base) - len(val_eps_valid)),
        }

    sample_file = sim_payload['files'][train_eps_base[0].file_id]
    sample_state, _ = build_state_vector(sample_file, int(train_eps_base[0].start_seg), math.radians(float(baseline_probe_yaw)), action_zero_idx(action_values_deg), action_values_deg)
    input_dim = int(sample_state.shape[0])
    device = pick_device(args.device)
    policy = RLPolicy(input_dim=input_dim, action_dim=len(action_values_deg), hidden_dim=args.hidden_dim).to(device)
    optimizer = optim.Adam(policy.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    train_rows = []
    best_val = -1e9
    reward_ma = 0.0
    global_epoch = 0
    for stage in stage_plan:
        if int(stage['epochs']) <= 0:
            continue
        for stage_epoch in range(int(stage['epochs'])):
            stage_eps = assign_initial_yaws(
                stage['episodes'],
                initial_yaw_mode,
                initial_yaw_choices_deg,
                seed=int(args.seed) + int(global_epoch),
                split_name='train_stage{}_epoch{}'.format(int(stage['stage_index']), int(stage_epoch)),
            )
            policy.train()
            episode_losses = []
            reward_vals = []
            main_vals = []
            switch_vals = []
            yaw_change_vals = []
            train_oracle_alignment_vals = []
            train_oracle_mae_vals = []
            train_tracking_score_vals = []
            train_static_adv_vals = []
            train_tracking_adv_vals = []
            action_sequences = []
            entropy_vals = []
            train_initial_yaws = []
            for ep in stage_eps:
                cache_entry = baseline_cache[baseline_key(ep)]
                if not cache_entry.get('valid_for_reward', True):
                    continue
                file_payload = sim_payload['files'][ep.file_id]
                roll = rollout_episode(policy, file_payload, ep, action_values_deg, action_mode=action_mode, deterministic=False, device=device)
                chunk_start = int(file_payload['start_label_frame'][ep.start_seg])
                metrics = reward_env.evaluate_episode(ep.file_id, chunk_start, roll['duration_frames_arr'], roll['yaw_schedule'])
                if not metrics.get('valid_for_reward', True):
                    continue
                base = cache_entry['no_control']
                base_oracle = cache_entry['oracle_no_control']
                policy_oracle = compute_oracle_episode_metrics(file_payload, ep, roll['yaw_schedule'], roll['duration_frames_arr'])
                policy_tracking = compute_tracking_episode_metrics(file_payload, ep, roll['yaw_schedule'], roll['duration_frames_arr'])
                reward_terms = compute_reward_terms(
                    reward_mode=reward_mode,
                    base_seld=float(base['SELD']),
                    policy_seld=float(metrics['SELD']),
                    base_oracle=base_oracle,
                    policy_oracle=policy_oracle,
                    best_static_oracle=cache_entry['oracle_best_static'],
                    static_tracking=cache_entry['oracle_static_tracking'],
                    policy_tracking=policy_tracking,
                    oracle_reward_weight=float(args.oracle_reward_weight),
                    chunk_reward_weight=float(args.chunk_reward_weight),
                    static_adv_weight=float(args.static_adv_weight),
                    tracking_reward_weight=float(args.tracking_reward_weight),
                )
                reward_main = float(reward_terms['reward_main'])
                action_ids = np.asarray(roll['action_ids'], dtype=np.int64)
                stats = rollout_stats_from_action_ids(
                    action_ids,
                    roll['yaw_schedule'],
                    action_values_deg,
                    action_mode=action_mode,
                    initial_yaw_rad=math.radians(float(ep.initial_yaw_deg)),
                )
                switch_rate = float(stats['override_rate'])
                avg_yaw_change = math.radians(float(stats['avg_yaw_change_deg']))
                reward_shaping = -float(args.switch_penalty) * switch_rate - float(args.yaw_penalty) * (avg_yaw_change / math.radians(30.0))
                reward = reward_main + reward_shaping
                reward_ma = 0.9 * reward_ma + 0.1 * reward
                advantage = reward - reward_ma
                log_prob_sum = torch.stack(roll['log_probs']).sum()
                entropy_mean = torch.stack(roll['entropies']).mean()
                loss = -(log_prob_sum * torch.tensor(advantage, dtype=torch.float32, device=device)) - float(args.entropy_coef) * entropy_mean
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), float(args.grad_clip))
                optimizer.step()
                episode_losses.append(float(loss.item()))
                reward_vals.append(float(reward))
                main_vals.append(float(reward_main))
                switch_vals.append(switch_rate)
                yaw_change_vals.append(avg_yaw_change)
                train_oracle_alignment_vals.append(float(policy_oracle['mean_alignment']))
                train_oracle_mae_vals.append(float(policy_oracle['mean_target_yaw_mae_deg']))
                train_tracking_score_vals.append(float(policy_tracking['mean_tracking_score']))
                train_static_adv_vals.append(float(reward_terms['static_advantage']))
                train_tracking_adv_vals.append(float(reward_terms['tracking_advantage']))
                entropy_vals.append(float(entropy_mean.detach().cpu().item()))
                action_sequences.append(action_ids)
                train_initial_yaws.append(float(ep.initial_yaw_deg))
            val_summary = evaluate_chunk_policy(
                policy,
                sim_payload,
                val_eps_eval,
                reward_env,
                baseline_cache,
                action_values_deg,
                action_mode=action_mode,
                reward_mode=reward_mode,
                oracle_reward_weight=float(args.oracle_reward_weight),
                chunk_reward_weight=float(args.chunk_reward_weight),
                static_adv_weight=float(args.static_adv_weight),
                tracking_reward_weight=float(args.tracking_reward_weight),
                device=device,
            )
            prefix_stats = summarize_action_prefix_sequences(action_sequences, action_values_deg, action_mode=action_mode)
            train_initial_yaw_hist = {
                str(k): int(v) for k, v in sorted(Counter('{:.6f}'.format(v) for v in train_initial_yaws).items())
            }
            row = {
                'epoch': int(global_epoch),
                'stage_index': int(stage['stage_index']),
                'stage_fraction': float(stage['stage_fraction']),
                'stage_epoch': int(stage_epoch),
                'stage_train_episode_count': int(len(stage_eps)),
                'initial_yaw_mode': initial_yaw_mode,
                'train_initial_yaw_hist': json.dumps(train_initial_yaw_hist, ensure_ascii=False, sort_keys=True),
                'train_loss': float(np.mean(episode_losses)) if episode_losses else 0.0,
                'train_reward': float(np.mean(reward_vals)) if reward_vals else 0.0,
                'train_main_reward': float(np.mean(main_vals)) if main_vals else 0.0,
                'train_switch_rate': float(np.mean(switch_vals)) if switch_vals else 0.0,
                'train_avg_yaw_change_deg': float(np.rad2deg(np.mean(yaw_change_vals))) if yaw_change_vals else 0.0,
                'train_mean_oracle_alignment': mean_or_zero(train_oracle_alignment_vals),
                'train_mean_target_yaw_mae_deg': mean_or_zero(train_oracle_mae_vals),
                'train_mean_tracking_score': mean_or_zero(train_tracking_score_vals),
                'train_mean_static_advantage': mean_or_zero(train_static_adv_vals),
                'train_mean_tracking_advantage': mean_or_zero(train_tracking_adv_vals),
                'train_policy_entropy': mean_or_zero(entropy_vals),
                'train_dominant_first_three_prefix': prefix_stats['dominant_first_three_prefix'],
                'train_dominant_first_three_prefix_rate': float(prefix_stats['dominant_first_three_prefix_rate']),
                'val_reward': float(val_summary['mean_reward']),
                'val_main_reward': float(val_summary['mean_main_reward']),
                'val_policy_seld': float(val_summary['mean_policy_seld']),
                'val_no_control_seld': float(val_summary['mean_no_control_seld']),
                'val_policy_oracle_alignment': float(val_summary['mean_policy_oracle_alignment']),
                'val_no_control_oracle_alignment': float(val_summary['mean_no_control_oracle_alignment']),
                'val_best_static_oracle_alignment': float(val_summary['mean_best_static_oracle_alignment']),
                'val_heuristic_oracle_alignment': float(val_summary['mean_heuristic_oracle_alignment']),
                'val_policy_target_yaw_mae_deg': float(val_summary['mean_policy_target_yaw_mae_deg']),
                'val_policy_tracking_score': float(val_summary['mean_policy_tracking_score']),
                'val_static_tracking_score': float(val_summary['mean_static_tracking_score']),
                'val_static_advantage': float(val_summary['mean_static_advantage']),
                'val_tracking_advantage': float(val_summary['mean_tracking_advantage']),
                'val_policy_entropy': float(val_summary['mean_policy_entropy']),
                'val_dominant_first_three_prefix': val_summary['dominant_first_three_prefix'],
                'val_dominant_first_three_prefix_rate': float(val_summary['dominant_first_three_prefix_rate']),
            }
            train_rows.append(row)
            if float(val_summary['mean_reward']) > best_val:
                best_val = float(val_summary['mean_reward'])
                ckpt = {
                    'state_dict': policy.state_dict(),
                    'input_dim': input_dim,
                    'hidden_dim': int(args.hidden_dim),
                    'action_mode': action_mode,
                    'action_values_deg': list(action_values_deg),
                    'delta_actions_deg': list(action_values_deg) if action_mode == 'delta' else None,
                    'teacher_task_id': str(args.teacher_task_id),
                    'simulator_path': args.simulator_path,
                    'chunk_segments': int(args.chunk_segments),
                    'initial_yaw_mode': initial_yaw_mode,
                    'initial_yaw_choices_deg': list(initial_yaw_choices_deg),
                    'reward_mode': reward_mode,
                    'curriculum_summary': curriculum_summary,
                    'reward_config': {
                        'reward_mode': reward_mode,
                        'oracle_reward_weight': float(args.oracle_reward_weight),
                        'chunk_reward_weight': float(args.chunk_reward_weight),
                        'static_adv_weight': float(args.static_adv_weight),
                        'tracking_reward_weight': float(args.tracking_reward_weight),
                        'switch_penalty': float(args.switch_penalty),
                        'yaw_penalty': float(args.yaw_penalty),
                        'entropy_coef': float(args.entropy_coef),
                    },
                    'best_val_reward': best_val,
                }
                ensure_dir(os.path.dirname(args.checkpoint_path))
                torch.save(ckpt, args.checkpoint_path)
            global_epoch += 1

    ensure_dir(os.path.dirname(args.summary_json))
    summary = {
        'task': 'task800',
        'branch_type': 'rl_only_final_seld_reward',
        'teacher_task_id': str(args.teacher_task_id),
        'simulator_path': args.simulator_path,
        'chunk_segments': int(args.chunk_segments),
        'action_mode': action_mode,
        'action_values_deg': list(action_values_deg),
        'delta_actions_deg': list(action_values_deg) if action_mode == 'delta' else None,
        'initial_yaw_mode': initial_yaw_mode,
        'initial_yaw_choices_deg': list(initial_yaw_choices_deg),
        'reward_mode': reward_mode,
        'train_episode_count': int(len(train_eps_valid)),
        'val_episode_count': int(len(val_eps_eval)),
        'train_episode_count_total': int(len(train_eps_base)),
        'val_episode_count_total': int(len(val_eps_base)),
        'train_file_ids': list(sim_payload.get('train_file_ids', [])),
        'val_file_ids': list(sim_payload.get('val_file_ids', [])),
        'curriculum': curriculum_summary,
        'reward_definition': {
            'main_reward': {
                'chunk_seld': 'no_control_chunk_SELD - policy_chunk_SELD',
                'oracle_only': 'policy_mean_oracle_alignment - no_control_mean_oracle_alignment',
                'oracle_plus_chunk': 'oracle_weight*(policy_alignment - no_control_alignment) + chunk_weight*(no_control_chunk_SELD - policy_chunk_SELD)',
                'oracle_static_tracking': 'static_weight*(policy_alignment - best_static_alignment) + tracking_weight*(policy_tracking_score - static_tracking_score)',
            }[reward_mode],
            'shaping_reward': {
                'switch_penalty': float(args.switch_penalty),
                'yaw_penalty': float(args.yaw_penalty),
            },
            'reward_mode': reward_mode,
            'oracle_reward_weight': float(args.oracle_reward_weight),
            'chunk_reward_weight': float(args.chunk_reward_weight),
            'static_adv_weight': float(args.static_adv_weight),
            'tracking_reward_weight': float(args.tracking_reward_weight),
        },
        'training_rows': train_rows,
        'best_val_reward': float(best_val),
        'checkpoint_path': args.checkpoint_path,
        'val_baseline_preview': evaluate_chunk_policy(
            policy,
            sim_payload,
            val_eps_eval,
            reward_env,
            baseline_cache,
            action_values_deg,
            action_mode=action_mode,
            reward_mode=reward_mode,
            oracle_reward_weight=float(args.oracle_reward_weight),
            chunk_reward_weight=float(args.chunk_reward_weight),
            static_adv_weight=float(args.static_adv_weight),
            tracking_reward_weight=float(args.tracking_reward_weight),
            device=device,
        ),
    }
    with open(args.summary_json, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    with open(args.summary_md, 'w', encoding='utf-8') as f:
        f.write('# Task800 RL-only Chunk REINFORCE\n\n')
        f.write('- branch_type: `rl_only_final_seld_reward`\n')
        f.write(f'- chunk_segments: `{int(args.chunk_segments)}`\n')
        f.write(f'- action_mode: `{action_mode}`\n')
        f.write(f'- action_values_deg: `{list(action_values_deg)}`\n')
        f.write(f'- initial_yaw_mode: `{initial_yaw_mode}`\n')
        f.write(f'- initial_yaw_choices_deg: `{list(initial_yaw_choices_deg)}`\n')
        f.write(f'- reward_mode: `{reward_mode}`\n')
        f.write(f"- main_reward: `{summary['reward_definition']['main_reward']}`\n")
        if curriculum_summary is not None:
            f.write(f"- curriculum_manifest: `{curriculum_summary['manifest_path']}`\n")
            f.write(f"- curriculum_stage_fractions: `{curriculum_summary['stage_fractions']}`\n")
            f.write(f"- curriculum_stage_epochs: `{curriculum_summary['stage_epochs']}`\n")
        f.write(f'- best_val_reward: `{float(best_val):.6f}`\n')
    with open(args.train_csv, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(train_rows[0].keys()) if train_rows else ['epoch'])
        writer.writeheader()
        writer.writerows(train_rows)
    print(json.dumps({'checkpoint_path': args.checkpoint_path, 'best_val_reward': float(best_val), 'train_episode_count': len(train_eps_valid), 'val_episode_count': len(val_eps_eval), 'train_episode_count_total': len(train_eps_base), 'val_episode_count_total': len(val_eps_base), 'action_mode': action_mode, 'action_values_deg': list(action_values_deg), 'initial_yaw_mode': initial_yaw_mode, 'initial_yaw_choices_deg': list(initial_yaw_choices_deg), 'reward_mode': reward_mode}, indent=2))


def evaluate_chunk_policy(
    policy,
    sim_payload,
    episodes,
    reward_env,
    baseline_cache,
    action_values_deg,
    action_mode=DEFAULT_ACTION_MODE,
    reward_mode=DEFAULT_REWARD_MODE,
    oracle_reward_weight=1.0,
    chunk_reward_weight=1.0,
    static_adv_weight=DEFAULT_STATIC_ADV_WEIGHT,
    tracking_reward_weight=DEFAULT_TRACKING_REWARD_WEIGHT,
    device='cpu',
):
    policy.eval()
    reward_mode = normalize_reward_mode(reward_mode)
    rewards = []
    main_rewards = []
    policy_selds = []
    baseline_selds = []
    heuristic_selds = []
    policy_oracle_align = []
    baseline_oracle_align = []
    best_static_oracle_align = []
    heuristic_oracle_align = []
    policy_target_mae = []
    policy_tracking_scores = []
    static_tracking_scores = []
    static_advantages = []
    tracking_advantages = []
    switch_rates = []
    yaw_changes = []
    entropy_vals = []
    action_sequences = []
    hist = np.zeros((len(action_values_deg),), dtype=np.int64)
    skipped_invalid = 0
    eval_initial_yaws = []
    with torch.no_grad():
        for ep in episodes:
            cache_entry = baseline_cache[baseline_key(ep)]
            if not cache_entry.get('valid_for_reward', True):
                skipped_invalid += 1
                continue
            file_payload = sim_payload['files'][ep.file_id]
            roll = rollout_episode(policy, file_payload, ep, action_values_deg, action_mode=action_mode, deterministic=True, device=device)
            chunk_start = int(file_payload['start_label_frame'][ep.start_seg])
            metrics = reward_env.evaluate_episode(ep.file_id, chunk_start, roll['duration_frames_arr'], roll['yaw_schedule'])
            if not metrics.get('valid_for_reward', True):
                skipped_invalid += 1
                continue
            base = cache_entry['no_control']
            heur = cache_entry['heuristic']
            base_oracle = cache_entry['oracle_no_control']
            heur_oracle = cache_entry['oracle_heuristic']
            best_static_oracle = cache_entry['oracle_best_static']
            static_tracking = cache_entry['oracle_static_tracking']
            policy_oracle = compute_oracle_episode_metrics(file_payload, ep, roll['yaw_schedule'], roll['duration_frames_arr'])
            policy_tracking = compute_tracking_episode_metrics(file_payload, ep, roll['yaw_schedule'], roll['duration_frames_arr'])
            reward_terms = compute_reward_terms(
                reward_mode=reward_mode,
                base_seld=float(base['SELD']),
                policy_seld=float(metrics['SELD']),
                base_oracle=base_oracle,
                policy_oracle=policy_oracle,
                best_static_oracle=best_static_oracle,
                static_tracking=static_tracking,
                policy_tracking=policy_tracking,
                oracle_reward_weight=float(oracle_reward_weight),
                chunk_reward_weight=float(chunk_reward_weight),
                static_adv_weight=float(static_adv_weight),
                tracking_reward_weight=float(tracking_reward_weight),
            )
            reward_main = float(reward_terms['reward_main'])
            action_ids = np.asarray(roll['action_ids'], dtype=np.int64)
            stats = rollout_stats_from_action_ids(
                action_ids,
                roll['yaw_schedule'],
                action_values_deg,
                action_mode=action_mode,
                initial_yaw_rad=math.radians(float(ep.initial_yaw_deg)),
            )
            switch_rate = float(stats['override_rate'])
            avg_yaw_change = math.radians(float(stats['avg_yaw_change_deg']))
            rewards.append(reward_main)
            main_rewards.append(reward_main)
            policy_selds.append(float(metrics['SELD']))
            baseline_selds.append(float(base['SELD']))
            heuristic_selds.append(float(heur['SELD']))
            policy_oracle_align.append(float(policy_oracle['mean_alignment']))
            baseline_oracle_align.append(float(base_oracle['mean_alignment']))
            best_static_oracle_align.append(float(best_static_oracle['mean_alignment']))
            heuristic_oracle_align.append(float(heur_oracle['mean_alignment']))
            policy_target_mae.append(float(policy_oracle['mean_target_yaw_mae_deg']))
            policy_tracking_scores.append(float(policy_tracking['mean_tracking_score']))
            static_tracking_scores.append(float(static_tracking['mean_tracking_score']))
            static_advantages.append(float(reward_terms['static_advantage']))
            tracking_advantages.append(float(reward_terms['tracking_advantage']))
            switch_rates.append(switch_rate)
            yaw_changes.append(avg_yaw_change)
            entropy_vals.append(float(torch.stack(roll['entropies']).mean().detach().cpu().item()) if roll['entropies'] else 0.0)
            action_sequences.append(action_ids)
            hist += np.asarray(stats['action_histogram'], dtype=np.int64)
            eval_initial_yaws.append(float(ep.initial_yaw_deg))
    out = {
        'mean_reward': float(np.mean(rewards)) if rewards else 0.0,
        'mean_main_reward': float(np.mean(main_rewards)) if main_rewards else 0.0,
        'mean_policy_seld': float(np.mean(policy_selds)) if policy_selds else 0.0,
        'mean_no_control_seld': float(np.mean(baseline_selds)) if baseline_selds else 0.0,
        'mean_heuristic_seld': float(np.mean(heuristic_selds)) if heuristic_selds else 0.0,
        'mean_policy_oracle_alignment': float(np.mean(policy_oracle_align)) if policy_oracle_align else 0.0,
        'mean_no_control_oracle_alignment': float(np.mean(baseline_oracle_align)) if baseline_oracle_align else 0.0,
        'mean_best_static_oracle_alignment': float(np.mean(best_static_oracle_align)) if best_static_oracle_align else 0.0,
        'mean_heuristic_oracle_alignment': float(np.mean(heuristic_oracle_align)) if heuristic_oracle_align else 0.0,
        'mean_policy_target_yaw_mae_deg': float(np.mean(policy_target_mae)) if policy_target_mae else 0.0,
        'mean_policy_tracking_score': float(np.mean(policy_tracking_scores)) if policy_tracking_scores else 0.0,
        'mean_static_tracking_score': float(np.mean(static_tracking_scores)) if static_tracking_scores else 0.0,
        'mean_static_advantage': float(np.mean(static_advantages)) if static_advantages else 0.0,
        'mean_tracking_advantage': float(np.mean(tracking_advantages)) if tracking_advantages else 0.0,
        'mean_override_rate': float(np.mean(switch_rates)) if switch_rates else 0.0,
        'mean_avg_yaw_change_deg': float(np.rad2deg(np.mean(yaw_changes))) if yaw_changes else 0.0,
        'mean_policy_entropy': mean_or_zero(entropy_vals),
        'action_histogram': hist.astype(int).tolist(),
        'evaluated_episode_count': int(len(policy_selds)),
        'skipped_invalid_episode_count': int(skipped_invalid),
        'initial_yaw_hist': {str(k): int(v) for k, v in sorted(Counter('{:.6f}'.format(v) for v in eval_initial_yaws).items())},
    }
    out.update(summarize_action_prefix_sequences(action_sequences, action_values_deg, action_mode=action_mode))
    return out


def load_policy(checkpoint_path, device='cpu'):
    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    action_mode, action_values_deg = action_config_from_checkpoint(ckpt)
    ckpt['action_mode'] = action_mode
    ckpt['action_values_deg'] = list(action_values_deg)
    model = RLPolicy(ckpt['input_dim'], len(action_values_deg), ckpt['hidden_dim']).to(device)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    return ckpt, model


def write_rollout_csv(
    sim_payload,
    file_ids,
    policy,
    action_values_deg,
    action_mode,
    rollout_dir,
    deterministic=True,
    device='cpu',
    initial_yaw_mode=DEFAULT_INITIAL_YAW_MODE,
    initial_yaw_choices_deg=DEFAULT_INITIAL_YAW_CHOICES_DEG,
    seed=7,
    split_name='eval',
):
    ensure_dir(rollout_dir)
    meta = sim_payload['meta']
    entropy_vals = []
    action_sequences = []
    yaw_sequences = []
    initial_yaw_degs = []
    oracle_align_vals = []
    oracle_mae_vals = []
    tracking_score_vals = []
    for file_id in file_ids:
        file_payload = sim_payload['files'][file_id]
        initial_yaw_deg = resolve_initial_yaw_for_eval(
            file_id,
            initial_yaw_mode,
            initial_yaw_choices_deg,
            seed=seed,
            split_name=split_name,
        )
        current_yaw = math.radians(float(initial_yaw_deg))
        prev_action_idx = action_zero_idx(action_values_deg)
        file_action_ids = []
        file_yaw_schedule = []
        csv_path = os.path.join(rollout_dir, f'{file_id}.csv')
        with open(csv_path, 'w', encoding='utf-8', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['file_id','segment_idx','start_label_frame','start_time_s','duration_frames','initial_yaw_deg','yaw_rad','yaw_deg','yaw_bin','oracle_mode','oracle_update_frames','oracle_slew_deg_per_sec'])
            for local_idx, seg_idx in enumerate(np.asarray(file_payload['segment_idx'], dtype=np.int64).tolist()):
                state_np, prev_idx = build_state_vector(file_payload, int(local_idx), current_yaw, prev_action_idx, action_values_deg)
                state = torch.from_numpy(state_np).unsqueeze(0).to(device)
                with torch.no_grad():
                    logits = policy(state)
                    dist = torch.distributions.Categorical(logits=logits)
                    entropy_vals.append(float(dist.entropy().mean().detach().cpu().item()))
                action_idx = int(torch.argmax(logits, dim=-1).item()) if deterministic else int(dist.sample().item())
                current_yaw = apply_action_to_yaw(current_yaw, action_idx, action_values_deg, action_mode)
                file_action_ids.append(action_idx)
                file_yaw_schedule.append(float(current_yaw))
                writer.writerow([
                    file_id,
                    int(seg_idx),
                    int(file_payload['start_label_frame'][local_idx]),
                    f'{float(file_payload["start_time_s"][local_idx]):.3f}',
                    int(file_payload['duration_frames'][local_idx]),
                    f'{float(initial_yaw_deg):.3f}',
                    f'{float(current_yaw):.6f}',
                    f'{float(math.degrees(current_yaw)):.3f}',
                    int(yaw_deg_to_bin(math.degrees(current_yaw), meta['bin_step_deg'], meta['nb_bins'])),
                    'policy',
                    int(meta['update_frames']),
                    0.0,
                ])
                prev_action_idx = action_idx
        action_sequences.append(file_action_ids)
        yaw_sequences.append(np.asarray(file_yaw_schedule, dtype=np.float32))
        initial_yaw_degs.append(float(initial_yaw_deg))
        ep = EpisodeSpec(
            split=str(split_name),
            file_id=str(file_id),
            start_seg=0,
            end_seg=int(np.asarray(file_payload['segment_idx']).shape[0]),
            seg_indices=np.arange(int(np.asarray(file_payload['segment_idx']).shape[0]), dtype=np.int64),
            initial_yaw_deg=float(initial_yaw_deg),
        )
        oracle_metrics = compute_oracle_episode_metrics(
            file_payload,
            ep,
            np.asarray(file_yaw_schedule, dtype=np.float32),
            np.asarray(file_payload['duration_frames'], dtype=np.int64),
        )
        tracking_metrics = compute_tracking_episode_metrics(
            file_payload,
            ep,
            np.asarray(file_yaw_schedule, dtype=np.float32),
            np.asarray(file_payload['duration_frames'], dtype=np.int64),
        )
        oracle_align_vals.append(float(oracle_metrics['mean_alignment']))
        oracle_mae_vals.append(float(oracle_metrics['mean_target_yaw_mae_deg']))
        tracking_score_vals.append(float(tracking_metrics['mean_tracking_score']))
    stats = aggregate_sequence_stats(action_sequences, yaw_sequences, initial_yaw_degs, action_values_deg, action_mode=action_mode)
    stats['state_policy_entropy'] = mean_or_zero(entropy_vals)
    stats['initial_yaw_hist'] = {str(k): int(v) for k, v in sorted(Counter('{:.6f}'.format(v) for v in initial_yaw_degs).items())}
    stats['mean_oracle_alignment'] = mean_or_zero(oracle_align_vals)
    stats['mean_target_yaw_mae_deg'] = mean_or_zero(oracle_mae_vals)
    stats['mean_tracking_score'] = mean_or_zero(tracking_score_vals)
    return stats


def write_fixed_rollout_csv(
    sim_payload,
    file_ids,
    rollout_dir,
    action_values_deg,
    action_mode=DEFAULT_ACTION_MODE,
    yaw_deg=0.0,
    initial_yaw_mode=DEFAULT_INITIAL_YAW_MODE,
    initial_yaw_choices_deg=DEFAULT_INITIAL_YAW_CHOICES_DEG,
    seed=7,
    split_name='eval',
):
    ensure_dir(rollout_dir)
    meta = sim_payload['meta']
    action_sequences = []
    yaw_sequences = []
    initial_yaw_degs = []
    oracle_align_vals = []
    oracle_mae_vals = []
    tracking_score_vals = []
    zero_idx = action_zero_idx(action_values_deg)
    for file_id in file_ids:
        file_payload = sim_payload['files'][file_id]
        initial_yaw_deg = resolve_initial_yaw_for_eval(
            file_id,
            initial_yaw_mode,
            initial_yaw_choices_deg,
            seed=seed,
            split_name=split_name,
        )
        yaw_rad = math.radians(float(yaw_deg if abs(float(yaw_deg)) > 1e-6 else initial_yaw_deg))
        yaw_bin = int(yaw_deg_to_bin(math.degrees(yaw_rad), meta['bin_step_deg'], meta['nb_bins']))
        file_action_ids = []
        file_yaw_schedule = []
        csv_path = os.path.join(rollout_dir, f'{file_id}.csv')
        with open(csv_path, 'w', encoding='utf-8', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['file_id','segment_idx','start_label_frame','start_time_s','duration_frames','initial_yaw_deg','yaw_rad','yaw_deg','yaw_bin','oracle_mode','oracle_update_frames','oracle_slew_deg_per_sec'])
            for local_idx, seg_idx in enumerate(np.asarray(file_payload['segment_idx'], dtype=np.int64).tolist()):
                writer.writerow([
                    file_id,
                    int(seg_idx),
                    int(file_payload['start_label_frame'][local_idx]),
                    f'{float(file_payload["start_time_s"][local_idx]):.3f}',
                    int(file_payload['duration_frames'][local_idx]),
                    f'{float(initial_yaw_deg):.3f}',
                    f'{float(yaw_rad):.6f}',
                    f'{float(math.degrees(yaw_rad)):.3f}',
                    yaw_bin,
                    'fixed',
                    int(meta['update_frames']),
                    0.0,
                ])
                file_action_ids.append(zero_idx)
                file_yaw_schedule.append(float(yaw_rad))
        action_sequences.append(file_action_ids)
        yaw_sequences.append(np.asarray(file_yaw_schedule, dtype=np.float32))
        initial_yaw_degs.append(float(initial_yaw_deg))
        ep = EpisodeSpec(
            split=str(split_name),
            file_id=str(file_id),
            start_seg=0,
            end_seg=int(np.asarray(file_payload['segment_idx']).shape[0]),
            seg_indices=np.arange(int(np.asarray(file_payload['segment_idx']).shape[0]), dtype=np.int64),
            initial_yaw_deg=float(initial_yaw_deg),
        )
        oracle_metrics = compute_oracle_episode_metrics(
            file_payload,
            ep,
            np.asarray(file_yaw_schedule, dtype=np.float32),
            np.asarray(file_payload['duration_frames'], dtype=np.int64),
        )
        tracking_metrics = compute_tracking_episode_metrics(
            file_payload,
            ep,
            np.asarray(file_yaw_schedule, dtype=np.float32),
            np.asarray(file_payload['duration_frames'], dtype=np.int64),
        )
        oracle_align_vals.append(float(oracle_metrics['mean_alignment']))
        oracle_mae_vals.append(float(oracle_metrics['mean_target_yaw_mae_deg']))
        tracking_score_vals.append(float(tracking_metrics['mean_tracking_score']))
    stats = aggregate_sequence_stats(action_sequences, yaw_sequences, initial_yaw_degs, action_values_deg, action_mode=action_mode)
    stats['state_policy_entropy'] = 0.0
    stats['initial_yaw_hist'] = {str(k): int(v) for k, v in sorted(Counter('{:.6f}'.format(v) for v in initial_yaw_degs).items())}
    stats['mean_oracle_alignment'] = mean_or_zero(oracle_align_vals)
    stats['mean_target_yaw_mae_deg'] = mean_or_zero(oracle_mae_vals)
    stats['mean_tracking_score'] = mean_or_zero(tracking_score_vals)
    return stats


def write_heuristic_rollout_csv(
    sim_payload,
    file_ids,
    rollout_dir,
    action_values_deg,
    action_mode=DEFAULT_ACTION_MODE,
    initial_yaw_mode=DEFAULT_INITIAL_YAW_MODE,
    initial_yaw_choices_deg=DEFAULT_INITIAL_YAW_CHOICES_DEG,
    seed=7,
    split_name='eval',
):
    ensure_dir(rollout_dir)
    meta = sim_payload['meta']
    action_sequences = []
    yaw_sequences = []
    initial_yaw_degs = []
    oracle_align_vals = []
    oracle_mae_vals = []
    tracking_score_vals = []
    for file_id in file_ids:
        file_payload = sim_payload['files'][file_id]
        initial_yaw_deg = resolve_initial_yaw_for_eval(
            file_id,
            initial_yaw_mode,
            initial_yaw_choices_deg,
            seed=seed,
            split_name=split_name,
        )
        current_yaw = math.radians(float(initial_yaw_deg))
        file_action_ids = []
        file_yaw_schedule = []
        csv_path = os.path.join(rollout_dir, f'{file_id}.csv')
        with open(csv_path, 'w', encoding='utf-8', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['file_id','segment_idx','start_label_frame','start_time_s','duration_frames','initial_yaw_deg','yaw_rad','yaw_deg','yaw_bin','oracle_mode','oracle_update_frames','oracle_slew_deg_per_sec'])
            for local_idx, seg_idx in enumerate(np.asarray(file_payload['segment_idx'], dtype=np.int64).tolist()):
                _, prev_idx = build_state_vector(file_payload, int(local_idx), current_yaw, action_zero_idx(action_values_deg), action_values_deg)
                action_idx = heuristic_action_from_context(file_payload, int(local_idx), prev_idx, current_yaw, action_values_deg, action_mode)
                current_yaw = apply_action_to_yaw(current_yaw, action_idx, action_values_deg, action_mode)
                file_action_ids.append(action_idx)
                file_yaw_schedule.append(float(current_yaw))
                writer.writerow([
                    file_id,
                    int(seg_idx),
                    int(file_payload['start_label_frame'][local_idx]),
                    f'{float(file_payload["start_time_s"][local_idx]):.3f}',
                    int(file_payload['duration_frames'][local_idx]),
                    f'{float(initial_yaw_deg):.3f}',
                    f'{float(current_yaw):.6f}',
                    f'{float(math.degrees(current_yaw)):.3f}',
                    int(yaw_deg_to_bin(math.degrees(current_yaw), meta['bin_step_deg'], meta['nb_bins'])),
                    'heuristic',
                    int(meta['update_frames']),
                    0.0,
                ])
        action_sequences.append(file_action_ids)
        yaw_sequences.append(np.asarray(file_yaw_schedule, dtype=np.float32))
        initial_yaw_degs.append(float(initial_yaw_deg))
        ep = EpisodeSpec(
            split=str(split_name),
            file_id=str(file_id),
            start_seg=0,
            end_seg=int(np.asarray(file_payload['segment_idx']).shape[0]),
            seg_indices=np.arange(int(np.asarray(file_payload['segment_idx']).shape[0]), dtype=np.int64),
            initial_yaw_deg=float(initial_yaw_deg),
        )
        oracle_metrics = compute_oracle_episode_metrics(
            file_payload,
            ep,
            np.asarray(file_yaw_schedule, dtype=np.float32),
            np.asarray(file_payload['duration_frames'], dtype=np.int64),
        )
        tracking_metrics = compute_tracking_episode_metrics(
            file_payload,
            ep,
            np.asarray(file_yaw_schedule, dtype=np.float32),
            np.asarray(file_payload['duration_frames'], dtype=np.int64),
        )
        oracle_align_vals.append(float(oracle_metrics['mean_alignment']))
        oracle_mae_vals.append(float(oracle_metrics['mean_target_yaw_mae_deg']))
        tracking_score_vals.append(float(tracking_metrics['mean_tracking_score']))
    stats = aggregate_sequence_stats(action_sequences, yaw_sequences, initial_yaw_degs, action_values_deg, action_mode=action_mode)
    stats['state_policy_entropy'] = 0.0
    stats['initial_yaw_hist'] = {str(k): int(v) for k, v in sorted(Counter('{:.6f}'.format(v) for v in initial_yaw_degs).items())}
    stats['mean_oracle_alignment'] = mean_or_zero(oracle_align_vals)
    stats['mean_target_yaw_mae_deg'] = mean_or_zero(oracle_mae_vals)
    stats['mean_tracking_score'] = mean_or_zero(tracking_score_vals)
    return stats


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
    eval_params['oracle_suffix'] = sanitize_tag(oracle_suffix_tag or f'task800_{subset_tag}')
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
    action_mode, action_values_deg = action_config_from_checkpoint(ckpt)
    initial_yaw_mode = normalize_initial_yaw_mode(ckpt.get('initial_yaw_mode', DEFAULT_INITIAL_YAW_MODE))
    initial_yaw_choices_deg = tuple(float(x) for x in ckpt.get('initial_yaw_choices_deg', list(DEFAULT_INITIAL_YAW_CHOICES_DEG)))
    reward_mode = normalize_reward_mode(ckpt.get('reward_mode', DEFAULT_REWARD_MODE))
    reward_cfg = dict(ckpt.get('reward_config', {}))
    oracle_reward_weight = float(reward_cfg.get('oracle_reward_weight', 1.0))
    chunk_reward_weight = float(reward_cfg.get('chunk_reward_weight', 1.0))
    static_adv_weight = float(reward_cfg.get('static_adv_weight', DEFAULT_STATIC_ADV_WEIGHT))
    tracking_reward_weight = float(reward_cfg.get('tracking_reward_weight', DEFAULT_TRACKING_REWARD_WEIGHT))
    subset_manifest = None
    subset_stage_fraction = None
    if str(getattr(args, 'curriculum_manifest', '') or '').strip():
        subset_manifest = load_curriculum_manifest(args.curriculum_manifest)
        subset_stage_fraction = float(args.eval_stage_fraction)
    rows = []
    summaries = {}
    for split_name in ['smoke'] + (['smallval'] if args.run_smallval else []):
        defaults = default_paths(split_name, args.teacher_task_id)
        sim_payload = load_simulator(defaults['simulator_path'])
        warn_if_action_values_outside_state_grid(sim_payload, action_mode, action_values_deg)
        file_ids = list(sim_payload.get('val_file_ids', []))
        rl_rollout_dir = os.path.join(args.eval_root, split_name, 'rl_rollouts')
        fixed_rollout_dir = os.path.join(args.eval_root, split_name, 'fixed_yaw0_rollouts')
        heuristic_rollout_dir = os.path.join(args.eval_root, split_name, 'heuristic_rollouts')
        feat_cache_root = os.path.join(args.eval_root, split_name, '_feat_label_cache')
        rl_stats = write_rollout_csv(
            sim_payload, file_ids, policy, action_values_deg, action_mode, rl_rollout_dir,
            deterministic=True, device=device, initial_yaw_mode=initial_yaw_mode,
            initial_yaw_choices_deg=initial_yaw_choices_deg, seed=args.seed, split_name=split_name,
        )
        fixed_stats = write_fixed_rollout_csv(
            sim_payload, file_ids, fixed_rollout_dir, action_values_deg,
            action_mode=action_mode, yaw_deg=0.0, initial_yaw_mode=initial_yaw_mode,
            initial_yaw_choices_deg=initial_yaw_choices_deg, seed=args.seed, split_name=split_name,
        )
        heuristic_stats = write_heuristic_rollout_csv(
            sim_payload, file_ids, heuristic_rollout_dir, action_values_deg,
            action_mode=action_mode, initial_yaw_mode=initial_yaw_mode,
            initial_yaw_choices_deg=initial_yaw_choices_deg, seed=args.seed, split_name=split_name,
        )
        rl_induced = evaluate_induced_seld_local(
            rollout_dir=rl_rollout_dir,
            evaluator_task_id=args.teacher_task_id,
            evaluator_job_id=args.evaluator_job_id,
            device=device,
            subset_file_ids=file_ids,
            subset_tag=defaults['subset_name'],
            oracle_suffix_tag=f'task800_rl_{split_name}',
            induced_output_dir=os.path.join(args.eval_root, split_name, 'rl_induced'),
            feat_label_root=feat_cache_root,
        )
        fixed_induced = evaluate_induced_seld_local(
            rollout_dir=fixed_rollout_dir,
            evaluator_task_id=args.teacher_task_id,
            evaluator_job_id=args.evaluator_job_id,
            device=device,
            subset_file_ids=file_ids,
            subset_tag=defaults['subset_name'],
            oracle_suffix_tag=f'task800_fixed_{split_name}',
            induced_output_dir=os.path.join(args.eval_root, split_name, 'fixed_induced'),
            feat_label_root=feat_cache_root,
        )
        heuristic_induced = evaluate_induced_seld_local(
            rollout_dir=heuristic_rollout_dir,
            evaluator_task_id=args.teacher_task_id,
            evaluator_job_id=args.evaluator_job_id,
            device=device,
            subset_file_ids=file_ids,
            subset_tag=defaults['subset_name'],
            oracle_suffix_tag=f'task800_heur_{split_name}',
            induced_output_dir=os.path.join(args.eval_root, split_name, 'heuristic_induced'),
            feat_label_root=feat_cache_root,
        )
        task640_ref = read_ref_summary(defaults['task640v2_ref'])
        task702_ref = read_ref_summary(defaults['task702_ref'])
        task640_seld = extract_seld_scalar(task640_ref)
        task702_seld = extract_seld_scalar(task702_ref)
        row = {
            'split': split_name,
            'rl_seld': float(rl_induced['SELD']),
            'fixed_yaw0_seld': float(fixed_induced['SELD']),
            'heuristic_seld': float(heuristic_induced['SELD']),
            'gap_vs_fixed_yaw0': float(rl_induced['SELD'] - fixed_induced['SELD']),
            'gap_vs_heuristic': float(rl_induced['SELD'] - heuristic_induced['SELD']),
            'task640v2_both_seld': task640_seld,
            'gap_vs_task640v2_both': None if task640_seld is None else float(rl_induced['SELD'] - task640_seld),
            'task702_best_seld': task702_seld,
            'gap_vs_task702_best': None if task702_seld is None else float(rl_induced['SELD'] - task702_seld),
            'gap_vs_lag_prev_teacher': float(rl_induced['gap_to_teacher_SELD']) if rl_induced['gap_to_teacher_SELD'] is not None else None,
            'hold_ratio': float(rl_stats['hold_ratio']),
            'override_rate': float(rl_stats['override_rate']),
            'switch_rate': float(rl_stats['switch_rate']),
            'avg_yaw_change_deg': float(rl_stats['avg_yaw_change_deg']),
            'state_policy_entropy': float(rl_stats.get('state_policy_entropy', 0.0)),
            'initial_yaw_mode': initial_yaw_mode,
            'initial_yaw_choices_deg': list(initial_yaw_choices_deg),
            'reward_mode': reward_mode,
            'rl_oracle_alignment': float(rl_stats.get('mean_oracle_alignment', 0.0)),
            'rl_target_yaw_mae_deg': float(rl_stats.get('mean_target_yaw_mae_deg', 0.0)),
            'rl_tracking_score': float(rl_stats.get('mean_tracking_score', 0.0)),
            'fixed_oracle_alignment': float(fixed_stats.get('mean_oracle_alignment', 0.0)),
            'fixed_tracking_score': float(fixed_stats.get('mean_tracking_score', 0.0)),
            'heuristic_oracle_alignment': float(heuristic_stats.get('mean_oracle_alignment', 0.0)),
            'heuristic_tracking_score': float(heuristic_stats.get('mean_tracking_score', 0.0)),
            'dominant_first_three_prefix': rl_stats.get('dominant_first_three_prefix'),
            'dominant_first_three_prefix_rate': float(rl_stats.get('dominant_first_three_prefix_rate', 0.0)),
            'action_histogram': rl_stats['action_histogram'],
        }
        rows.append(row)
        summaries[split_name] = {
            'rl_induced': rl_induced,
            'fixed_induced': fixed_induced,
            'heuristic_induced': heuristic_induced,
            'rl_rollout_stats': rl_stats,
            'fixed_rollout_stats': fixed_stats,
            'heuristic_rollout_stats': heuristic_stats,
            'shortcut_diagnostics': {
                'rl': {
                    'dominant_first_three_prefix': rl_stats.get('dominant_first_three_prefix'),
                    'dominant_first_three_prefix_rate': float(rl_stats.get('dominant_first_three_prefix_rate', 0.0)),
                    'first_three_prefix_histogram': rl_stats.get('first_three_prefix_histogram', {}),
                    'state_policy_entropy': float(rl_stats.get('state_policy_entropy', 0.0)),
                },
                'fixed_yaw0': {
                    'dominant_first_three_prefix': fixed_stats.get('dominant_first_three_prefix'),
                    'dominant_first_three_prefix_rate': float(fixed_stats.get('dominant_first_three_prefix_rate', 0.0)),
                    'first_three_prefix_histogram': fixed_stats.get('first_three_prefix_histogram', {}),
                },
                'heuristic': {
                    'dominant_first_three_prefix': heuristic_stats.get('dominant_first_three_prefix'),
                    'dominant_first_three_prefix_rate': float(heuristic_stats.get('dominant_first_three_prefix_rate', 0.0)),
                    'first_three_prefix_histogram': heuristic_stats.get('first_three_prefix_histogram', {}),
                },
            },
            'task640v2_ref': task640_ref,
            'task702_ref': task702_ref,
            'comparison_row': row,
        }
        if split_name == 'smallval' and subset_manifest is not None:
            manifest_sim_path = str(subset_manifest.get('simulator_path', ''))
            if manifest_sim_path and os.path.abspath(manifest_sim_path) != os.path.abspath(defaults['simulator_path']):
                raise ValueError('eval curriculum manifest simulator_path가 smallval simulator_path와 다릅니다.')
            manifest_chunk_segments = int(subset_manifest.get('chunk_segments', ckpt.get('chunk_segments', 10)))
            val_eps_all = build_episodes(sim_payload, 'val', manifest_chunk_segments)
            val_eps_all = assign_initial_yaws(
                val_eps_all,
                initial_yaw_mode,
                initial_yaw_choices_deg,
                seed=int(args.seed) + 17,
                split_name='{}_subset_eval'.format(split_name),
            )
            val_eps_subset, val_subset_keys = select_manifest_stage_episodes(
                subset_manifest, 'val', subset_stage_fraction, val_eps_all
            )
            reward_env = ChunkSeldReward(
                teacher_task_id=args.teacher_task_id,
                evaluator_job_id=args.evaluator_job_id,
                device=args.device,
            )
            subset_cache = precompute_baselines(
                sim_payload,
                {'val': val_eps_subset},
                reward_env,
                action_values_deg,
                action_mode,
            )
            subset_summary = evaluate_chunk_policy(
                policy,
                sim_payload,
                val_eps_subset,
                reward_env,
                subset_cache,
                action_values_deg,
                action_mode=action_mode,
                reward_mode=reward_mode,
                oracle_reward_weight=oracle_reward_weight,
                chunk_reward_weight=chunk_reward_weight,
                static_adv_weight=static_adv_weight,
                tracking_reward_weight=tracking_reward_weight,
                device=device,
            )
            subset_payload = {
                'stage_fraction': float(subset_stage_fraction),
                'episode_count': int(len(val_eps_subset)),
                'episode_keys': list(val_subset_keys),
                'difficulty_mode': subset_manifest.get('difficulty_mode'),
                'difficulty_definition': subset_manifest.get('difficulty_definition'),
                'summary': subset_summary,
            }
            summaries[split_name]['chunk_subset_eval'] = subset_payload
            row['chunk_subset_stage_fraction'] = float(subset_stage_fraction)
            row['chunk_subset_episode_count'] = int(len(val_eps_subset))
            row['chunk_subset_policy_seld'] = float(subset_summary['mean_policy_seld'])
            row['chunk_subset_no_control_seld'] = float(subset_summary['mean_no_control_seld'])
            row['chunk_subset_gap_vs_no_control'] = float(
                subset_summary['mean_policy_seld'] - subset_summary['mean_no_control_seld']
            )
    ensure_dir(os.path.dirname(args.summary_json))
    out = {
        'task': 'task800',
        'branch_type': 'rl_only_final_seld_reward',
        'checkpoint_path': args.checkpoint_path,
        'action_mode': action_mode,
        'action_values_deg': list(action_values_deg),
        'delta_actions_deg': list(action_values_deg) if action_mode == 'delta' else None,
        'initial_yaw_mode': initial_yaw_mode,
        'initial_yaw_choices_deg': list(initial_yaw_choices_deg),
        'reward_mode': reward_mode,
        'reward_config': {
            'oracle_reward_weight': oracle_reward_weight,
            'chunk_reward_weight': chunk_reward_weight,
            'static_adv_weight': static_adv_weight,
            'tracking_reward_weight': tracking_reward_weight,
        },
        'summaries': summaries,
        'comparison_rows': rows,
    }
    with open(args.summary_json, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2)
    with open(args.summary_md, 'w', encoding='utf-8') as f:
        f.write('# Task800 RL-only Eval\n\n')
        f.write(f"- action_mode: `{action_mode}`\n")
        f.write(f"- action_values_deg: `{list(action_values_deg)}`\n")
        f.write(f"- initial_yaw_mode: `{initial_yaw_mode}`\n")
        f.write(f"- initial_yaw_choices_deg: `{list(initial_yaw_choices_deg)}`\n")
        f.write(f"- reward_mode: `{reward_mode}`\n")
        for row in rows:
            f.write(
                f"- {row['split']}: RL `{row['rl_seld']:.6f}`, fixed_yaw0 `{row['fixed_yaw0_seld']:.6f}`, "
                f"heuristic `{row['heuristic_seld']:.6f}`, oracle_align `{row['rl_oracle_alignment']:.6f}`, "
                f"tracking `{row['rl_tracking_score']:.6f}`, target_yaw_mae `{row['rl_target_yaw_mae_deg']:.3f}`, gap_vs_task640v2 `{row['gap_vs_task640v2_both']}`, "
                f"dominant_prefix `{row['dominant_first_three_prefix']}`, prefix_rate `{row['dominant_first_three_prefix_rate']:.3f}`\n"
            )
            if row.get('chunk_subset_policy_seld') is not None:
                f.write(
                    f"  chunk_subset(stage={row['chunk_subset_stage_fraction']}): policy `{row['chunk_subset_policy_seld']:.6f}`, "
                    f"no_control `{row['chunk_subset_no_control_seld']:.6f}`, gap `{row['chunk_subset_gap_vs_no_control']:.6f}`\n"
                )
    with open(args.results_csv, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ['split'])
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({'summary_json': args.summary_json, 'rows': rows}, indent=2))


def main():
    parser = argparse.ArgumentParser(description='Task800 RL-only branch')
    sub = parser.add_subparsers(dest='cmd', required=True)

    train = sub.add_parser('train')
    train.add_argument('--teacher-task-id', default='612')
    train.add_argument('--simulator-path', required=True)
    train.add_argument('--evaluator-job-id', default='oracle612')
    train.add_argument('--device', default='auto')
    train.add_argument('--chunk-segments', type=int, default=10)
    train.add_argument('--action-mode', default=DEFAULT_ACTION_MODE, choices=('delta', 'absolute'))
    train.add_argument('--delta-actions-deg', default='-30,-15,0,15,30')
    train.add_argument('--absolute-actions-deg', default='-90,0,90')
    train.add_argument('--initial-yaw-mode', default=DEFAULT_INITIAL_YAW_MODE, choices=('fixed', 'random'))
    train.add_argument('--initial-yaw-choices-deg', default='0')
    train.add_argument('--reward-mode', default=DEFAULT_REWARD_MODE, choices=('chunk_seld', 'oracle_only', 'oracle_plus_chunk', 'oracle_static_tracking'))
    train.add_argument('--oracle-reward-weight', type=float, default=1.0)
    train.add_argument('--chunk-reward-weight', type=float, default=1.0)
    train.add_argument('--static-adv-weight', type=float, default=DEFAULT_STATIC_ADV_WEIGHT)
    train.add_argument('--tracking-reward-weight', type=float, default=DEFAULT_TRACKING_REWARD_WEIGHT)
    train.add_argument('--hidden-dim', type=int, default=128)
    train.add_argument('--max-epochs', type=int, default=3)
    train.add_argument('--lr', type=float, default=1e-3)
    train.add_argument('--weight-decay', type=float, default=1e-4)
    train.add_argument('--entropy-coef', type=float, default=1e-3)
    train.add_argument('--switch-penalty', type=float, default=0.001)
    train.add_argument('--yaw-penalty', type=float, default=0.001)
    train.add_argument('--grad-clip', type=float, default=1.0)
    train.add_argument('--curriculum-manifest', default='')
    train.add_argument('--curriculum-stages', default='0.3,0.6,1.0')
    train.add_argument('--stage-epochs', default='')
    train.add_argument('--checkpoint-path', required=True)
    train.add_argument('--summary-json', required=True)
    train.add_argument('--summary-md', required=True)
    train.add_argument('--train-csv', required=True)
    train.add_argument('--seed', type=int, default=7)

    curriculum = sub.add_parser('build-curriculum')
    curriculum.add_argument('--teacher-task-id', default='612')
    curriculum.add_argument('--simulator-path', required=True)
    curriculum.add_argument('--chunk-segments', type=int, default=10)
    curriculum.add_argument('--difficulty-mode', default=DEFAULT_DIFFICULTY_MODE, choices=('teacher_guided', 'gt_only'))
    curriculum.add_argument('--curriculum-stages', default='0.3,0.6,1.0')
    curriculum.add_argument('--output-json', required=True)
    curriculum.add_argument('--output-md', required=True)
    curriculum.add_argument('--output-csv', default='')

    evalp = sub.add_parser('eval')
    evalp.add_argument('--teacher-task-id', default='612')
    evalp.add_argument('--checkpoint-path', required=True)
    evalp.add_argument('--evaluator-job-id', default='oracle612')
    evalp.add_argument('--device', default='auto')
    evalp.add_argument('--run-smallval', action='store_true')
    evalp.add_argument('--curriculum-manifest', default='')
    evalp.add_argument('--eval-stage-fraction', type=float, default=0.3)
    evalp.add_argument('--eval-root', required=True)
    evalp.add_argument('--summary-json', required=True)
    evalp.add_argument('--summary-md', required=True)
    evalp.add_argument('--results-csv', required=True)
    evalp.add_argument('--seed', type=int, default=7)

    args = parser.parse_args()
    if args.cmd == 'train':
        train_reinforce(args)
    elif args.cmd == 'build-curriculum':
        build_curriculum_manifest(args)
    elif args.cmd == 'eval':
        summarize_eval(args)


if __name__ == '__main__':
    main()
