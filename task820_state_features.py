import math

import numpy as np

from task820_pipeline import build_state_vector, clip_angle_rad_to_range

EPS = 1e-8


def _energy_and_iv(linear_spectra):
    w_ch = linear_spectra[:, :, 0]
    xyz = linear_spectra[:, :, 1:4]
    energy = np.abs(w_ch) ** 2 + (np.abs(xyz) ** 2).sum(-1) / 3.0
    energy = energy.astype(np.float32, copy=False) + EPS
    intensity = np.real(np.conj(w_ch)[:, :, np.newaxis] * xyz).astype(np.float32, copy=False)
    iv = intensity / energy[:, :, np.newaxis]
    return energy, iv


def _rotate_segment_xyz(feature_cls, spec_seg, yaw_rad):
    rotated = np.array(spec_seg, copy=True)
    rotated[:, :, 1:4] = feature_cls._rotate_xyz_by_yaw(rotated[:, :, 1:4], float(yaw_rad))
    return rotated


def _directional_summary(feature_cls, spec_seg, yaw_rad):
    rotated = _rotate_segment_xyz(feature_cls, spec_seg, yaw_rad)
    energy, iv = _energy_and_iv(rotated)
    weight = energy
    weight_sum = float(np.sum(weight)) + EPS

    iv_x = iv[:, :, 0]
    iv_y = iv[:, :, 1]
    iv_z = iv[:, :, 2]
    iv_mag = np.sqrt(np.sum(iv ** 2, axis=-1))

    def wmean(arr):
        return float(np.sum(weight * arr) / weight_sum)

    front_mean = wmean(iv_x)
    front_abs = wmean(np.abs(iv_x))
    side_mean = wmean(iv_y)
    side_abs = wmean(np.abs(iv_y))
    vertical_abs = wmean(np.abs(iv_z))
    concentration = wmean(iv_mag)
    centering = float(front_mean - side_abs)
    asymmetry = float(front_mean / (side_abs + EPS))
    energy_log = float(np.mean(np.log1p(weight)))

    return np.asarray(
        [
            front_mean,
            front_abs,
            side_mean,
            side_abs,
            vertical_abs,
            concentration,
            centering,
            asymmetry,
            energy_log,
        ],
        dtype=np.float32,
    )


def _get_segment_spec(reward_env, file_payload, seg_idx):
    file_id = str(file_payload['file_id'])
    start_label_frame = int(file_payload['start_label_frame'][seg_idx])
    duration_frames = int(file_payload['duration_frames'][seg_idx])
    spec_seg, _ = reward_env._get_segment_spec(file_id, seg_idx, start_label_frame, duration_frames)
    return spec_seg


def _candidate_relative_evidence(reward_env, file_payload, seg_idx, current_yaw_rad, delta_actions_deg):
    feature_cls = reward_env.feature_cls
    spec_seg = _get_segment_spec(reward_env, file_payload, seg_idx)
    feats = []
    for delta_deg in delta_actions_deg:
        cand_yaw = clip_angle_rad_to_range(current_yaw_rad + math.radians(float(delta_deg)), -90.0, 90.0)
        feats.append(_directional_summary(feature_cls, spec_seg, cand_yaw))
    return np.concatenate(feats, axis=0).astype(np.float32, copy=False)


def _candidate_relative_evidence_plus(reward_env, file_payload, seg_idx, current_yaw_rad, delta_actions_deg):
    """State-A+ = candidate evidence plus direct candidate contrasts and current-yaw gains."""
    feature_cls = reward_env.feature_cls
    spec_seg = _get_segment_spec(reward_env, file_payload, seg_idx)
    cand_summaries = []
    for delta_deg in delta_actions_deg:
        cand_yaw = clip_angle_rad_to_range(current_yaw_rad + math.radians(float(delta_deg)), -90.0, 90.0)
        cand_summaries.append(_directional_summary(feature_cls, spec_seg, cand_yaw))
    cand = np.stack(cand_summaries, axis=0).astype(np.float32, copy=False)
    current = _directional_summary(feature_cls, spec_seg, current_yaw_rad).astype(np.float32, copy=False)

    # Keep this intentionally compact and interpretable: these cues directly encode
    # candidate centering, directional concentration, frontal evidence, and asymmetry.
    cue_indices = np.asarray([1, 3, 5, 6, 7], dtype=np.int64)
    selected = cand[:, cue_indices]
    current_selected = current[cue_indices]

    # Adjacent and end-to-end candidate contrasts in action order [-15, 0, +15].
    pairwise = np.concatenate(
        [
            selected[2] - selected[1],  # +15 vs 0
            selected[1] - selected[0],  # 0 vs -15
            selected[2] - selected[0],  # +15 vs -15
        ],
        axis=0,
    )
    improvement = (selected - current_selected[np.newaxis, :]).reshape(-1)
    return np.concatenate([cand.reshape(-1), pairwise, improvement], axis=0).astype(np.float32, copy=False)


def _current_yaw_imbalance(reward_env, file_payload, seg_idx, current_yaw_rad):
    feature_cls = reward_env.feature_cls
    spec_seg = _get_segment_spec(reward_env, file_payload, seg_idx)
    return _directional_summary(feature_cls, spec_seg, current_yaw_rad).astype(np.float32, copy=False)


def _short_temporal_trend(reward_env, file_payload, seg_idx, current_yaw_rad):
    current_summary = _current_yaw_imbalance(reward_env, file_payload, seg_idx, current_yaw_rad)
    if int(seg_idx) <= 0:
        delta = np.zeros_like(current_summary, dtype=np.float32)
        return np.concatenate([current_summary, delta], axis=0).astype(np.float32, copy=False)
    prev_summary = _current_yaw_imbalance(reward_env, file_payload, int(seg_idx) - 1, current_yaw_rad)
    delta = current_summary - prev_summary
    return np.concatenate([current_summary, delta], axis=0).astype(np.float32, copy=False)


def variant_extra_features(variant_name, reward_env, file_payload, seg_idx, current_yaw_rad, delta_actions_deg):
    variant_name = str(variant_name or 'baseline').strip().lower()
    if variant_name == 'baseline':
        return np.zeros((0,), dtype=np.float32)
    if variant_name in ('state_a', 'a', 'candidate_relative'):
        return _candidate_relative_evidence(reward_env, file_payload, seg_idx, current_yaw_rad, delta_actions_deg)
    if variant_name in ('state_aplus', 'state_a_plus', 'aplus', 'a_plus', 'candidate_relative_plus'):
        return _candidate_relative_evidence_plus(reward_env, file_payload, seg_idx, current_yaw_rad, delta_actions_deg)
    if variant_name in ('state_b', 'b', 'imbalance'):
        return _current_yaw_imbalance(reward_env, file_payload, seg_idx, current_yaw_rad)
    if variant_name in ('state_c', 'c', 'trend'):
        return _short_temporal_trend(reward_env, file_payload, seg_idx, current_yaw_rad)
    raise ValueError(f'Unsupported state variant: {variant_name}')


def build_state_vector_variant(variant_name, reward_env, file_payload, seg_idx, current_yaw_rad, prev_delta_action_idx, delta_actions_deg):
    baseline_state, prev_idx = build_state_vector(file_payload, seg_idx, current_yaw_rad, prev_delta_action_idx, delta_actions_deg)
    extra = variant_extra_features(variant_name, reward_env, file_payload, seg_idx, current_yaw_rad, delta_actions_deg)
    if extra.size == 0:
        return baseline_state, prev_idx
    return np.concatenate([baseline_state, extra], axis=0).astype(np.float32, copy=False), prev_idx


def feature_names_for_variant(variant_name, delta_actions_deg):
    base_names = []
    base_names.extend([f'context_{i:03d}' for i in range(104)])
    base_names.extend([f'score_{i}' for i in range(8)])
    base_names.extend([f'prob_{i}' for i in range(8)])
    base_names.extend([
        'curr_yaw_sin',
        'curr_yaw_cos',
        'prev_yaw_sin',
        'prev_yaw_cos',
        'yaw_distance_norm',
        'ambiguity',
        'l3_conf',
    ])
    base_names.extend(['prev_action_m15', 'prev_action_0', 'prev_action_p15'])

    variant_name = str(variant_name or 'baseline').strip().lower()
    summary_fields = [
        'front_mean',
        'front_abs',
        'side_mean',
        'side_abs',
        'vertical_abs',
        'concentration',
        'centering',
        'asymmetry',
        'energy_log',
    ]
    extra_names = []
    if variant_name in ('state_a', 'a', 'candidate_relative'):
        for delta_deg in delta_actions_deg:
            tag = f'cand_{int(round(float(delta_deg))):+d}'
            extra_names.extend([f'{tag}_{field}' for field in summary_fields])
    elif variant_name in ('state_aplus', 'state_a_plus', 'aplus', 'a_plus', 'candidate_relative_plus'):
        for delta_deg in delta_actions_deg:
            tag = f'cand_{int(round(float(delta_deg))):+d}'
            extra_names.extend([f'{tag}_{field}' for field in summary_fields])
        selected_fields = ['front_abs', 'side_abs', 'concentration', 'centering', 'asymmetry']
        extra_names.extend([f'contrast_p15_vs_0_{field}' for field in selected_fields])
        extra_names.extend([f'contrast_0_vs_m15_{field}' for field in selected_fields])
        extra_names.extend([f'contrast_p15_vs_m15_{field}' for field in selected_fields])
        for delta_deg in delta_actions_deg:
            tag = f'improve_{int(round(float(delta_deg))):+d}_vs_current'
            extra_names.extend([f'{tag}_{field}' for field in selected_fields])
    elif variant_name in ('state_b', 'b', 'imbalance'):
        extra_names.extend([f'curr_{field}' for field in summary_fields])
    elif variant_name in ('state_c', 'c', 'trend'):
        extra_names.extend([f'curr_{field}' for field in summary_fields])
        extra_names.extend([f'delta_prev_{field}' for field in summary_fields])
    return base_names + extra_names
