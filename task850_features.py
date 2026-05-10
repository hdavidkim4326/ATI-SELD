import math

import numpy as np

from task800_pipeline import (
    EPS,
    angular_distance_rad,
    nearest_prev_idx,
    softmax_np,
)


def selector_action_values_from_sim_meta(meta):
    yaw_values = []
    seen = set()
    action_yaw_deg = list(meta.get('task640_action_yaw_deg', []))
    action_is_hold = list(meta.get('task640_action_is_hold', []))
    for yaw_deg, is_hold in zip(action_yaw_deg, action_is_hold):
        if int(is_hold) > 0:
            continue
        val = float(yaw_deg)
        key = round(val, 6)
        if key in seen:
            continue
        seen.add(key)
        yaw_values.append(val)
    if not yaw_values:
        yaw_values = [-90.0, -60.0, -30.0, 0.0, 30.0, 60.0, 90.0]
    return tuple(float(v) for v in yaw_values)


def selector_action_index_from_yaw_rad(yaw_rad, action_values_deg):
    yaw_deg = math.degrees(float(yaw_rad))
    arr = np.asarray(action_values_deg, dtype=np.float32)
    return int(np.argmin(np.abs(arr - float(yaw_deg))))


def selector_action_label(action_idx, action_values_deg):
    value_deg = float(action_values_deg[int(action_idx)])
    if abs(value_deg) < 1e-6:
        return 'yaw0'
    if float(value_deg).is_integer():
        return 'yaw{:+d}'.format(int(value_deg))
    return 'yaw{:+.1f}'.format(value_deg)


def feature_name_list(context_dim, score_dim):
    names = []
    names.extend(['context_{:03d}'.format(idx) for idx in range(int(context_dim))])
    names.extend(['score_{:02d}'.format(idx) for idx in range(int(score_dim))])
    names.extend(['prob_{:02d}'.format(idx) for idx in range(int(score_dim))])
    names.extend([
        'cur_yaw_sin',
        'cur_yaw_cos',
        'quant_yaw_sin',
        'quant_yaw_cos',
        'cur_quant_yaw_dist_norm',
        'best_nonhold_yaw_sin',
        'best_nonhold_yaw_cos',
        'cur_best_nonhold_dist_norm',
        'ambiguity',
        'l3_conf',
        'hold_score',
        'best_nonhold_score',
        'hold_minus_best_nonhold',
        'top1_top2_margin',
        'best_nonhold_prob',
        'score_entropy_norm',
        'prev_gate_flag',
    ])
    return names


def build_step_feature(file_payload, seg_idx, current_yaw_rad, prev_gate_flag=0.0):
    seg_idx = int(seg_idx)
    prev_idx = nearest_prev_idx(file_payload['task640_prev_yaw_rad'], current_yaw_rad)
    context = np.asarray(file_payload['context_table'][seg_idx, prev_idx], dtype=np.float32)
    score = np.asarray(file_payload['score_table'][seg_idx, prev_idx], dtype=np.float32)
    prob = softmax_np(score)

    quant_yaw = float(file_payload['task640_prev_yaw_rad'][prev_idx])
    hold_score = float(score[0]) if score.size else 0.0
    if score.size > 1:
        nonhold_scores = np.asarray(score[1:], dtype=np.float32)
        best_nonhold_local = int(np.argmax(nonhold_scores))
        best_nonhold_score = float(nonhold_scores[best_nonhold_local])
        best_nonhold_action_idx = best_nonhold_local + 1
    else:
        best_nonhold_score = hold_score
        best_nonhold_action_idx = 0
    top_sorted = np.sort(np.asarray(score, dtype=np.float32))[::-1]
    top1 = float(top_sorted[0]) if top_sorted.size else 0.0
    top2 = float(top_sorted[1]) if top_sorted.size > 1 else top1
    prob_best_nonhold = float(prob[best_nonhold_action_idx]) if best_nonhold_action_idx < prob.shape[0] else float(prob[0] if prob.size else 0.0)
    entropy = float(-(prob * np.log(np.clip(prob, EPS, None))).sum() / max(math.log(max(int(prob.shape[0]), 2)), EPS)) if prob.size else 0.0

    if best_nonhold_action_idx > 0:
        yaw_idx = min(max(best_nonhold_action_idx - 1, 0), int(np.asarray(file_payload['task640_prev_yaw_rad']).shape[0]) - 1)
        best_nonhold_yaw = float(file_payload['task640_prev_yaw_rad'][yaw_idx])
    else:
        best_nonhold_yaw = float(current_yaw_rad)

    extras = np.asarray([
        math.sin(float(current_yaw_rad)),
        math.cos(float(current_yaw_rad)),
        math.sin(float(quant_yaw)),
        math.cos(float(quant_yaw)),
        angular_distance_rad(float(current_yaw_rad), float(quant_yaw)) / math.pi,
        math.sin(float(best_nonhold_yaw)),
        math.cos(float(best_nonhold_yaw)),
        angular_distance_rad(float(current_yaw_rad), float(best_nonhold_yaw)) / math.pi,
        float(np.asarray(file_payload['ambiguity'], dtype=np.float32)[seg_idx]),
        float(np.asarray(file_payload['l3_conf'], dtype=np.float32)[seg_idx]),
        hold_score,
        best_nonhold_score,
        hold_score - best_nonhold_score,
        top1 - top2,
        prob_best_nonhold,
        entropy,
        float(prev_gate_flag),
    ], dtype=np.float32)
    feat = np.concatenate([context, score, prob, extras], axis=0).astype(np.float32, copy=False)
    aux = {
        'prev_idx': int(prev_idx),
        'best_nonhold_action_idx': int(best_nonhold_action_idx),
        'best_nonhold_yaw_rad': float(best_nonhold_yaw),
    }
    return feat, aux


def standardize_feature_matrix(mat, mean, std):
    mat = np.asarray(mat, dtype=np.float32)
    mean = np.asarray(mean, dtype=np.float32)
    std = np.asarray(std, dtype=np.float32)
    return ((mat - mean) / np.clip(std, 1e-5, None)).astype(np.float32, copy=False)
