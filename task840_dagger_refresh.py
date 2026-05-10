import argparse
import csv
import json
import math
import os
from types import SimpleNamespace

import numpy as np
import torch

from task820_state_features import build_state_vector_variant
from task830_learner_bakeoff import train_action_scorer
from task830_pipeline import (
    DELTA_ACTIONS_DEG,
    NONZERO_ACTION_IDXS,
    ZERO_ACTION_IDX,
    DenseSeldReward,
    analyze_shortcut_counterfactuals_bandit,
    clip_angle_rad_to_range,
    compute_local_file_metrics,
    default_paths,
    deterministic_initial_yaw_deg,
    ensure_dir,
    evaluate_induced_seld_local,
    extract_seld_scalar,
    histogram_entropy,
    load_bandit_policy,
    load_simulator,
    parse_float_tuple,
    pick_device,
    read_ref_summary,
    set_seed,
    summarize_scalar_list,
    write_policy_rollout_csv_bandit,
)
from task830f_dataset_refresh import (
    concat_payloads,
    compute_task640_local_by_file,
    histogram_l1,
    resolve_path,
    reward_table_for_state,
    subset_original_split,
    summarize_payload,
)

ROOT = '/home/hdavidkim/Audio/ATI_Audio_Prior'
EPS = 1e-8


def near_tie_rate(margins, threshold):
    margins = np.asarray(margins, dtype=np.float32)
    return float(np.mean(margins <= float(threshold)))


def high_margin_rate(margins, threshold):
    margins = np.asarray(margins, dtype=np.float32)
    return float(np.mean(margins >= float(threshold)))


def scorer_action_sample(model, state_vec, device, rollout_mode='sampled', sample_temperature=0.5, rng=None):
    with torch.no_grad():
        scores = model.score_all_actions(torch.from_numpy(state_vec).unsqueeze(0).float().to(device))
        scores_np = scores.cpu().numpy()[0].astype(np.float32, copy=False)
        probs = torch.softmax(scores / max(float(sample_temperature), EPS), dim=-1).cpu().numpy()[0].astype(np.float32, copy=False)
    if rollout_mode == 'greedy':
        action_idx = int(np.argmax(scores_np))
    else:
        rng = np.random.default_rng() if rng is None else rng
        action_idx = int(rng.choice(len(DELTA_ACTIONS_DEG), p=probs))
    return action_idx, scores_np, probs


def collect_refresh_split(
    sim_payload,
    file_ids,
    reward_env,
    model,
    state_variant,
    device,
    seed,
    split_name,
    initial_yaw_choices_deg,
    rollout_mode='sampled',
    sample_temperature=0.5,
):
    rng = np.random.default_rng(int(seed))
    features = []
    reward_tables = []
    best_actions = []
    reward_margins = []
    nonzero_advantages = []
    file_arr = []
    seg_arr = []
    yaw_arr = []
    prev_action_arr = []
    source_action_arr = []
    source_margin_arr = []
    rows = []

    for file_id in file_ids:
        file_payload = sim_payload['files'][file_id]
        current_yaw_deg = deterministic_initial_yaw_deg(
            file_id=file_id,
            seed=seed,
            initial_yaw_choices_deg=initial_yaw_choices_deg,
            split_name=split_name,
        )
        current_yaw_rad = math.radians(float(current_yaw_deg))
        prev_action_idx = int(ZERO_ACTION_IDX)
        nseg = int(np.asarray(file_payload['segment_idx']).shape[0])

        for seg_idx in range(nseg):
            state_vec, _ = build_state_vector_variant(
                state_variant,
                reward_env,
                file_payload,
                int(seg_idx),
                current_yaw_rad,
                prev_action_idx,
                DELTA_ACTIONS_DEG,
            )
            start_label_frame = int(file_payload['start_label_frame'][seg_idx])
            duration_frames = int(file_payload['duration_frames'][seg_idx])
            rewards, best_idx, reward_margin, nonzero_advantage = reward_table_for_state(
                reward_env=reward_env,
                file_id=str(file_id),
                seg_idx=int(seg_idx),
                start_label_frame=start_label_frame,
                duration_frames=duration_frames,
                current_yaw_rad=current_yaw_rad,
            )
            source_action_idx, source_scores, source_probs = scorer_action_sample(
                model=model,
                state_vec=state_vec,
                device=device,
                rollout_mode=rollout_mode,
                sample_temperature=sample_temperature,
                rng=rng,
            )
            source_margin = float(np.partition(source_scores, -1)[-1] - np.partition(source_scores, -2)[-2]) if source_scores.shape[0] > 1 else 0.0
            features.append(state_vec.astype(np.float32, copy=False))
            reward_tables.append(rewards.astype(np.float32, copy=False))
            best_actions.append(int(best_idx))
            reward_margins.append(float(reward_margin))
            nonzero_advantages.append(float(nonzero_advantage))
            file_arr.append(str(file_id))
            seg_arr.append(int(seg_idx))
            yaw_arr.append(float(math.degrees(current_yaw_rad)))
            prev_action_arr.append(int(prev_action_idx))
            source_action_arr.append(int(source_action_idx))
            source_margin_arr.append(float(source_margin))
            rows.append({
                'split': split_name,
                'file': str(file_id),
                'seg_idx': int(seg_idx),
                'current_yaw_deg': float(math.degrees(current_yaw_rad)),
                'prev_action_idx': int(prev_action_idx),
                'source_action_idx': int(source_action_idx),
                'source_margin': float(source_margin),
                'source_prob_m15': float(source_probs[0]),
                'source_prob_0': float(source_probs[1]),
                'source_prob_p15': float(source_probs[2]),
                'source_score_m15': float(source_scores[0]),
                'source_score_0': float(source_scores[1]),
                'source_score_p15': float(source_scores[2]),
                'r_m15': float(rewards[0]),
                'r_0': float(rewards[1]),
                'r_p15': float(rewards[2]),
                'best_action_idx': int(best_idx),
                'reward_margin': float(reward_margin),
                'nonzero_advantage': float(nonzero_advantage),
            })
            current_yaw_rad = clip_angle_rad_to_range(
                current_yaw_rad + math.radians(float(DELTA_ACTIONS_DEG[source_action_idx])),
                -90.0,
                90.0,
            )
            prev_action_idx = int(source_action_idx)

    return {
        'x_state_a': np.stack(features, axis=0).astype(np.float32),
        'reward_table': np.stack(reward_tables, axis=0).astype(np.float32),
        'best_action': np.asarray(best_actions, dtype=np.int64),
        'reward_margin': np.asarray(reward_margins, dtype=np.float32),
        'nonzero_advantage': np.asarray(nonzero_advantages, dtype=np.float32),
        'file_id': np.asarray(file_arr),
        'seg_idx': np.asarray(seg_arr, dtype=np.int64),
        'current_yaw_deg': np.asarray(yaw_arr, dtype=np.float32),
        'prev_action_idx': np.asarray(prev_action_arr, dtype=np.int64),
        'source_action_idx': np.asarray(source_action_arr, dtype=np.int64),
        'source_margin': np.asarray(source_margin_arr, dtype=np.float32),
        'rows': rows,
    }


def save_refresh_summary(summary_path, original_data, refreshed_train, refreshed_val, mixed_train, mixed_val, source_info, mix_strategy):
    original_train_best = original_data['train_best_action'].astype(np.int64)
    original_val_best = original_data['val_best_action'].astype(np.int64)
    original_train_margin = original_data['train_reward_margin'].astype(np.float32)
    original_val_margin = original_data['val_reward_margin'].astype(np.float32)

    summary = {
        'task': 'task840',
        'branch_type': 'dagger_like_closed_loop_aggregated_scorer_bandit',
        'source_policy': source_info,
        'mix_strategy': mix_strategy,
        'original_train': {
            'count': int(original_train_best.shape[0]),
            'best_action_histogram': np.bincount(original_train_best, minlength=len(DELTA_ACTIONS_DEG)).astype(int).tolist(),
            'reward_margin_summary': summarize_scalar_list(original_train_margin),
            'near_tie_rate_tau_1e3': near_tie_rate(original_train_margin, 1e-3),
            'high_margin_rate_tau_1e2': high_margin_rate(original_train_margin, 1e-2),
        },
        'original_val': {
            'count': int(original_val_best.shape[0]),
            'best_action_histogram': np.bincount(original_val_best, minlength=len(DELTA_ACTIONS_DEG)).astype(int).tolist(),
            'reward_margin_summary': summarize_scalar_list(original_val_margin),
            'near_tie_rate_tau_1e3': near_tie_rate(original_val_margin, 1e-3),
            'high_margin_rate_tau_1e2': high_margin_rate(original_val_margin, 1e-2),
        },
        'refreshed_train': summarize_payload(refreshed_train),
        'refreshed_val': summarize_payload(refreshed_val),
        'mixed_train': summarize_payload(mixed_train),
        'mixed_val': summarize_payload(mixed_val),
        'distribution_shift': {
            'train_best_action_hist_l1_original_vs_refreshed': histogram_l1(
                np.bincount(original_train_best, minlength=len(DELTA_ACTIONS_DEG)).astype(int).tolist(),
                np.bincount(refreshed_train['best_action'], minlength=len(DELTA_ACTIONS_DEG)).astype(int).tolist(),
            ),
            'val_best_action_hist_l1_original_vs_refreshed': histogram_l1(
                np.bincount(original_val_best, minlength=len(DELTA_ACTIONS_DEG)).astype(int).tolist(),
                np.bincount(refreshed_val['best_action'], minlength=len(DELTA_ACTIONS_DEG)).astype(int).tolist(),
            ),
            'train_reward_margin_mean_original': float(np.mean(original_train_margin)),
            'train_reward_margin_mean_refreshed': float(np.mean(refreshed_train['reward_margin'])),
            'val_reward_margin_mean_original': float(np.mean(original_val_margin)),
            'val_reward_margin_mean_refreshed': float(np.mean(refreshed_val['reward_margin'])),
            'train_near_tie_rate_original': near_tie_rate(original_train_margin, 1e-3),
            'train_near_tie_rate_refreshed': near_tie_rate(refreshed_train['reward_margin'], 1e-3),
            'val_near_tie_rate_original': near_tie_rate(original_val_margin, 1e-3),
            'val_near_tie_rate_refreshed': near_tie_rate(refreshed_val['reward_margin'], 1e-3),
            'train_high_margin_rate_original': high_margin_rate(original_train_margin, 1e-2),
            'train_high_margin_rate_refreshed': high_margin_rate(refreshed_train['reward_margin'], 1e-2),
            'val_high_margin_rate_original': high_margin_rate(original_val_margin, 1e-2),
            'val_high_margin_rate_refreshed': high_margin_rate(refreshed_val['reward_margin'], 1e-2),
        },
    }
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    return summary


def evaluate_action_scorer_actual(ckpt_path, eval_root, teacher_task_id, evaluator_job_id, device, seed, sampled_seed, sample_temperature, analysis_steps, source_label):
    device = pick_device(device)
    ckpt, model = load_bandit_policy(ckpt_path, device=device)
    state_variant = str(ckpt['state_variant'])
    initial_yaws = (-30.0, 0.0, 30.0)

    fixed_always_ref = read_ref_summary(os.path.join(ROOT, 'policy_eval/task830_bandit_task830c_abstain_soft_state_a_smoke_t612/summary.json'))
    fixed_always_summaries = fixed_always_ref.get('summaries', {}) if fixed_always_ref else {}

    summaries = {}
    rows = []
    file_delta_rows = []

    for split_name in ['smoke', 'smallval']:
        defaults = default_paths(split_name, teacher_task_id)
        sim_payload = load_simulator(defaults['simulator_path'])
        file_ids = list(sim_payload.get('val_file_ids', []))
        feat_cache_root = os.path.join(eval_root, split_name, '_feat_label_cache')
        reward_env = DenseSeldReward(teacher_task_id, evaluator_job_id, device)
        greedy_rollout_dir = os.path.join(eval_root, split_name, 'greedy_rollouts')
        sampled_rollout_dir = os.path.join(eval_root, split_name, 'sampled_rollouts')

        greedy_stats, greedy_per_file = write_policy_rollout_csv_bandit(
            sim_payload, file_ids, model, reward_env, ckpt, state_variant, greedy_rollout_dir,
            initial_yaws, deterministic=True, device=device,
            sample_temperature=1.0, seed=seed, split_name=f'{source_label}_greedy_{split_name}',
        )
        sampled_stats, sampled_per_file = write_policy_rollout_csv_bandit(
            sim_payload, file_ids, model, reward_env, ckpt, state_variant, sampled_rollout_dir,
            initial_yaws, deterministic=False, device=device,
            sample_temperature=sample_temperature, seed=sampled_seed, split_name=f'{source_label}_sampled_{split_name}',
        )

        greedy_induced = evaluate_induced_seld_local(
            rollout_dir=greedy_rollout_dir,
            evaluator_task_id=teacher_task_id,
            evaluator_job_id=evaluator_job_id,
            device=device,
            subset_file_ids=file_ids,
            subset_tag=defaults['subset_name'],
            oracle_suffix_tag=f'{source_label}_greedy_{split_name}',
            induced_output_dir=os.path.join(eval_root, split_name, 'greedy_induced'),
            feat_label_root=feat_cache_root,
        )
        sampled_induced = evaluate_induced_seld_local(
            rollout_dir=sampled_rollout_dir,
            evaluator_task_id=teacher_task_id,
            evaluator_job_id=evaluator_job_id,
            device=device,
            subset_file_ids=file_ids,
            subset_tag=defaults['subset_name'],
            oracle_suffix_tag=f'{source_label}_sampled_{split_name}',
            induced_output_dir=os.path.join(eval_root, split_name, 'sampled_induced'),
            feat_label_root=feat_cache_root,
        )

        task640_ref = read_ref_summary(defaults['task640v2_ref'])
        task702_ref = read_ref_summary(
            os.path.join(ROOT, 'policy_eval/task702_cls_h1_h128_selectorA/smoke/summary.json')
            if split_name == 'smoke' else os.path.join(ROOT, 'policy_eval/task702_cls_h1_h128_selectorA_reval/smallval/summary.json')
        )
        fixed_ref = fixed_always_summaries.get(split_name, {})
        fixed_yaw0_induced = fixed_ref.get('fixed_yaw0_induced', {})
        always_p15_induced = fixed_ref.get('always_p15_induced', {})
        task640_seld = extract_seld_scalar(task640_ref)
        task702_seld = extract_seld_scalar(task702_ref)

        shortcut_analysis = analyze_shortcut_counterfactuals_bandit(
            sim_payload=sim_payload,
            file_ids=file_ids,
            model=model,
            reward_env=reward_env,
            policy_cfg=ckpt,
            state_variant=state_variant,
            initial_yaw_choices_deg=initial_yaws,
            device=device,
            sample_temperature=sample_temperature,
            sampled_seed=sampled_seed,
            split_name=split_name,
            analysis_steps=analysis_steps,
        )

        ref_delta_candidates = [
            os.path.join(ROOT, 'results_l2/task830_bandit/learner_bakeoff_state_a_smoke_t612/learner_bakeoff_file_delta.csv'),
            os.path.join(ROOT, 'policy_eval/task830_bandit_task830e_reg_margin_state_a_smoke_t612/file_delta.csv'),
        ]
        fixed_local_by = {}
        always_local_by = {}
        for path in ref_delta_candidates:
            if os.path.exists(path):
                with open(path, newline='', encoding='utf-8') as f:
                    for row in csv.DictReader(f):
                        if row.get('split') == split_name and row.get('file'):
                            fixed_local_by[row['file']] = float(row.get('fixed_yaw0_seld_local', fixed_local_by.get(row['file'], 0.0)))
                            always_local_by[row['file']] = float(row.get('always_p15_seld_local', always_local_by.get(row['file'], 0.0)))
                if fixed_local_by:
                    break
        task640_local_by = compute_task640_local_by_file(sim_payload, reward_env, split_name, teacher_task_id)
        greedy_local_rows = compute_local_file_metrics(sim_payload, reward_env, greedy_per_file)
        for row in greedy_local_rows:
            file_id = row['file']
            file_delta_rows.append({
                'model': source_label,
                'split': split_name,
                'file': file_id,
                'policy_seld_local': float(row['SELD']),
                'fixed_yaw0_seld_local': fixed_local_by.get(file_id),
                'always_p15_seld_local': always_local_by.get(file_id),
                'task640_seld_local': float(task640_local_by[file_id]['SELD']) if file_id in task640_local_by else None,
                'delta_vs_fixed_yaw0_local': None if file_id not in fixed_local_by else float(row['SELD'] - fixed_local_by[file_id]),
                'delta_vs_always_p15_local': None if file_id not in always_local_by else float(row['SELD'] - always_local_by[file_id]),
                'delta_vs_task640_local': None if file_id not in task640_local_by else float(row['SELD'] - float(task640_local_by[file_id]['SELD'])),
            })

        for policy_mode, induced, stats in [('greedy', greedy_induced, greedy_stats), ('sampled', sampled_induced, sampled_stats)]:
            rows.append({
                'model': source_label,
                'split': split_name,
                'policy_mode': policy_mode,
                'rl_seld': float(induced['SELD']),
                'fixed_yaw0_seld': float(fixed_yaw0_induced.get('SELD')),
                'always_p15_seld': float(always_p15_induced.get('SELD')),
                'gap_vs_fixed_yaw0': float(induced['SELD'] - float(fixed_yaw0_induced.get('SELD'))),
                'gap_vs_always_p15': float(induced['SELD'] - float(always_p15_induced.get('SELD'))),
                'task640v2_both_seld': task640_seld,
                'gap_vs_task640v2_both': None if task640_seld is None else float(induced['SELD'] - task640_seld),
                'task702_best_seld': task702_seld,
                'gap_vs_task702_best': None if task702_seld is None else float(induced['SELD'] - task702_seld),
                'abstain_rate': float(stats.get('abstain_rate', stats['hold_ratio'])),
                'intervene_rate': float(stats.get('intervene_rate', stats['override_rate'])),
                'intervene_precision': float(stats.get('intervene_precision', 0.0)),
                'false_intervention_rate': float(stats.get('false_intervention_rate', 0.0)),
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

        summaries[split_name] = {
            'greedy_induced': greedy_induced,
            'sampled_induced': sampled_induced,
            'greedy_rollout_stats': greedy_stats,
            'sampled_rollout_stats': sampled_stats,
            'shortcut_analysis': shortcut_analysis,
        }

    return {
        'comparison_rows': rows,
        'summaries': summaries,
        'file_delta_rows': file_delta_rows,
    }


def actual_row_wide(summary, model_name):
    row = {'model': model_name}
    for item in summary['comparison_rows']:
        prefix = f"{item['split']}_{item['policy_mode']}"
        row[f'{prefix}_seld'] = item['rl_seld']
        if item['policy_mode'] == 'greedy':
            row[f'{item["split"]}_gap_vs_task640'] = item['gap_vs_task640v2_both']
            row[f'{item["split"]}_gap_vs_task702'] = item['gap_vs_task702_best']
            row[f'{item["split"]}_gap_vs_always_p15'] = item['gap_vs_always_p15']
            row[f'{item["split"]}_gap_vs_fixed_yaw0'] = item['gap_vs_fixed_yaw0']
    return row


def behavior_rows(summary, model_name):
    out = []
    for split_name in ['smoke', 'smallval']:
        for policy_mode in ['greedy', 'sampled']:
            shortcut = summary['summaries'][split_name]['shortcut_analysis'][policy_mode]['cross_yaw_state_dependence']
            row = next(r for r in summary['comparison_rows'] if r['split'] == split_name and r['policy_mode'] == policy_mode)
            out.append({
                'model': model_name,
                'split': split_name,
                'policy_mode': policy_mode,
                'action_histogram': row['action_histogram'],
                'plus15_ratio': float(row['action_histogram'][2] / max(sum(row['action_histogram']), 1)),
                'hold_ratio': float(row['hold_ratio']),
                'abstain_rate': float(row['abstain_rate']),
                'intervene_rate': float(row['intervene_rate']),
                'intervene_precision': float(row['intervene_precision']),
                'false_intervention_rate': float(row['false_intervention_rate']),
                'mean_intervention_gain': float(row['mean_intervention_gain']),
                'same_first_action_across_init_yaws_rate': float(shortcut['same_first_action_across_all_initial_yaws_rate']),
                'same_first_three_prefix_across_init_yaws_rate': float(shortcut['same_first_three_prefix_across_all_initial_yaws_rate']),
                'mean_unique_first_actions_per_file': float(shortcut['mean_unique_first_actions_per_file']),
                'state_policy_entropy': float(row['state_policy_entropy']),
                'prob_margin_mean': float(row['prob_margin_mean']),
                'logit_margin_mean': float(row['logit_margin_mean']),
            })
    return out


def main():
    ap = argparse.ArgumentParser(description='Task840 DAgger-like closed-loop aggregated scorer bandit sanity check')
    ap.add_argument('--teacher-task-id', default='612')
    ap.add_argument('--evaluator-job-id', default='oracle612')
    ap.add_argument('--device', default='auto')
    ap.add_argument('--state-variant', default='state_a')
    ap.add_argument('--dataset-npz', default=os.path.join(ROOT, 'results_l2/task830_bandit/dataset_smoke_t612/dataset.npz'))
    ap.add_argument('--source-checkpoint', default=os.path.join(ROOT, 'results_l2/task830_bandit/learner_bakeoff_state_a_smoke_t612/action_scorer_reg_best.pt'))
    ap.add_argument('--source-summary', default=os.path.join(ROOT, 'policy_eval/task830_bandit_task830e_action_scorer_state_a_smoke_t612_quick/summary.json'))
    ap.add_argument('--source-label', default='action_scorer_reg')
    ap.add_argument('--refresh-rollout-mode', choices=['sampled', 'greedy'], default='sampled')
    ap.add_argument('--refresh-sample-temperature', type=float, default=0.5)
    ap.add_argument('--mix-ratio-refreshed', type=float, default=0.5)
    ap.add_argument('--hidden-dim', type=int, default=128)
    ap.add_argument('--action-embed-dim', type=int, default=8)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--weight-decay', type=float, default=1e-4)
    ap.add_argument('--batch-size', type=int, default=256)
    ap.add_argument('--max-epochs', type=int, default=40)
    ap.add_argument('--sample-temperature', type=float, default=1.0)
    ap.add_argument('--sampled-seed', type=int, default=19)
    ap.add_argument('--analysis-steps', type=int, default=3)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--output-root', default=os.path.join(ROOT, 'results_l2/task830_bandit/task840_dagger_refresh_state_a_smoke_t612'))
    args = ap.parse_args()

    set_seed(args.seed)
    ensure_dir(args.output_root)
    device = pick_device(args.device)
    source_ckpt_path = resolve_path(args.source_checkpoint)
    source_ckpt, source_model = load_bandit_policy(source_ckpt_path, device=device)
    source_model.eval()
    initial_yaw_choices_deg = (-30.0, 0.0, 30.0)

    original_data = np.load(args.dataset_npz, allow_pickle=True)
    smoke_defaults = default_paths('smoke', args.teacher_task_id)
    sim_payload = load_simulator(smoke_defaults['simulator_path'])
    reward_env = DenseSeldReward(args.teacher_task_id, args.evaluator_job_id, args.device)

    refreshed_train = collect_refresh_split(
        sim_payload=sim_payload,
        file_ids=list(sim_payload.get('train_file_ids', [])),
        reward_env=reward_env,
        model=source_model,
        state_variant=args.state_variant,
        device=device,
        seed=args.seed,
        split_name='task840_refresh_train',
        initial_yaw_choices_deg=initial_yaw_choices_deg,
        rollout_mode=args.refresh_rollout_mode,
        sample_temperature=args.refresh_sample_temperature,
    )
    refreshed_val = collect_refresh_split(
        sim_payload=sim_payload,
        file_ids=list(sim_payload.get('val_file_ids', [])),
        reward_env=reward_env,
        model=source_model,
        state_variant=args.state_variant,
        device=device,
        seed=args.seed,
        split_name='task840_refresh_val',
        initial_yaw_choices_deg=initial_yaw_choices_deg,
        rollout_mode=args.refresh_rollout_mode,
        sample_temperature=args.refresh_sample_temperature,
    )

    refreshed_fraction = float(args.mix_ratio_refreshed)
    train_orig_pick = int(round(refreshed_train['best_action'].shape[0] * (1.0 - refreshed_fraction) / max(refreshed_fraction, EPS)))
    val_orig_pick = int(round(refreshed_val['best_action'].shape[0] * (1.0 - refreshed_fraction) / max(refreshed_fraction, EPS)))
    original_train_subset = subset_original_split(original_data, 'train', args.state_variant, train_orig_pick, args.seed + 101)
    original_val_subset = subset_original_split(original_data, 'val', args.state_variant, val_orig_pick, args.seed + 202)
    mixed_train = concat_payloads(refreshed_train, original_train_subset)
    mixed_val = concat_payloads(refreshed_val, original_val_subset)

    source_info = {
        'checkpoint_path': source_ckpt_path,
        'label': args.source_label,
        'objective': str(source_ckpt.get('objective')),
        'state_variant': str(source_ckpt.get('state_variant')),
        'rollout_collection_mode': args.refresh_rollout_mode,
        'rollout_sample_temperature': float(args.refresh_sample_temperature),
        'selection_reason': 'Used learner-bakeoff action_scorer_reg because it is the current best scorer learner on actual quality and still retains some state dependence, whereas task830E reg_margin exposes scorer-margin mismatch but is a less direct test of the scorer learner itself.',
    }

    refresh_summary = save_refresh_summary(
        summary_path=os.path.join(args.output_root, 'task840_refresh_summary.json'),
        original_data=original_data,
        refreshed_train=refreshed_train,
        refreshed_val=refreshed_val,
        mixed_train=mixed_train,
        mixed_val=mixed_val,
        source_info=source_info,
        mix_strategy={
            'name': 'mix50',
            'mix_ratio_refreshed': float(args.mix_ratio_refreshed),
            'reason': 'Kept aggregation conservative so the sanity check isolates dataset shift without overcommitting to a possibly biased refreshed distribution.',
        },
    )

    dataset_npz_out = os.path.join(args.output_root, 'dataset_aggregated_mix50.npz')
    np.savez_compressed(
        dataset_npz_out,
        delta_actions_deg=np.asarray(DELTA_ACTIONS_DEG, dtype=np.float32),
        train_x_state_a=mixed_train['x_state_a'],
        val_x_state_a=mixed_val['x_state_a'],
        train_reward_table=mixed_train['reward_table'],
        val_reward_table=mixed_val['reward_table'],
        train_best_action=mixed_train['best_action'],
        val_best_action=mixed_val['best_action'],
        train_reward_margin=mixed_train['reward_margin'],
        val_reward_margin=mixed_val['reward_margin'],
        train_file_id=mixed_train['file_id'],
        val_file_id=mixed_val['file_id'],
        train_seg_idx=mixed_train['seg_idx'],
        val_seg_idx=mixed_val['seg_idx'],
        train_current_yaw_deg=mixed_train['current_yaw_deg'],
        val_current_yaw_deg=mixed_val['current_yaw_deg'],
        train_prev_action_idx=mixed_train['prev_action_idx'],
        val_prev_action_idx=mixed_val['prev_action_idx'],
    )

    train_args = SimpleNamespace(
        teacher_task_id=args.teacher_task_id,
        state_variant=args.state_variant,
        dataset_npz=dataset_npz_out,
        device=args.device,
        hidden_dim=args.hidden_dim,
        action_embed_dim=args.action_embed_dim,
        lr=args.lr,
        weight_decay=args.weight_decay,
        batch_size=args.batch_size,
        max_epochs=args.max_epochs,
        margin_scale=0.01,
        margin_floor=0.05,
        seed=args.seed,
        scorer_checkpoint=os.path.join(args.output_root, 'round1_action_scorer_reg_best.pt'),
        scorer_train_summary=os.path.join(args.output_root, 'round1_action_scorer_train_summary.json'),
        scorer_train_csv=os.path.join(args.output_root, 'round1_action_scorer_train_log.csv'),
    )
    train_action_scorer(
        args=train_args,
        x_train=mixed_train['x_state_a'],
        reward_train=mixed_train['reward_table'],
        margin_train=mixed_train['reward_margin'],
        x_val=mixed_val['x_state_a'],
        reward_val=mixed_val['reward_table'],
        best_val=mixed_val['best_action'],
    )

    source_actual_summary = read_ref_summary(args.source_summary)
    refreshed_actual_summary = evaluate_action_scorer_actual(
        ckpt_path=train_args.scorer_checkpoint,
        eval_root=os.path.join(ROOT, 'policy_eval/task840_round1_action_scorer_state_a_smoke_t612'),
        teacher_task_id=args.teacher_task_id,
        evaluator_job_id=args.evaluator_job_id,
        device=args.device,
        seed=args.seed,
        sampled_seed=args.sampled_seed,
        sample_temperature=args.sample_temperature,
        analysis_steps=args.analysis_steps,
        source_label='task840_round1_action_scorer',
    )

    actual_rows = [
        actual_row_wide(source_actual_summary, 'source_action_scorer_reg'),
        actual_row_wide(refreshed_actual_summary, 'round1_refreshed_action_scorer_reg'),
    ]
    behavior = behavior_rows(source_actual_summary, 'source_action_scorer_reg') + behavior_rows(refreshed_actual_summary, 'round1_refreshed_action_scorer_reg')

    source_file_delta_path = os.path.join(ROOT, 'results_l2/task830_bandit/learner_bakeoff_state_a_smoke_t612/learner_bakeoff_file_delta.csv')
    source_file_delta = []
    if os.path.exists(source_file_delta_path):
        with open(source_file_delta_path, newline='', encoding='utf-8') as f:
            for row in csv.DictReader(f):
                if row.get('learner') == 'action_scorer_reg':
                    source_file_delta.append({
                        'model': 'source_action_scorer_reg',
                        'split': row['split'],
                        'file': row['file'],
                        'policy_seld_local': row['policy_seld_local'],
                        'fixed_yaw0_seld_local': row['fixed_yaw0_seld_local'],
                        'always_p15_seld_local': row['always_p15_seld_local'],
                        'task640_seld_local': row.get('task640_seld_local'),
                        'delta_vs_fixed_yaw0_local': row['delta_vs_fixed_yaw0_local'],
                        'delta_vs_always_p15_local': row['delta_vs_always_p15_local'],
                        'delta_vs_task640_local': row.get('delta_vs_task640_local'),
                    })
    file_delta_rows = source_file_delta + refreshed_actual_summary['file_delta_rows']

    with open(os.path.join(args.output_root, 'task840_actual.csv'), 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(actual_rows[0].keys()))
        writer.writeheader()
        writer.writerows(actual_rows)
    with open(os.path.join(args.output_root, 'task840_behavior.csv'), 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(behavior[0].keys()))
        writer.writeheader()
        writer.writerows(behavior)
    with open(os.path.join(args.output_root, 'task840_file_delta.csv'), 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(file_delta_rows[0].keys()))
        writer.writeheader()
        writer.writerows(file_delta_rows)

    source_smallval_greedy = next(r for r in source_actual_summary['comparison_rows'] if r['split'] == 'smallval' and r['policy_mode'] == 'greedy')
    round1_smallval_greedy = next(r for r in refreshed_actual_summary['comparison_rows'] if r['split'] == 'smallval' and r['policy_mode'] == 'greedy')
    source_smoke_greedy = next(r for r in source_actual_summary['comparison_rows'] if r['split'] == 'smoke' and r['policy_mode'] == 'greedy')
    round1_smoke_greedy = next(r for r in refreshed_actual_summary['comparison_rows'] if r['split'] == 'smoke' and r['policy_mode'] == 'greedy')

    diagnosis = {
        'task': 'task840',
        'source_policy': source_info,
        'refresh_helped_smallval_greedy': bool(float(round1_smallval_greedy['rl_seld']) < float(source_smallval_greedy['rl_seld']) - 1e-9),
        'refresh_helped_smoke_greedy': bool(float(round1_smoke_greedy['rl_seld']) < float(source_smoke_greedy['rl_seld']) - 1e-9),
        'smallval_greedy_delta': float(round1_smallval_greedy['rl_seld'] - source_smallval_greedy['rl_seld']),
        'smoke_greedy_delta': float(round1_smoke_greedy['rl_seld'] - source_smoke_greedy['rl_seld']),
        'round2_recommended': bool(
            float(round1_smallval_greedy['rl_seld']) < float(source_smallval_greedy['rl_seld']) - 1e-9
            and float(round1_smoke_greedy['rl_seld']) <= float(source_smoke_greedy['rl_seld']) + 0.005
            and next(r for r in behavior if r['model'] == 'round1_refreshed_action_scorer_reg' and r['split'] == 'smallval' and r['policy_mode'] == 'greedy')['same_first_action_across_init_yaws_rate'] < 1.0
        ),
        'continue_recommendation': None,
        'notes': 'Round-2 should only be attempted if round-1 improves actual quality without collapsing to a trivial global shortcut.',
    }
    diagnosis['continue_recommendation'] = (
        'continue_to_round2'
        if diagnosis['round2_recommended']
        else 'stop_after_round1'
    )
    with open(os.path.join(args.output_root, 'task840_overall_diagnosis.json'), 'w', encoding='utf-8') as f:
        json.dump(diagnosis, f, indent=2)

    print(json.dumps({
        'output_root': args.output_root,
        'source_smallval_greedy_seld': float(source_smallval_greedy['rl_seld']),
        'round1_smallval_greedy_seld': float(round1_smallval_greedy['rl_seld']),
        'source_smoke_greedy_seld': float(source_smoke_greedy['rl_seld']),
        'round1_smoke_greedy_seld': float(round1_smoke_greedy['rl_seld']),
    }, indent=2))


if __name__ == '__main__':
    main()
