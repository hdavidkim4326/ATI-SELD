import argparse
import csv
import json
import math
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch import optim

from task830_pipeline import (
    ActionConditionedScorerNet,
    DELTA_ACTIONS_DEG,
    NONZERO_ACTION_IDXS,
    ZERO_ACTION_IDX,
    DenseSeldReward,
    analyze_shortcut_counterfactuals_bandit,
    compute_local_file_metrics,
    default_paths,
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

EPS = 1e-8
ROOT = '/home/hdavidkim/Audio/ATI_Audio_Prior'
TAU_CANDIDATES = (0.0, 0.002, 0.005, 0.01, 0.02)


def resolve_path(path):
    if path is None:
        return None
    path = str(path)
    if os.path.isabs(path):
        return path
    return os.path.join(ROOT, path)


def balanced_accuracy(y_true, y_pred, num_classes):
    vals = []
    for cls in range(int(num_classes)):
        mask = y_true == cls
        if np.any(mask):
            vals.append(float(np.mean(y_pred[mask] == cls)))
    return float(np.mean(vals)) if vals else 0.0


def score_to_probs(scores):
    scores = np.asarray(scores, dtype=np.float32)
    scores = scores - np.max(scores, axis=1, keepdims=True)
    exp_scores = np.exp(scores)
    return exp_scores / np.clip(np.sum(exp_scores, axis=1, keepdims=True), EPS, None)


def pairwise_ordering_accuracy(scores, rewards, delta):
    scores = np.asarray(scores, dtype=np.float32)
    rewards = np.asarray(rewards, dtype=np.float32)
    total = 0
    correct = 0
    for i in range(rewards.shape[1]):
        for j in range(i + 1, rewards.shape[1]):
            better_i = rewards[:, i] > rewards[:, j] + float(delta)
            better_j = rewards[:, j] > rewards[:, i] + float(delta)
            if np.any(better_i):
                total += int(np.sum(better_i))
                correct += int(np.sum(scores[better_i, i] > scores[better_i, j]))
            if np.any(better_j):
                total += int(np.sum(better_j))
                correct += int(np.sum(scores[better_j, j] > scores[better_j, i]))
    return float(correct / total) if total > 0 else 0.0


def regression_fit_metrics(scores, reward_table, best_action, rank_delta):
    scores = np.asarray(scores, dtype=np.float32)
    reward_table = np.asarray(reward_table, dtype=np.float32)
    pred = np.argmax(scores, axis=1).astype(np.int64)
    rmse = float(np.sqrt(np.mean((scores - reward_table) ** 2)))
    return {
        'reward_rmse': rmse,
        'true_best_accuracy_argmax': float(np.mean(pred == best_action)),
        'balanced_accuracy_argmax': balanced_accuracy(best_action, pred, reward_table.shape[1]),
        'pairwise_ordering_accuracy': pairwise_ordering_accuracy(scores, reward_table, rank_delta),
    }


def offline_margin_abstain_metrics(scores, reward_table, tau):
    scores = np.asarray(scores, dtype=np.float32)
    reward_table = np.asarray(reward_table, dtype=np.float32)
    zero_scores = scores[:, ZERO_ACTION_IDX]
    nonzero_scores = scores[:, list(NONZERO_ACTION_IDXS)]
    local_best = np.argmax(nonzero_scores, axis=1).astype(np.int64)
    best_nonzero_idx = np.asarray([NONZERO_ACTION_IDXS[idx] for idx in local_best], dtype=np.int64)
    best_nonzero_scores = scores[np.arange(scores.shape[0]), best_nonzero_idx]
    margins = best_nonzero_scores - zero_scores
    chosen = np.where(margins > float(tau), best_nonzero_idx, ZERO_ACTION_IDX).astype(np.int64)
    chosen_reward = reward_table[np.arange(reward_table.shape[0]), chosen]
    keep_reward = reward_table[:, ZERO_ACTION_IDX]
    intervene_mask = chosen != ZERO_ACTION_IDX
    gains = chosen_reward[intervene_mask] - keep_reward[intervene_mask]
    success_mask = gains > EPS
    false_mask = gains <= EPS
    hist = np.bincount(chosen, minlength=reward_table.shape[1]).astype(int).tolist()
    return {
        'tau': float(tau),
        'mean_chosen_reward': float(np.mean(chosen_reward)),
        'intervene_rate': float(np.mean(intervene_mask)),
        'abstain_rate': float(1.0 - np.mean(intervene_mask)),
        'intervene_precision': float(np.mean(success_mask)) if gains.size else 0.0,
        'false_intervention_rate': float(np.mean(false_mask)) if gains.size else 0.0,
        'mean_intervention_gain': float(np.mean(gains)) if gains.size else 0.0,
        'intervention_success_count': int(np.sum(success_mask)),
        'false_intervention_count': int(np.sum(false_mask)),
        'margin_mean': float(np.mean(margins)),
        'margin_std': float(np.std(margins)),
        'margin_p90': float(np.percentile(margins, 90)),
        'action_histogram': hist,
        'plus15_ratio': float(hist[2] / max(int(np.sum(hist)), 1)),
        'hold_ratio': float(hist[1] / max(int(np.sum(hist)), 1)),
    }


def calibration_key(row):
    return (
        float(row['mean_chosen_reward']),
        float(row['intervene_precision']),
        float(row['mean_intervention_gain']),
        -float(row['false_intervention_rate']),
        -float(row['intervene_rate']),
    )


def load_rollout_dir_as_map(rollout_dir):
    rollout_map = {}
    if rollout_dir is None or not os.path.isdir(rollout_dir):
        return rollout_map
    for fn in sorted(os.listdir(rollout_dir)):
        if not fn.endswith('.csv'):
            continue
        yaw_schedule = []
        with open(os.path.join(rollout_dir, fn), newline='', encoding='utf-8') as f:
            for row in csv.DictReader(f):
                yaw_schedule.append(float(row['yaw_rad']))
        rollout_map[fn[:-4]] = {'yaw_schedule': yaw_schedule}
    return rollout_map


def compute_task640_local_by_file(sim_payload, reward_env, split_name, teacher_task_id):
    defaults = default_paths(split_name, teacher_task_id)
    task640_ref = read_ref_summary(defaults['task640v2_ref'])
    rollout_dir = resolve_path(task640_ref.get('rollout_dir')) if task640_ref else None
    rollout_map = load_rollout_dir_as_map(rollout_dir)
    if not rollout_map:
        return {}
    return {row['file']: row for row in compute_local_file_metrics(sim_payload, reward_env, rollout_map)}


def train_variant(args, variant_name, use_rank_aux, x_train, reward_train, x_val, reward_val, best_val):
    device = pick_device(args.device)
    model = ActionConditionedScorerNet(
        input_dim=int(x_train.shape[1]),
        action_dim=reward_train.shape[1],
        hidden_dim=int(args.hidden_dim),
        action_embed_dim=int(args.action_embed_dim),
    ).to(device)
    optimizer = optim.Adam(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))

    reward_mean = float(np.mean(reward_train))
    reward_std = float(np.std(reward_train) + 1e-6)
    target_train = ((reward_train - reward_mean) / reward_std).astype(np.float32)
    target_val = ((reward_val - reward_mean) / reward_std).astype(np.float32)

    x_train_t = torch.from_numpy(x_train).float().to(device)
    x_val_t = torch.from_numpy(x_val).float().to(device)
    y_train_t = torch.from_numpy(target_train).float().to(device)
    reward_train_t = torch.from_numpy(reward_train).float().to(device)
    idxs = np.arange(x_train.shape[0])

    variant_dir = os.path.join(args.output_root, variant_name)
    ensure_dir(variant_dir)
    ckpt_path = os.path.join(variant_dir, 'best.pt')
    train_log_csv = os.path.join(variant_dir, 'train_log.csv')
    train_summary_json = os.path.join(variant_dir, 'train_summary.json')

    best_state = None
    best_key = None
    epoch_rows = []
    for epoch in range(int(args.max_epochs)):
        np.random.shuffle(idxs)
        model.train()
        reg_losses = []
        rank_losses = []
        total_losses = []
        for start in range(0, idxs.shape[0], int(args.batch_size)):
            batch_idx = idxs[start:start + int(args.batch_size)]
            x_batch = x_train_t[batch_idx]
            y_batch = y_train_t[batch_idx]
            reward_batch = reward_train_t[batch_idx]
            pred = model.score_all_actions(x_batch)
            reg_loss = F.mse_loss(pred, y_batch)
            rank_loss = torch.zeros((), dtype=pred.dtype, device=pred.device)
            if use_rank_aux:
                pair_losses = []
                for i in range(reward_batch.shape[1]):
                    for j in range(i + 1, reward_batch.shape[1]):
                        better_i = reward_batch[:, i] > reward_batch[:, j] + float(args.rank_delta)
                        better_j = reward_batch[:, j] > reward_batch[:, i] + float(args.rank_delta)
                        if torch.any(better_i):
                            pair_losses.append(F.softplus(-(pred[better_i, i] - pred[better_i, j])).mean())
                        if torch.any(better_j):
                            pair_losses.append(F.softplus(-(pred[better_j, j] - pred[better_j, i])).mean())
                if pair_losses:
                    rank_loss = torch.stack(pair_losses).mean()
            loss = reg_loss + float(args.rank_loss_weight) * rank_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            reg_losses.append(float(reg_loss.item()))
            rank_losses.append(float(rank_loss.item()))
            total_losses.append(float(loss.item()))

        model.eval()
        with torch.no_grad():
            train_scores_norm = model.score_all_actions(x_train_t).cpu().numpy().astype(np.float32, copy=False)
            val_scores_norm = model.score_all_actions(x_val_t).cpu().numpy().astype(np.float32, copy=False)
        train_scores = train_scores_norm * reward_std + reward_mean
        val_scores = val_scores_norm * reward_std + reward_mean

        fit_train = regression_fit_metrics(train_scores, reward_train, np.argmax(reward_train, axis=1).astype(np.int64), args.rank_delta)
        fit_val = regression_fit_metrics(val_scores, reward_val, best_val, args.rank_delta)
        tau_rows = [offline_margin_abstain_metrics(val_scores, reward_val, tau) for tau in args.tau_candidates]
        best_tau_row = max(tau_rows, key=calibration_key)
        epoch_row = {
            'epoch': int(epoch),
            'train_reg_loss': float(np.mean(reg_losses)) if reg_losses else 0.0,
            'train_rank_loss': float(np.mean(rank_losses)) if rank_losses else 0.0,
            'train_total_loss': float(np.mean(total_losses)) if total_losses else 0.0,
            'val_reward_rmse': float(fit_val['reward_rmse']),
            'val_pairwise_ordering_accuracy': float(fit_val['pairwise_ordering_accuracy']),
            'val_true_best_accuracy_argmax': float(fit_val['true_best_accuracy_argmax']),
            'val_best_tau': float(best_tau_row['tau']),
            'val_mean_chosen_reward': float(best_tau_row['mean_chosen_reward']),
            'val_intervene_precision': float(best_tau_row['intervene_precision']),
            'val_false_intervention_rate': float(best_tau_row['false_intervention_rate']),
            'val_mean_intervention_gain': float(best_tau_row['mean_intervention_gain']),
            'val_intervene_rate': float(best_tau_row['intervene_rate']),
        }
        epoch_rows.append(epoch_row)
        current_key = calibration_key(best_tau_row)
        if best_key is None or current_key > best_key:
            best_key = current_key
            best_state = {
                'state_dict': model.state_dict(),
                'input_dim': int(x_train.shape[1]),
                'hidden_dim': int(args.hidden_dim),
                'action_embed_dim': int(args.action_embed_dim),
                'state_variant': str(args.state_variant),
                'objective': 'scorer_reg_rank' if use_rank_aux else 'scorer_regression',
                'model_kind': 'action_scorer',
                'delta_actions_deg': list(DELTA_ACTIONS_DEG),
                'nonzero_action_indices': list(NONZERO_ACTION_IDXS),
                'reward_target': 'immediate evaluator reward table',
                'teacher_task_id': str(args.teacher_task_id),
                'dataset_npz': str(args.dataset_npz),
                'reward_mean': reward_mean,
                'reward_std': reward_std,
                'rank_delta': float(args.rank_delta),
                'rank_loss_weight': float(args.rank_loss_weight) if use_rank_aux else 0.0,
                'variant_name': variant_name,
                'best_val_tau': float(best_tau_row['tau']),
                'best_val_metrics': best_tau_row,
                'fit_val_metrics': fit_val,
                'task_tag': 'task830e',
                'seed': int(args.seed),
            }
            torch.save(best_state, ckpt_path)

    summary = {
        'task': 'task830e',
        'branch_type': 'scorer_first_abstaining_contextual_bandit_training',
        'variant': variant_name,
        'teacher_task_id': str(args.teacher_task_id),
        'state_variant': str(args.state_variant),
        'dataset_npz': str(args.dataset_npz),
        'checkpoint_path': ckpt_path,
        'objective': best_state['objective'],
        'reward_mean': reward_mean,
        'reward_std': reward_std,
        'rank_delta': float(args.rank_delta),
        'rank_loss_weight': float(args.rank_loss_weight) if use_rank_aux else 0.0,
        'training_rows': epoch_rows,
        'selected_tau': float(best_state['best_val_tau']),
        'selected_val_metrics': best_state['best_val_metrics'],
        'fit_val_metrics': best_state['fit_val_metrics'],
    }
    with open(train_summary_json, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    with open(train_log_csv, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(epoch_rows[0].keys()) if epoch_rows else ['epoch'])
        writer.writeheader()
        writer.writerows(epoch_rows)
    return ckpt_path, summary


def build_tau_sweep_rows(variant_name, scores, reward_table, fit_metrics, tau_candidates, selected_tau):
    rows = []
    for tau in tau_candidates:
        metrics = offline_margin_abstain_metrics(scores, reward_table, tau)
        rows.append({
            'variant': variant_name,
            'tau': float(tau),
            'selected': int(abs(float(tau) - float(selected_tau)) < 1e-12),
            'reward_regression_fit': float(fit_metrics['reward_rmse']),
            'ranking_fit': float(fit_metrics['pairwise_ordering_accuracy']),
            'true_best_accuracy_argmax': float(fit_metrics['true_best_accuracy_argmax']),
            'chosen_reward': float(metrics['mean_chosen_reward']),
            'margin_mean': float(metrics['margin_mean']),
            'margin_std': float(metrics['margin_std']),
            'abstain_rate': float(metrics['abstain_rate']),
            'intervene_rate': float(metrics['intervene_rate']),
            'intervene_precision': float(metrics['intervene_precision']),
            'false_intervention_rate': float(metrics['false_intervention_rate']),
            'mean_intervention_gain': float(metrics['mean_intervention_gain']),
            'plus15_ratio': float(metrics['plus15_ratio']),
            'hold_ratio': float(metrics['hold_ratio']),
        })
    return rows


def evaluate_variant_actual(ckpt_path, variant_name, tau, args):
    device = pick_device(args.device)
    ckpt, model = load_bandit_policy(ckpt_path, device=device)
    ckpt = dict(ckpt)
    ckpt['action_selection_mode'] = 'scorer_margin_abstain'
    ckpt['abstain_threshold'] = float(tau)
    ckpt['nonzero_action_indices'] = list(NONZERO_ACTION_IDXS)
    ckpt['task_tag'] = 'task830e'
    state_variant = str(ckpt['state_variant'])

    fixed_always_ref = read_ref_summary(os.path.join(ROOT, 'policy_eval/task830_bandit_task830c_abstain_soft_state_a_smoke_t612/summary.json'))
    task820_ref = read_ref_summary(os.path.join(ROOT, 'policy_eval/task820_rlonly_task820_smoke_t612/summary.json'))
    ref_summaries = fixed_always_ref.get('summaries', {}) if fixed_always_ref else {}
    fixed_always_file_delta = list(csv.DictReader(open(os.path.join(ROOT, 'policy_eval/task830_bandit_task830_soft_state_a_smoke_t612/file_delta.csv'), newline='', encoding='utf-8')))

    rows = []
    summaries = {}
    file_delta_rows = []
    eval_root = os.path.join(ROOT, f'policy_eval/task830_bandit_task830e_{variant_name}_state_a_smoke_t612')
    initial_yaws = tuple(float(v) for v in parse_float_tuple(args.initial_yaw_choices_deg))

    for split_name in ['smoke', 'smallval']:
        defaults = default_paths(split_name, args.teacher_task_id)
        sim_payload = load_simulator(defaults['simulator_path'])
        file_ids = list(sim_payload.get('val_file_ids', []))
        feat_cache_root = os.path.join(eval_root, split_name, '_feat_label_cache')
        reward_env = DenseSeldReward(args.teacher_task_id, args.evaluator_job_id, device)
        greedy_rollout_dir = os.path.join(eval_root, split_name, 'greedy_rollouts')
        sampled_rollout_dir = os.path.join(eval_root, split_name, 'sampled_rollouts')
        greedy_stats, greedy_per_file = write_policy_rollout_csv_bandit(
            sim_payload, file_ids, model, reward_env, ckpt, state_variant, greedy_rollout_dir,
            initial_yaws, deterministic=True, device=device,
            sample_temperature=1.0, seed=args.seed, split_name=f'{variant_name}_greedy_{split_name}',
        )
        sampled_stats, sampled_per_file = write_policy_rollout_csv_bandit(
            sim_payload, file_ids, model, reward_env, ckpt, state_variant, sampled_rollout_dir,
            initial_yaws, deterministic=False, device=device,
            sample_temperature=args.sample_temperature, seed=args.sampled_seed, split_name=f'{variant_name}_sampled_{split_name}',
        )
        greedy_induced = evaluate_induced_seld_local(
            rollout_dir=greedy_rollout_dir,
            evaluator_task_id=args.teacher_task_id,
            evaluator_job_id=args.evaluator_job_id,
            device=device,
            subset_file_ids=file_ids,
            subset_tag=defaults['subset_name'],
            oracle_suffix_tag=f'task830e_{variant_name}_greedy_{split_name}',
            induced_output_dir=os.path.join(eval_root, split_name, 'greedy_induced'),
            feat_label_root=feat_cache_root,
        )
        sampled_induced = evaluate_induced_seld_local(
            rollout_dir=sampled_rollout_dir,
            evaluator_task_id=args.teacher_task_id,
            evaluator_job_id=args.evaluator_job_id,
            device=device,
            subset_file_ids=file_ids,
            subset_tag=defaults['subset_name'],
            oracle_suffix_tag=f'task830e_{variant_name}_sampled_{split_name}',
            induced_output_dir=os.path.join(eval_root, split_name, 'sampled_induced'),
            feat_label_root=feat_cache_root,
        )
        ref_split = ref_summaries.get(split_name, {})
        fixed_yaw0_induced = ref_split.get('fixed_yaw0_induced', {})
        always_p15_induced = ref_split.get('always_p15_induced', {})
        task640_ref = read_ref_summary(defaults['task640v2_ref'])
        task702_ref = read_ref_summary(
            os.path.join(ROOT, 'policy_eval/task702_cls_h1_h128_selectorA/smoke/summary.json')
            if split_name == 'smoke' else os.path.join(ROOT, 'policy_eval/task702_cls_h1_h128_selectorA_reval/smallval/summary.json')
        )
        task640_seld = extract_seld_scalar(task640_ref)
        task702_seld = extract_seld_scalar(task702_ref)
        task820_seld = None
        if task820_ref and split_name in task820_ref.get('summaries', {}):
            task820_seld = float(task820_ref['summaries'][split_name]['greedy_induced']['SELD'])
        shortcut_analysis = analyze_shortcut_counterfactuals_bandit(
            sim_payload=sim_payload,
            file_ids=file_ids,
            model=model,
            reward_env=reward_env,
            policy_cfg=ckpt,
            state_variant=state_variant,
            initial_yaw_choices_deg=initial_yaws,
            device=device,
            sample_temperature=args.sample_temperature,
            sampled_seed=args.sampled_seed,
            split_name=split_name,
            analysis_steps=args.analysis_steps,
        )

        task640_local_by = compute_task640_local_by_file(sim_payload, reward_env, split_name, args.teacher_task_id)
        ref_delta_rows = [r for r in fixed_always_file_delta if r['split'] == split_name]
        fixed_local_by = {r['file']: float(r['fixed_yaw0_seld_local']) for r in ref_delta_rows}
        always_local_by = {r['file']: float(r['always_p15_seld_local']) for r in ref_delta_rows}
        greedy_local_rows = compute_local_file_metrics(sim_payload, reward_env, greedy_per_file)
        for row in greedy_local_rows:
            file_id = row['file']
            item = {
                'variant': variant_name,
                'split': split_name,
                'file': file_id,
                'policy_seld_local': float(row['SELD']),
                'fixed_yaw0_seld_local': fixed_local_by.get(file_id),
                'always_p15_seld_local': always_local_by.get(file_id),
                'task640_seld_local': float(task640_local_by[file_id]['SELD']) if file_id in task640_local_by else None,
                'delta_vs_fixed_yaw0_local': None if file_id not in fixed_local_by else float(row['SELD'] - fixed_local_by[file_id]),
                'delta_vs_always_p15_local': None if file_id not in always_local_by else float(row['SELD'] - always_local_by[file_id]),
                'delta_vs_task640_local': None if file_id not in task640_local_by else float(row['SELD'] - float(task640_local_by[file_id]['SELD'])),
            }
            file_delta_rows.append(item)

        for policy_mode, induced, stats in [('greedy', greedy_induced, greedy_stats), ('sampled', sampled_induced, sampled_stats)]:
            rows.append({
                'variant': variant_name,
                'tau': float(tau),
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

        summaries[split_name] = {
            'greedy_induced': greedy_induced,
            'sampled_induced': sampled_induced,
            'fixed_yaw0_induced': fixed_yaw0_induced,
            'always_p15_induced': always_p15_induced,
            'greedy_rollout_stats': greedy_stats,
            'sampled_rollout_stats': sampled_stats,
            'shortcut_analysis': shortcut_analysis,
            'file_level_local_delta': [r for r in file_delta_rows if r['split'] == split_name],
        }

    summary = {
        'task': 'task830e',
        'branch_type': 'scorer_first_abstaining_contextual_bandit_eval',
        'variant': variant_name,
        'checkpoint_path': ckpt_path,
        'state_variant': state_variant,
        'objective': str(ckpt.get('objective')),
        'model_kind': str(ckpt.get('model_kind')),
        'selected_tau': float(tau),
        'summaries': summaries,
        'comparison_rows': rows,
    }
    with open(os.path.join(eval_root, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(eval_root, 'results.csv'), 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with open(os.path.join(eval_root, 'file_delta.csv'), 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(file_delta_rows[0].keys()))
        writer.writeheader()
        writer.writerows(file_delta_rows)
    return summary


def actual_rows_wide(summary):
    out = {}
    for row in summary['comparison_rows']:
        key = row['variant']
        out.setdefault(key, {'variant': key, 'tau': summary['selected_tau']})
        prefix = f"{row['split']}_{row['policy_mode']}"
        out[key][f'{prefix}_seld'] = row['rl_seld']
        if row['policy_mode'] == 'greedy':
            out[key][f'{row["split"]}_gap_vs_task640'] = row['gap_vs_task640v2_both']
            out[key][f'{row["split"]}_gap_vs_task702'] = row['gap_vs_task702_best']
            out[key][f'{row["split"]}_gap_vs_always_p15'] = row['gap_vs_always_p15']
            out[key][f'{row["split"]}_gap_vs_fixed_yaw0'] = row['gap_vs_fixed_yaw0']
    return list(out.values())


def main():
    ap = argparse.ArgumentParser(description='Task830E scorer-first abstaining learner')
    ap.add_argument('--teacher-task-id', default='612')
    ap.add_argument('--evaluator-job-id', default='oracle612')
    ap.add_argument('--dataset-npz', default=os.path.join(ROOT, 'results_l2/task830_bandit/dataset_smoke_t612/dataset.npz'))
    ap.add_argument('--state-variant', default='state_a')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--hidden-dim', type=int, default=128)
    ap.add_argument('--action-embed-dim', type=int, default=8)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--weight-decay', type=float, default=1e-4)
    ap.add_argument('--batch-size', type=int, default=256)
    ap.add_argument('--max-epochs', type=int, default=40)
    ap.add_argument('--rank-delta', type=float, default=0.005)
    ap.add_argument('--rank-loss-weight', type=float, default=0.5)
    ap.add_argument('--tau-candidates', default=','.join(str(v) for v in TAU_CANDIDATES))
    ap.add_argument('--sample-temperature', type=float, default=1.0)
    ap.add_argument('--sampled-seed', type=int, default=19)
    ap.add_argument('--analysis-steps', type=int, default=3)
    ap.add_argument('--initial-yaw-choices-deg', default='-30,0,30')
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--output-root', default=os.path.join(ROOT, 'results_l2/task830_bandit/task830e_scorer_abstain_state_a_smoke_t612'))
    args = ap.parse_args()

    args.tau_candidates = tuple(float(v) for v in parse_float_tuple(args.tau_candidates))
    set_seed(args.seed)
    ensure_dir(args.output_root)

    data = np.load(args.dataset_npz, allow_pickle=True)
    x_train = data[f'train_x_{args.state_variant}'].astype(np.float32)
    x_val = data[f'val_x_{args.state_variant}'].astype(np.float32)
    reward_train = data['train_reward_table'].astype(np.float32)
    reward_val = data['val_reward_table'].astype(np.float32)
    best_val = data['val_best_action'].astype(np.int64)

    variant_specs = [
        ('reg_margin', False),
        ('reg_rank_margin', True),
    ]

    offline_rows = []
    actual_rows = []
    abstention_rows = []
    shortcut_rows = []
    file_delta_rows = []
    variant_summaries = {}
    reference_paths = {
        'task830_soft': os.path.join(ROOT, 'policy_eval/task830_bandit_task830_soft_state_a_smoke_t612/summary.json'),
        'task830_hard': os.path.join(ROOT, 'policy_eval/task830_bandit_task830_hard_state_a_smoke_t612/summary.json'),
        'task830b_hard_cb': os.path.join(ROOT, 'policy_eval/task830_bandit_task830b_hard_cb_state_a_smoke_t612/summary.json'),
        'task830b_hard_cbym': os.path.join(ROOT, 'policy_eval/task830_bandit_task830b_hard_cbym_state_a_smoke_t612/summary.json'),
        'task830b_hard_hybrid': os.path.join(ROOT, 'policy_eval/task830_bandit_task830b_hard_hybrid_state_a_smoke_t612/summary.json'),
        'task830c_abstain_soft': os.path.join(ROOT, 'policy_eval/task830_bandit_task830c_abstain_soft_state_a_smoke_t612/summary.json'),
        'task830d_calibrated_margin_gate': os.path.join(ROOT, 'policy_eval/task830_bandit_task830d_calibrated_margin_gate_state_a_smoke_t612_quick/summary.json'),
        'learner_bakeoff_action_scorer': os.path.join(ROOT, 'policy_eval/task830_bandit_task830e_action_scorer_state_a_smoke_t612_quick/summary.json'),
    }
    references = {name: read_ref_summary(path) for name, path in reference_paths.items()}

    for variant_name, use_rank_aux in variant_specs:
        ckpt_path, train_summary = train_variant(args, variant_name, use_rank_aux, x_train, reward_train, x_val, reward_val, best_val)
        ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        model = ActionConditionedScorerNet(
            ckpt['input_dim'], len(ckpt['delta_actions_deg']), ckpt['hidden_dim'], ckpt.get('action_embed_dim', 8)
        )
        model.load_state_dict(ckpt['state_dict'])
        model.eval()
        with torch.no_grad():
            scores_val_norm = model.score_all_actions(torch.from_numpy(x_val).float()).cpu().numpy().astype(np.float32, copy=False)
        scores_val = scores_val_norm * float(ckpt['reward_std']) + float(ckpt['reward_mean'])
        fit_val = regression_fit_metrics(scores_val, reward_val, best_val, args.rank_delta)
        offline_rows.extend(build_tau_sweep_rows(variant_name, scores_val, reward_val, fit_val, args.tau_candidates, ckpt['best_val_tau']))

        actual_summary = evaluate_variant_actual(ckpt_path, variant_name, ckpt['best_val_tau'], args)
        variant_summaries[variant_name] = {
            'train_summary': train_summary,
            'actual_summary': actual_summary,
        }
        actual_rows.extend(actual_rows_wide(actual_summary))
        for row in actual_summary['comparison_rows']:
            abstention_rows.append({
                'variant': variant_name,
                'tau': float(ckpt['best_val_tau']),
                'split': row['split'],
                'policy_mode': row['policy_mode'],
                'abstain_rate': row['abstain_rate'],
                'intervene_rate': row['intervene_rate'],
                'intervene_precision': row['intervene_precision'],
                'false_intervention_rate': row['false_intervention_rate'],
                'mean_intervention_gain': row['mean_intervention_gain'],
                'intervention_success_rate': row['intervention_success_rate'],
            })
        for split_name in ['smoke', 'smallval']:
            for policy_mode in ['greedy', 'sampled']:
                shortcut = actual_summary['summaries'][split_name]['shortcut_analysis'][policy_mode]['cross_yaw_state_dependence']
                hist = actual_summary['summaries'][split_name][f'{policy_mode}_rollout_stats']['action_histogram']
                shortcut_rows.append({
                    'variant': variant_name,
                    'tau': float(ckpt['best_val_tau']),
                    'split': split_name,
                    'policy_mode': policy_mode,
                    'plus15_ratio': float(hist[2] / max(sum(hist), 1)),
                    'same_first_action_across_init_yaws_rate': shortcut['same_first_action_across_all_initial_yaws_rate'],
                    'same_first_three_prefix_across_init_yaws_rate': shortcut['same_first_three_prefix_across_all_initial_yaws_rate'],
                    'mean_unique_first_actions_per_file': shortcut['mean_unique_first_actions_per_file'],
                    'action_histogram': hist,
                })
            file_delta_rows.extend(actual_summary['summaries'][split_name]['file_level_local_delta'])

    with open(os.path.join(args.output_root, 'task830e_offline.csv'), 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(offline_rows[0].keys()))
        writer.writeheader()
        writer.writerows(offline_rows)
    with open(os.path.join(args.output_root, 'task830e_actual.csv'), 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(actual_rows[0].keys()))
        writer.writeheader()
        writer.writerows(actual_rows)
    with open(os.path.join(args.output_root, 'task830e_abstention.csv'), 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(abstention_rows[0].keys()))
        writer.writeheader()
        writer.writerows(abstention_rows)
    with open(os.path.join(args.output_root, 'task830e_shortcut.csv'), 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(shortcut_rows[0].keys()))
        writer.writeheader()
        writer.writerows(shortcut_rows)
    with open(os.path.join(args.output_root, 'task830e_file_delta.csv'), 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(file_delta_rows[0].keys()))
        writer.writeheader()
        writer.writerows(file_delta_rows)

    best_variant = min(actual_rows, key=lambda row: float(row['smallval_greedy_seld']))
    summary = {
        'task': 'task830e',
        'dataset_npz': args.dataset_npz,
        'state_variant': args.state_variant,
        'teacher_task_id': args.teacher_task_id,
        'variants': [name for name, _ in variant_specs],
        'offline_rows': offline_rows,
        'actual_rows': actual_rows,
        'abstention_rows': abstention_rows,
        'shortcut_rows': shortcut_rows,
        'references': references,
        'variant_summaries': variant_summaries,
        'best_variant_by_smallval_greedy': best_variant,
        'diagnosis': {
            'question': 'Does scorer margin act as a better abstention confidence than a separate gate classifier while keeping action-conditioned quality alignment?',
            'most_promising_variant': best_variant['variant'],
        },
    }
    with open(os.path.join(args.output_root, 'task830e_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({'output_root': args.output_root, 'best_variant': best_variant}, indent=2))


if __name__ == '__main__':
    main()
