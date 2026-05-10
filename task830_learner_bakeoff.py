import argparse
import csv
import json
import math
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn, optim

from task830_pipeline import (
    ActionConditionedScorerNet,
    DELTA_ACTIONS_DEG,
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
    DenseSeldReward,
    analyze_shortcut_counterfactuals_bandit,
)

EPS = 1e-8
ROOT = '/home/hdavidkim/Audio/ATI_Audio_Prior'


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


def compute_offline_metrics_from_scores(scores, reward_table, best_action):
    probs = score_to_probs(scores)
    pred = np.argmax(scores, axis=1).astype(np.int64)
    chosen_reward = reward_table[np.arange(reward_table.shape[0]), pred]
    best_reward = np.max(reward_table, axis=1)
    reward_margin = best_reward - np.partition(reward_table, -2, axis=1)[:, -2]
    histogram = np.bincount(pred, minlength=reward_table.shape[1]).astype(int).tolist()
    return {
        'true_best_accuracy': float(np.mean(pred == best_action)),
        'balanced_accuracy': balanced_accuracy(best_action, pred, reward_table.shape[1]),
        'reward_regret': float(np.mean(best_reward - chosen_reward)),
        'mean_chosen_reward': float(np.mean(chosen_reward)),
        'mean_best_reward': float(np.mean(best_reward)),
        'reward_margin_mean': float(np.mean(reward_margin)),
        'action_histogram': histogram,
        'action_entropy': histogram_entropy(histogram),
        'plus15_ratio': float(histogram[2] / max(int(np.sum(histogram)), 1)),
        'hold_ratio': float(histogram[1] / max(int(np.sum(histogram)), 1)),
        'prob_margin_mean': float(np.mean(np.max(probs, axis=1) - np.partition(probs, -2, axis=1)[:, -2])),
        'state_policy_entropy': float(np.mean(-(probs * np.log(np.clip(probs, EPS, None))).sum(axis=1))),
    }


def evaluate_bandit_checkpoint_offline(ckpt_path, x_val, reward_val, best_val):
    ckpt, model = load_bandit_policy(ckpt_path, device='cpu')
    model_kind = str(ckpt.get('model_kind', 'plain_bandit'))
    with torch.no_grad():
        x_t = torch.from_numpy(x_val).float()
        if model_kind == 'action_scorer':
            scores = model.score_all_actions(x_t).cpu().numpy().astype(np.float32, copy=False)
        elif model_kind == 'abstaining_bandit':
            gate_logits, action_logits, _ = model(x_t)
            gate_prob = torch.sigmoid(gate_logits).cpu().numpy().astype(np.float32, copy=False)
            nonzero_probs = torch.softmax(action_logits, dim=-1).cpu().numpy().astype(np.float32, copy=False)
            scores = np.zeros((x_val.shape[0], len(DELTA_ACTIONS_DEG)), dtype=np.float32)
            scores[:, 1] = np.log(np.clip(1.0 - gate_prob, EPS, None))
            nonzero_global = [0, 2]
            for local_idx, global_idx in enumerate(nonzero_global):
                scores[:, global_idx] = np.log(np.clip(gate_prob * nonzero_probs[:, local_idx], EPS, None))
        else:
            logits, _ = model(x_t)
            scores = logits.cpu().numpy().astype(np.float32, copy=False)
    metrics = compute_offline_metrics_from_scores(scores, reward_val, best_val)
    metrics['model_kind'] = model_kind
    return ckpt, metrics


def train_action_scorer(args, x_train, reward_train, margin_train, x_val, reward_val, best_val):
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
    margin_weight = np.clip(margin_train / max(float(args.margin_scale), EPS), float(args.margin_floor), 1.0).astype(np.float32)

    x_train_t = torch.from_numpy(x_train).float().to(device)
    y_train_t = torch.from_numpy(target_train).float().to(device)
    margin_t = torch.from_numpy(margin_weight).float().to(device)
    idxs = np.arange(x_train.shape[0])

    best_state = None
    best_val_reward = -1e9
    train_rows = []
    for epoch in range(int(args.max_epochs)):
        np.random.shuffle(idxs)
        model.train()
        batch_losses = []
        for start in range(0, idxs.shape[0], int(args.batch_size)):
            batch_idx = idxs[start:start + int(args.batch_size)]
            x_batch = x_train_t[batch_idx]
            y_batch = y_train_t[batch_idx]
            w_batch = margin_t[batch_idx]
            pred = model.score_all_actions(x_batch)
            loss_per_row = F.smooth_l1_loss(pred, y_batch, reduction='none').mean(dim=1)
            loss = torch.sum(loss_per_row * w_batch) / torch.clamp(torch.sum(w_batch), min=1.0)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            batch_losses.append(float(loss.item()))

        model.eval()
        with torch.no_grad():
            train_scores = model.score_all_actions(x_train_t).cpu().numpy().astype(np.float32, copy=False)
            val_scores = model.score_all_actions(torch.from_numpy(x_val).float().to(device)).cpu().numpy().astype(np.float32, copy=False)
        train_metrics = compute_offline_metrics_from_scores(train_scores, reward_train, np.argmax(reward_train, axis=1).astype(np.int64))
        val_metrics = compute_offline_metrics_from_scores(val_scores, reward_val, best_val)
        row = {
            'epoch': int(epoch),
            'train_loss': float(np.mean(batch_losses)) if batch_losses else 0.0,
            'train_true_best_accuracy': float(train_metrics['true_best_accuracy']),
            'train_reward_regret': float(train_metrics['reward_regret']),
            'val_true_best_accuracy': float(val_metrics['true_best_accuracy']),
            'val_balanced_accuracy': float(val_metrics['balanced_accuracy']),
            'val_reward_regret': float(val_metrics['reward_regret']),
            'val_mean_chosen_reward': float(val_metrics['mean_chosen_reward']),
            'val_prob_margin_mean': float(val_metrics['prob_margin_mean']),
            'val_state_policy_entropy': float(val_metrics['state_policy_entropy']),
        }
        train_rows.append(row)
        if float(val_metrics['mean_chosen_reward']) > best_val_reward:
            best_val_reward = float(val_metrics['mean_chosen_reward'])
            best_state = {
                'state_dict': model.state_dict(),
                'input_dim': int(x_train.shape[1]),
                'hidden_dim': int(args.hidden_dim),
                'action_embed_dim': int(args.action_embed_dim),
                'state_variant': str(args.state_variant),
                'objective': 'action_regression',
                'model_kind': 'action_scorer',
                'delta_actions_deg': list(DELTA_ACTIONS_DEG),
                'teacher_task_id': str(args.teacher_task_id),
                'dataset_npz': str(args.dataset_npz),
                'reward_mean': reward_mean,
                'reward_std': reward_std,
                'best_val_mean_chosen_reward': best_val_reward,
                'train_metrics': train_metrics,
                'val_metrics': val_metrics,
                'task_tag': 'task830e',
                'seed': int(args.seed),
            }
            ensure_dir(os.path.dirname(args.scorer_checkpoint))
            torch.save(best_state, args.scorer_checkpoint)

    summary = {
        'task': 'task830e',
        'branch_type': 'action_conditioned_scorer_bakeoff',
        'teacher_task_id': str(args.teacher_task_id),
        'state_variant': str(args.state_variant),
        'dataset_npz': str(args.dataset_npz),
        'checkpoint_path': str(args.scorer_checkpoint),
        'reward_mean': reward_mean,
        'reward_std': reward_std,
        'training_rows': train_rows,
        'best_val_mean_chosen_reward': best_val_reward,
    }
    ensure_dir(os.path.dirname(args.scorer_train_summary))
    with open(args.scorer_train_summary, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    with open(args.scorer_train_csv, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(train_rows[0].keys()) if train_rows else ['epoch'])
        writer.writeheader()
        writer.writerows(train_rows)
    return summary


def evaluate_checkpoint_actual_quick(ckpt_path, eval_root, teacher_task_id='612', evaluator_job_id='oracle612', device='cpu', run_smallval=True, initial_yaw_choices_deg=(-30.0,0.0,30.0), sample_temperature=1.0, sampled_seed=19, analysis_steps=3, seed=7):
    device = pick_device(device)
    ckpt, model = load_bandit_policy(ckpt_path, device=device)
    state_variant = str(ckpt['state_variant'])

    fixed_always_ref = read_ref_summary(os.path.join(ROOT, 'policy_eval/task830_bandit_task830c_abstain_soft_state_a_smoke_t612/summary.json'))
    task820_ref = read_ref_summary(os.path.join(ROOT, 'policy_eval/task820_rlonly_task820_smoke_t612/summary.json'))
    ref_summaries = fixed_always_ref.get('summaries', {}) if fixed_always_ref else {}

    rows = []
    summaries = {}
    for split_name in ['smoke'] + (['smallval'] if run_smallval else []):
        defaults = default_paths(split_name, teacher_task_id)
        sim_payload = load_simulator(defaults['simulator_path'])
        file_ids = list(sim_payload.get('val_file_ids', []))
        feat_cache_root = os.path.join(eval_root, split_name, '_feat_label_cache')
        reward_env = DenseSeldReward(teacher_task_id, evaluator_job_id, device)
        greedy_rollout_dir = os.path.join(eval_root, split_name, 'greedy_rollouts')
        sampled_rollout_dir = os.path.join(eval_root, split_name, 'sampled_rollouts')
        greedy_stats, greedy_per_file = write_policy_rollout_csv_bandit(
            sim_payload, file_ids, model, reward_env, ckpt, state_variant, greedy_rollout_dir,
            initial_yaw_choices_deg, deterministic=True, device=device,
            sample_temperature=1.0, seed=seed, split_name=f'greedy_{split_name}',
        )
        sampled_stats, sampled_per_file = write_policy_rollout_csv_bandit(
            sim_payload, file_ids, model, reward_env, ckpt, state_variant, sampled_rollout_dir,
            initial_yaw_choices_deg, deterministic=False, device=device,
            sample_temperature=sample_temperature, seed=sampled_seed, split_name=f'sampled_{split_name}',
        )
        greedy_induced = evaluate_induced_seld_local(
            rollout_dir=greedy_rollout_dir,
            evaluator_task_id=teacher_task_id,
            evaluator_job_id=evaluator_job_id,
            device=device,
            subset_file_ids=file_ids,
            subset_tag=defaults['subset_name'],
            oracle_suffix_tag=f'task830bakeoff_greedy_{split_name}',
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
            oracle_suffix_tag=f'task830bakeoff_sampled_{split_name}',
            induced_output_dir=os.path.join(eval_root, split_name, 'sampled_induced'),
            feat_label_root=feat_cache_root,
        )
        ref_split = ref_summaries.get(split_name, {})
        fixed_yaw0_induced = ref_split.get('fixed_yaw0_induced', {})
        always_p15_induced = ref_split.get('always_p15_induced', {})
        task640_ref = read_ref_summary(defaults['task640v2_ref'])
        task702_ref = read_ref_summary(os.path.join(ROOT, 'policy_eval/task702_cls_h1_h128_selectorA/smoke/summary.json') if split_name == 'smoke' else os.path.join(ROOT, 'policy_eval/task702_cls_h1_h128_selectorA_reval/smallval/summary.json'))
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
            initial_yaw_choices_deg=initial_yaw_choices_deg,
            device=device,
            sample_temperature=sample_temperature,
            sampled_seed=sampled_seed,
            split_name=split_name,
            analysis_steps=analysis_steps,
        )
        for policy_mode, induced, stats in [('greedy', greedy_induced, greedy_stats), ('sampled', sampled_induced, sampled_stats)]:
            rows.append({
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
        }
    out = {
        'task': str(ckpt.get('task_tag', 'task830e')),
        'branch_type': 'learner_bakeoff_quick_eval',
        'checkpoint_path': ckpt_path,
        'state_variant': state_variant,
        'objective': ckpt['objective'],
        'model_kind': str(ckpt.get('model_kind', 'plain_bandit')),
        'summaries': summaries,
        'comparison_rows': rows,
    }
    ensure_dir(os.path.dirname(os.path.join(eval_root, 'summary.json')))
    with open(os.path.join(eval_root, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2)
    return out


def load_actual_summary(path):
    return read_ref_summary(path)


def get_actual_row(summary, split_name, policy_mode='greedy'):
    for row in summary.get('comparison_rows', []):
        if row['split'] == split_name and row['policy_mode'] == policy_mode:
            return row
    return None


def main():
    ap = argparse.ArgumentParser(description='Task830 learner bake-off on fixed state/reward table')
    ap.add_argument('--teacher-task-id', default='612')
    ap.add_argument('--dataset-npz', default=os.path.join(ROOT, 'results_l2/task830_bandit/dataset_smoke_t612/dataset.npz'))
    ap.add_argument('--state-variant', default='state_a')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--hidden-dim', type=int, default=128)
    ap.add_argument('--action-embed-dim', type=int, default=8)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--weight-decay', type=float, default=1e-4)
    ap.add_argument('--batch-size', type=int, default=256)
    ap.add_argument('--max-epochs', type=int, default=40)
    ap.add_argument('--margin-scale', type=float, default=0.01)
    ap.add_argument('--margin-floor', type=float, default=0.05)
    ap.add_argument('--sample-temperature', type=float, default=1.0)
    ap.add_argument('--sampled-seed', type=int, default=19)
    ap.add_argument('--analysis-steps', type=int, default=3)
    ap.add_argument('--initial-yaw-choices-deg', default='-30,0,30')
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--output-root', default=os.path.join(ROOT, 'results_l2/task830_bandit/learner_bakeoff_state_a_smoke_t612'))
    args = ap.parse_args()

    set_seed(args.seed)
    ensure_dir(args.output_root)
    data = np.load(args.dataset_npz, allow_pickle=True)
    x_train = data[f'train_x_{args.state_variant}'].astype(np.float32)
    x_val = data[f'val_x_{args.state_variant}'].astype(np.float32)
    reward_train = data['train_reward_table'].astype(np.float32)
    reward_val = data['val_reward_table'].astype(np.float32)
    best_val = data['val_best_action'].astype(np.int64)
    margin_train = data['train_reward_margin'].astype(np.float32)

    scorer_checkpoint = os.path.join(args.output_root, 'action_scorer_reg_best.pt')
    args.scorer_checkpoint = scorer_checkpoint
    args.scorer_train_summary = os.path.join(args.output_root, 'action_scorer_train_summary.json')
    args.scorer_train_csv = os.path.join(args.output_root, 'action_scorer_train_log.csv')
    if not os.path.exists(scorer_checkpoint):
        train_action_scorer(args, x_train, reward_train, margin_train, x_val, reward_val, best_val)

    learner_specs = {
        'action_scorer_reg': {
            'checkpoint': scorer_checkpoint,
            'actual_summary_path': os.path.join(ROOT, 'policy_eval/task830_bandit_task830e_action_scorer_state_a_smoke_t612_quick/summary.json'),
            'needs_actual': True,
        },
        'soft_bandit': {
            'checkpoint': os.path.join(ROOT, 'results_l2/task830_bandit/task830_soft_state_a_smoke_t612/best.pt'),
            'actual_summary_path': os.path.join(ROOT, 'policy_eval/task830_bandit_task830_soft_state_a_smoke_t612/summary.json'),
            'needs_actual': False,
        },
        'balanced_hard_bandit': {
            'checkpoint': os.path.join(ROOT, 'results_l2/task830_bandit/task830b_hard_cb_state_a_smoke_t612/best.pt'),
            'actual_summary_path': os.path.join(ROOT, 'policy_eval/task830_bandit_task830b_hard_cb_state_a_smoke_t612/summary.json'),
            'needs_actual': False,
        },
    }

    scorer_eval_root = os.path.join(ROOT, 'policy_eval/task830_bandit_task830e_action_scorer_state_a_smoke_t612_quick')
    if learner_specs['action_scorer_reg']['needs_actual'] or not os.path.exists(learner_specs['action_scorer_reg']['actual_summary_path']):
        actual_summary = evaluate_checkpoint_actual_quick(
            ckpt_path=scorer_checkpoint,
            eval_root=scorer_eval_root,
            teacher_task_id=args.teacher_task_id,
            evaluator_job_id='oracle612',
            device=args.device,
            run_smallval=True,
            initial_yaw_choices_deg=tuple(float(v) for v in parse_float_tuple(args.initial_yaw_choices_deg)),
            sample_temperature=args.sample_temperature,
            sampled_seed=args.sampled_seed,
            analysis_steps=args.analysis_steps,
            seed=args.seed,
        )
        with open(learner_specs['action_scorer_reg']['actual_summary_path'], 'w', encoding='utf-8') as f:
            json.dump(actual_summary, f, indent=2)

    offline_rows = []
    actual_rows = []
    shortcut_rows = []
    all_actual_summaries = {}
    for learner_name, spec in learner_specs.items():
        ckpt, offline = evaluate_bandit_checkpoint_offline(spec['checkpoint'], x_val, reward_val, best_val)
        offline_rows.append({
            'learner': learner_name,
            'model_kind': offline['model_kind'],
            'true_best_accuracy': offline['true_best_accuracy'],
            'balanced_accuracy': offline['balanced_accuracy'],
            'reward_regret': offline['reward_regret'],
            'mean_chosen_reward': offline['mean_chosen_reward'],
            'action_histogram': offline['action_histogram'],
            'action_entropy': offline['action_entropy'],
            'plus15_ratio': offline['plus15_ratio'],
            'hold_ratio': offline['hold_ratio'],
            'prob_margin_mean': offline['prob_margin_mean'],
            'state_policy_entropy': offline['state_policy_entropy'],
        })
        actual_summary = load_actual_summary(spec['actual_summary_path'])
        all_actual_summaries[learner_name] = actual_summary
        for split_name in ['smoke', 'smallval']:
            greedy = get_actual_row(actual_summary, split_name, 'greedy')
            sampled = get_actual_row(actual_summary, split_name, 'sampled')
            actual_rows.append({
                'learner': learner_name,
                'split': split_name,
                'smoke_greedy_seld': greedy['rl_seld'] if split_name == 'smoke' else None,
                'smoke_sampled_seld': sampled['rl_seld'] if split_name == 'smoke' else None,
                'smallval_greedy_seld': greedy['rl_seld'] if split_name == 'smallval' else None,
                'smallval_sampled_seld': sampled['rl_seld'] if split_name == 'smallval' else None,
                'greedy_seld': greedy['rl_seld'],
                'sampled_seld': sampled['rl_seld'],
                'gap_vs_task640': greedy['gap_vs_task640v2_both'],
                'gap_vs_task702': greedy['gap_vs_task702_best'],
                'gap_vs_always_p15': greedy['gap_vs_always_p15'],
                'gap_vs_fixed_yaw0': greedy['gap_vs_fixed_yaw0'],
            })
            shortcut = actual_summary['summaries'][split_name]['shortcut_analysis']['greedy']['cross_yaw_state_dependence']
            shortcut_rows.append({
                'learner': learner_name,
                'split': split_name,
                'plus15_ratio': float(greedy['action_histogram'][2] / max(sum(greedy['action_histogram']), 1)),
                'same_first_action_across_init_yaws_rate': shortcut['same_first_action_across_all_initial_yaws_rate'],
                'same_first_three_prefix_across_init_yaws_rate': shortcut['same_first_three_prefix_across_all_initial_yaws_rate'],
                'mean_unique_first_actions_per_file': shortcut['mean_unique_first_actions_per_file'],
                'greedy_action_histogram': greedy['action_histogram'],
            })

    with open(os.path.join(args.output_root, 'learner_bakeoff_offline.csv'), 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(offline_rows[0].keys()))
        writer.writeheader()
        writer.writerows(offline_rows)
    with open(os.path.join(args.output_root, 'learner_bakeoff_actual.csv'), 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(actual_rows[0].keys()))
        writer.writeheader()
        writer.writerows(actual_rows)
    with open(os.path.join(args.output_root, 'learner_bakeoff_shortcut.csv'), 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(shortcut_rows[0].keys()))
        writer.writeheader()
        writer.writerows(shortcut_rows)

    reference_paths = {
        'task830_hard': os.path.join(ROOT, 'policy_eval/task830_bandit_task830_hard_state_a_smoke_t612/summary.json'),
        'task830c_abstain_soft': os.path.join(ROOT, 'policy_eval/task830_bandit_task830c_abstain_soft_state_a_smoke_t612/summary.json'),
        'task830d_calibrated_margin_gate': os.path.join(ROOT, 'policy_eval/task830_bandit_task830d_calibrated_margin_gate_state_a_smoke_t612_quick/summary.json'),
    }
    references = {name: load_actual_summary(path) for name, path in reference_paths.items()}

    best_smallval = min(
        ((row['learner'], row['greedy_seld']) for row in actual_rows if row['split'] == 'smallval'),
        key=lambda x: x[1],
    )
    summary = {
        'task': 'task830_learner_bakeoff',
        'dataset_npz': args.dataset_npz,
        'state_variant': args.state_variant,
        'teacher_task_id': args.teacher_task_id,
        'learners': list(learner_specs.keys()),
        'offline_rows': offline_rows,
        'actual_rows': actual_rows,
        'shortcut_rows': shortcut_rows,
        'references': references,
        'best_learner_by_smallval_greedy': {
            'learner': best_smallval[0],
            'smallval_greedy_seld': best_smallval[1],
        },
        'diagnosis': {
            'action_conditioned_scorer_question': 'Does state-action scoring reduce global prior amplification and improve actual quality relative to soft/hard bandit learners?',
            'best_action_conditioned_offline': next(row for row in offline_rows if row['learner'] == 'action_scorer_reg'),
        },
    }
    with open(os.path.join(args.output_root, 'learner_bakeoff_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({'output_root': args.output_root, 'best_smallval_greedy': best_smallval}, indent=2))


if __name__ == '__main__':
    main()
