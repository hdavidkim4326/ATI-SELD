import argparse
import csv
import json
import os

from task830_pipeline import (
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
    write_policy_rollout_csv_bandit,
)


def main():
    ap = argparse.ArgumentParser(description='Quick eval for task830D-style bandit models using existing fixed/always refs')
    ap.add_argument('--teacher-task-id', default='612')
    ap.add_argument('--checkpoint-path', required=True)
    ap.add_argument('--evaluator-job-id', default='oracle612')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--run-smallval', action='store_true')
    ap.add_argument('--initial-yaw-choices-deg', default='-30,0,30')
    ap.add_argument('--sample-temperature', type=float, default=1.0)
    ap.add_argument('--sampled-seed', type=int, default=19)
    ap.add_argument('--analysis-steps', type=int, default=3)
    ap.add_argument('--eval-root', required=True)
    ap.add_argument('--summary-json', required=True)
    ap.add_argument('--summary-md', required=True)
    ap.add_argument('--results-csv', required=True)
    ap.add_argument('--file-delta-csv', required=True)
    ap.add_argument('--task702-smoke-ref', default='policy_eval/task702_cls_h1_h128_selectorA/smoke/summary.json')
    ap.add_argument('--task702-smallval-ref', default='policy_eval/task702_cls_h1_h128_selectorA_reval/smallval/summary.json')
    ap.add_argument('--task820-ref-summary', default='policy_eval/task820_rlonly_task820_smoke_t612/summary.json')
    ap.add_argument('--fixed-always-ref-summary', default='policy_eval/task830_bandit_task830c_abstain_soft_state_a_smoke_t612/summary.json')
    ap.add_argument('--seed', type=int, default=7)
    args = ap.parse_args()

    set_seed(args.seed)
    device = pick_device(args.device)
    ckpt, model = load_bandit_policy(args.checkpoint_path, device=device)
    state_variant = str(ckpt['state_variant'])
    initial_yaw_choices_deg = tuple(float(v) for v in parse_float_tuple(args.initial_yaw_choices_deg))
    task820_ref_summary = read_ref_summary(args.task820_ref_summary)
    ref_summary = read_ref_summary(args.fixed_always_ref_summary)
    ref_summaries = ref_summary.get('summaries', {}) if ref_summary else {}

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

        greedy_induced = evaluate_induced_seld_local(
            rollout_dir=greedy_rollout_dir,
            evaluator_task_id=args.teacher_task_id,
            evaluator_job_id=args.evaluator_job_id,
            device=device,
            subset_file_ids=file_ids,
            subset_tag=defaults['subset_name'],
            oracle_suffix_tag=f'task830quick_greedy_{split_name}',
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
            oracle_suffix_tag=f'task830quick_sampled_{split_name}',
            induced_output_dir=os.path.join(args.eval_root, split_name, 'sampled_induced'),
            feat_label_root=feat_cache_root,
        )

        ref_split = ref_summaries.get(split_name, {})
        fixed_yaw0_induced = ref_split.get('fixed_yaw0_induced', {})
        always_p15_induced = ref_split.get('always_p15_induced', {})
        ref_file_rows = ref_split.get('file_level_local_delta', [])
        ref_file_map = {row['file']: row for row in ref_file_rows}

        task640_ref = read_ref_summary(defaults['task640v2_ref'])
        task640_seld = extract_seld_scalar(task640_ref)
        task702_ref = read_ref_summary(args.task702_smoke_ref if split_name == 'smoke' else args.task702_smallval_ref)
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

        greedy_file_rows = compute_local_file_metrics(sim_payload, reward_env, greedy_per_file)
        file_delta_rows = []
        for row in greedy_file_rows:
            ref_row = ref_file_map.get(row['file'], {})
            fixed_local = ref_row.get('fixed_yaw0_seld_local')
            always_local = ref_row.get('always_p15_seld_local')
            file_delta_rows.append({
                'file': row['file'],
                'policy_seld_local': float(row['SELD']),
                'fixed_yaw0_seld_local': None if fixed_local is None else float(fixed_local),
                'always_p15_seld_local': None if always_local is None else float(always_local),
                'delta_vs_fixed_yaw0_local': None if fixed_local is None else float(row['SELD'] - float(fixed_local)),
                'delta_vs_always_p15_local': None if always_local is None else float(row['SELD'] - float(always_local)),
            })

        summaries[split_name] = {
            'greedy_induced': greedy_induced,
            'sampled_induced': sampled_induced,
            'fixed_yaw0_induced': fixed_yaw0_induced,
            'always_p15_induced': always_p15_induced,
            'greedy_rollout_stats': greedy_stats,
            'sampled_rollout_stats': sampled_stats,
            'task640v2_ref': task640_ref,
            'task702_ref': task702_ref,
            'task820_ref_seld': task820_seld,
            'shortcut_analysis': shortcut_analysis,
            'file_level_local_delta': file_delta_rows,
        }

    ensure_dir(os.path.dirname(args.summary_json))
    out = {
        'task': str(ckpt.get('task_tag', 'task830d')),
        'branch_type': 'abstaining_contextual_bandit_quick_eval',
        'checkpoint_path': args.checkpoint_path,
        'state_variant': state_variant,
        'objective': ckpt['objective'],
        'model_kind': str(ckpt.get('model_kind', 'plain_bandit')),
        'summaries': summaries,
        'comparison_rows': rows,
    }
    with open(args.summary_json, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2)
    with open(args.summary_md, 'w', encoding='utf-8') as f:
        f.write('# Task830D Quick Eval\n\n')
        f.write(f'- checkpoint: `{args.checkpoint_path}`\n')
        for row in rows:
            f.write(f"- {row['split']} {row['policy_mode']}: RL `{row['rl_seld']:.6f}`, task640 `{row['task640v2_both_seld']}`, task702 `{row['task702_best_seld']}`\n")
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


if __name__ == '__main__':
    main()
