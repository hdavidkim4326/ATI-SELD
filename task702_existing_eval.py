#!/usr/bin/env python3
import argparse
import csv
import json
import math
import os

import torch

from eval_task640 import evaluate_task640_checkpoint, pick_device
from task63_policy import ensure_dir
from task702_analysis import (
    aggregate_family,
    aggregate_file,
    aggregate_selector_behavior,
    aggregate_subset,
    compute_overall_local_metrics,
    compute_per_file_actual_seld,
    compute_state_rows,
    entropy_from_hist,
    evaluate_threshold_variant,
    load_model,
    prepare_eval_workspace,
    pushd,
    safe_div,
)


def write_csv(path, rows):
    rows = list(rows)
    ensure_dir(os.path.dirname(path))
    keys = set()
    for row in rows:
        keys.update(row.keys())
    fieldnames = list(sorted(keys))
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def selector_rule_for_variant(variant_name):
    return 'selectorB' if str(variant_name).endswith('selectorB') else 'selectorA'


def main():
    p = argparse.ArgumentParser(description='Run actual eval for existing task702 checkpoints on a wider subset')
    p.add_argument('--teacher-task-id', default='612')
    p.add_argument('--dataset-path', required=True)
    p.add_argument('--subset-manifest', required=True)
    p.add_argument('--target-payload-path', required=True)
    p.add_argument('--base-checkpoint', required=True)
    p.add_argument('--task640-switch-cost', type=float, default=0.005)
    p.add_argument('--planner-best-seld', type=float, default=float('nan'))
    p.add_argument('--device', default='auto')
    p.add_argument('--output-root', required=True)
    p.add_argument('--variant', action='append', nargs=2, metavar=('NAME', 'CHECKPOINT'), required=True)
    args = p.parse_args()

    repo_root = os.path.abspath(os.getcwd())
    output_root = os.path.abspath(args.output_root)
    ensure_dir(output_root)
    workspace = prepare_eval_workspace(repo_root, output_root)

    def resolve_repo_path(path):
        if os.path.isabs(path):
            return path
        return os.path.abspath(os.path.join(repo_root, path))

    dataset_path = resolve_repo_path(args.dataset_path)
    subset_manifest = resolve_repo_path(args.subset_manifest)
    target_payload_path = resolve_repo_path(args.target_payload_path)
    base_checkpoint = resolve_repo_path(args.base_checkpoint)
    resolved_variants = [(name, resolve_repo_path(path)) for name, path in args.variant]

    target_payload = torch.load(target_payload_path, map_location='cpu', weights_only=False)
    subset_tag = target_payload['subset_tag']
    device = pick_device(args.device)

    base_eval_dir = os.path.join(output_root, 'task640_base')
    base_rollout_dir = os.path.join(output_root, 'task640_base_rollouts')
    base_induced_dir = os.path.join(output_root, 'task640_base_induced')
    with pushd(workspace):
        base_summary = evaluate_task640_checkpoint(
            checkpoint_path=base_checkpoint,
            dataset_path=dataset_path,
            teacher_task_id=args.teacher_task_id,
            evaluator_task_id=args.teacher_task_id,
            evaluator_job_id=f'oracle{args.teacher_task_id}',
            device_arg=args.device,
            subset_manifest=subset_manifest,
            switch_cost=float(args.task640_switch_cost),
            switch_cost_sweep=str(float(args.task640_switch_cost)),
            rollout_dir_override=os.path.abspath(base_rollout_dir),
            eval_dir_override=os.path.abspath(base_eval_dir),
            induced_output_dir=os.path.abspath(base_induced_dir),
            force_rebuild=True,
        )
    base_induced_best_dir = os.path.join(base_induced_dir, base_summary['best_switch_cost_by_induced_seld'])
    base_file_rows = compute_per_file_actual_seld(base_induced_best_dir, args.teacher_task_id, workspace)
    base_file_by_id = {row['file_id']: row for row in base_file_rows}

    overall_rows = [{
        'variant': 'task640v2_both',
        'selector_rule': 'base',
        'subset_tag': subset_tag,
        'induced_seld': float(base_summary['induced_seld']['SELD']),
        'gap_vs_task640': 0.0,
        'override_rate': 0.0,
        'selector_false_override_rate': None,
        'hold_ratio': float(base_summary['imitation_metrics']['hold_ratio']),
        'switch_rate': float(base_summary['imitation_metrics']['switch_rate']),
        'action_entropy': entropy_from_hist(base_summary['imitation_metrics']['action_histogram']),
        'planner_gap': None if math.isnan(float(args.planner_best_seld)) else float(base_summary['induced_seld']['SELD']) - float(args.planner_best_seld),
        'checkpoint_path': base_checkpoint,
    }]
    file_actual_rows = []
    base_action_rows = []
    family_rows = []
    selector_rows = []
    summary_variants = []

    for variant_name, checkpoint_path in resolved_variants:
        variant_root = os.path.join(output_root, variant_name)
        ensure_dir(variant_root)
        model, feat_mean, feat_std, ckpt = load_model(checkpoint_path, device)
        selector_rule = selector_rule_for_variant(variant_name)
        summary_json = evaluate_threshold_variant(
            target_payload=target_payload,
            model=model,
            feat_mean=feat_mean,
            feat_std=feat_std,
            device=device,
            horizon=int(ckpt['horizon']),
            selector_rule=selector_rule,
            teacher_task_id=args.teacher_task_id,
            evaluator_job_id=f'oracle{args.teacher_task_id}',
            planner_best_seld=float(args.planner_best_seld) if not math.isnan(float(args.planner_best_seld)) else float('nan'),
            output_root=variant_root,
            repo_root=repo_root,
        )

        state_rows = compute_state_rows(
            target_payload=target_payload,
            summary_json={
                'selector_rows': [],
            },
            model=model,
            feat_mean=feat_mean,
            feat_std=feat_std,
            device=device,
            horizon=int(ckpt['horizon']),
            selector_rule=selector_rule,
        )
        local_metrics = compute_overall_local_metrics(state_rows)
        selector_behavior = aggregate_selector_behavior(state_rows)
        file_proxy_rows = aggregate_file(state_rows, [
            {
                'file_id': file_id,
                'proxy_return': 0.0,
                'dominant_action': '',
                'selector_false_override_rate': 0.0,
            }
            for file_id in target_payload['files'].keys()
        ])
        base_breakdown = aggregate_subset(state_rows, 'base_action')
        family_breakdown = aggregate_family(state_rows)

        induced_dir = summary_json['induced_output_dir']
        variant_file_rows = compute_per_file_actual_seld(induced_dir, args.teacher_task_id, workspace)
        variant_file_by_id = {row['file_id']: row for row in variant_file_rows}

        overall_rows.append({
            'variant': variant_name,
            'selector_rule': selector_rule,
            'subset_tag': subset_tag,
            'induced_seld': float(summary_json['induced_seld']),
            'gap_vs_task640': float(summary_json['induced_seld']) - float(base_summary['induced_seld']['SELD']),
            'override_rate': float(summary_json['override_rate']),
            'selector_false_override_rate': float(summary_json['selector_false_override_rate']),
            'hold_ratio': float(summary_json['hold_ratio']),
            'switch_rate': float(summary_json['switch_rate']),
            'action_entropy': float(summary_json['action_entropy']),
            'planner_gap': None if math.isnan(float(args.planner_best_seld)) else float(summary_json['induced_seld']) - float(args.planner_best_seld),
            'checkpoint_path': checkpoint_path,
            'local_override_rate': float(local_metrics['override_rate']),
            'local_false_override_rate': float(local_metrics['false_override_rate']),
            'local_missed_opportunity_rate': float(local_metrics['missed_opportunity_rate']),
            'pred_good_set_empty_rate': float(selector_behavior['predicted_good_set_empty_rate']),
            'pred_good_set_nonempty_rate': float(selector_behavior['predicted_good_set_nonempty_rate']),
        })
        summary_variants.append({
            'variant': variant_name,
            'checkpoint_path': checkpoint_path,
            'summary': summary_json,
            'local_metrics': local_metrics,
            'selector_behavior': selector_behavior,
        })

        for row in file_proxy_rows:
            file_id = row['file_id']
            base_row = base_file_by_id[file_id]
            pred_row = variant_file_by_id[file_id]
            file_actual_rows.append({
                'variant': variant_name,
                'file_id': file_id,
                'base_seld': float(base_row['SELD']),
                'variant_seld': float(pred_row['SELD']),
                'actual_delta_vs_task640': float(pred_row['SELD'] - base_row['SELD']),
                'override_count': int(row['override_count']),
                'override_rate': float(row['override_rate']),
                'override_improvement_rate': float(row['override_improvement_rate']),
                'false_override_rate': float(row['false_override_rate']),
                'missed_opportunity_rate': float(row['missed_opportunity_rate']),
            })
        for row in base_breakdown:
            base_action_rows.append({'variant': variant_name, **row})
        for row in family_breakdown:
            fam = row['family']
            missed_states = [r for r in state_rows if r['true_best_family'] == fam]
            row = dict(row)
            row['missed_opportunity_rate'] = safe_div(sum(r['missed_opportunity'] for r in missed_states), len(missed_states))
            family_rows.append({'variant': variant_name, **row})
        selector_rows.append({
            'variant': variant_name,
            **selector_behavior,
        })

    write_csv(os.path.join(output_root, 'overall_comparison.csv'), overall_rows)
    write_csv(os.path.join(output_root, 'file_actual_delta.csv'), file_actual_rows)
    write_csv(os.path.join(output_root, 'base_action_breakdown.csv'), base_action_rows)
    write_csv(os.path.join(output_root, 'family_breakdown.csv'), family_rows)
    write_csv(os.path.join(output_root, 'selector_behavior.csv'), selector_rows)
    with open(os.path.join(output_root, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump({
            'subset_tag': subset_tag,
            'subset_manifest': subset_manifest,
            'base_summary': base_summary,
            'variant_summaries': summary_variants,
        }, f, indent=2)
    print(json.dumps({
        'output_root': output_root,
        'subset_tag': subset_tag,
        'base_induced_seld': float(base_summary['induced_seld']['SELD']),
        'variants': {
            row['variant']: {
                'induced_seld': row['induced_seld'],
                'gap_vs_task640': row['gap_vs_task640'],
                'override_rate': row['override_rate'],
                'selector_false_override_rate': row['selector_false_override_rate'],
            }
            for row in overall_rows
            if row['variant'] != 'task640v2_both'
        },
    }, indent=2))


if __name__ == '__main__':
    main()
