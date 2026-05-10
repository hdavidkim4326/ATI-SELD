#!/usr/bin/env python3
import argparse
import csv
import glob
import json
import os
from time import gmtime, strftime

import numpy as np
import torch

from eval_task63_policy import evaluate_induced_seld_from_rollout_dir
from task640_model import (
    Task640Model,
    action_meta_from_dataset,
    export_rollouts,
    rollout_file,
    save_markdown_summary,
    split_file_ids,
    summarize_rollouts,
)


def pick_device(device_arg):
    if device_arg != 'auto':
        return torch.device(device_arg)
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def load_subset_manifest(path):
    if not path:
        return None
    with open(path, 'r', encoding='utf-8') as fid:
        payload = json.load(fid)
    all_ids = payload.get('all_file_ids') or payload.get('file_ids') or payload.get('files') or []
    if not all_ids and isinstance(payload, list):
        all_ids = payload
    return {
        'tag': payload.get('tag', os.path.splitext(os.path.basename(path))[0]) if isinstance(payload, dict) else os.path.splitext(os.path.basename(path))[0],
        'all_file_ids': list(all_ids),
    }


def parse_float_sweep(default_value, sweep_value):
    values = []
    if sweep_value:
        for token in str(sweep_value).split(','):
            token = token.strip()
            if token:
                values.append(float(token))
    else:
        values.append(float(default_value))
    dedup = []
    for val in values:
        if val not in dedup:
            dedup.append(val)
    return dedup


def switch_cost_key(value):
    value = float(value)
    key = ('{:.4f}'.format(value)).rstrip('0').rstrip('.')
    return key if key else '0'


def switch_cost_suffix(value):
    return 'sc{}'.format(switch_cost_key(value).replace('.', 'p'))


def load_summary_seld(path, is_baseline=False, baseline_key=''):
    if not path or not os.path.isfile(path):
        return None
    with open(path, 'r', encoding='utf-8') as fid:
        payload = json.load(fid)
    if is_baseline:
        induced = payload.get('baselines', {}).get(baseline_key, {}).get('induced_seld')
        return None if induced is None else float(induced['SELD'])
    induced = payload.get('induced_seld')
    return None if induced is None else float(induced['SELD'])


def default_ref_paths(subset_tag):
    if subset_tag == 'smallval8':
        return {
            'baseline': os.path.join(os.getcwd(), 'results_l2', 'baselines', 'smallval', 'summary.json'),
            'task634': os.path.join(os.getcwd(), 'policy_eval', 'task634_smoke634_smallval8_thr0p3_quick', 'summary_with_induced.json'),
            'task635': os.path.join(os.getcwd(), 'policy_eval', 'task635_smoke635_smallval8', 'summary_with_induced.json'),
            'task636': os.path.join(os.getcwd(), 'policy_eval', 'task636_smallval636v2', 'summary.json'),
            'task639v3': '',
            'task640v3': os.path.join(os.getcwd(), 'policy_eval', 'task640v3_task640v3_smallval_t612', 'summary.json'),
            'task640v2': os.path.join(os.getcwd(), 'policy_eval', 'task640v2_both_both_smallval_t612_reval', 'summary.json'),
        }
    return {
        'baseline': os.path.join(os.getcwd(), 'results_l2', 'baselines', 'smoke', 'summary.json'),
        'task634': os.path.join(os.getcwd(), 'policy_eval', 'task634_smoke634_smoke', 'summary.json'),
        'task635': os.path.join(os.getcwd(), 'policy_eval', 'task635_smoke635', 'summary.json'),
        'task636': os.path.join(os.getcwd(), 'policy_eval', 'task636_smoke636', 'summary.json'),
        'task639v3': os.path.join(os.getcwd(), 'policy_eval', 'task639v3_task639v3_t612', 'summary.json'),
        'task640v3': os.path.join(os.getcwd(), 'policy_eval', 'task640v3_task640v3_smoke_t612', 'summary.json'),
        'task640v2': os.path.join(os.getcwd(), 'policy_eval', 'task640v2_both_both_smoke_t612_reval', 'summary.json'),
    }


def compare_refs(subset_tag, task634_ref='', task635_ref='', task636_ref='', task639v3_ref='', task640v3_ref='', task640v2_ref=''):
    defaults = default_ref_paths(subset_tag)
    baseline_path = defaults['baseline']
    refs = {
        'baseline_summary_path': baseline_path,
        'always_hold_neutral': load_summary_seld(baseline_path, is_baseline=True, baseline_key='always_hold_neutral'),
        'lag_prev_teacher': load_summary_seld(baseline_path, is_baseline=True, baseline_key='lag_prev_teacher'),
        'teacher_oracle_subset_ref': load_summary_seld(baseline_path, is_baseline=True, baseline_key='teacher_roundtrip'),
        'task634_summary_path': task634_ref or defaults['task634'],
        'task635_summary_path': task635_ref or defaults['task635'],
        'task636_summary_path': task636_ref or defaults['task636'],
        'task639v3_summary_path': task639v3_ref or defaults['task639v3'],
        'task640v3_summary_path': task640v3_ref or defaults['task640v3'],
        'task640v2_summary_path': task640v2_ref or defaults['task640v2'],
    }
    refs['task634'] = load_summary_seld(refs['task634_summary_path'])
    refs['task635'] = load_summary_seld(refs['task635_summary_path'])
    refs['task636'] = load_summary_seld(refs['task636_summary_path'])
    refs['task639v3'] = load_summary_seld(refs['task639v3_summary_path']) if refs['task639v3_summary_path'] else None
    refs['task640v3'] = load_summary_seld(refs['task640v3_summary_path']) if refs['task640v3_summary_path'] else None
    refs['task640v2'] = load_summary_seld(refs['task640v2_summary_path']) if refs['task640v2_summary_path'] else None
    return refs


def build_gaps(induced_seld, refs):
    result = {}
    seld = None if induced_seld is None else float(induced_seld['SELD'])
    for key, value in refs.items():
        if key.endswith('_path') or value is None:
            continue
        result[key] = value
        if seld is not None:
            result['gap_to_{}_SELD'.format(key)] = float(seld - value)
            result['beats_{}'.format(key)] = bool(seld < value)
    return result


def build_hold_selection_diagnosis(imitation_metrics):
    hold_ratio = imitation_metrics.get('hold_ratio')
    raw_win = imitation_metrics.get('hold_would_win_without_switch_cost_ratio')
    shaped_win = imitation_metrics.get('hold_would_win_after_target_shaping_ratio')
    hold_near_best_hold = imitation_metrics.get('hold_near_best_hold_chosen_ratio')
    if raw_win is None or shaped_win is None:
        return 'hold diagnostics unavailable'
    if float(shaped_win) <= 1e-6:
        return (
            'target shaping still almost never makes hold the winner; '
            'the issue is upstream in the target/objective, not switch cost'
        )
    if float(raw_win) <= 1e-6 and float(shaped_win) > 0.0:
        return (
            'teacher-side shaped target says hold can win sometimes, but the learned score space '
            'still places hold below non-hold actions before switch cost'
        )
    if float(raw_win) > float(hold_ratio or 0.0) + 0.02:
        return (
            'hold would sometimes win from raw scores, but rollout selection suppresses it after '
            'switch-cost/trajectory competition'
        )
    if float(hold_near_best_hold or 0.0) <= 1e-6:
        return (
            'hold ordering may improve, but even in hold_near_best segments hold still does not become '
            'the chosen action'
        )
    return 'hold is being selected on at least some segments; hold revival is starting to appear'


def evaluate_task640_checkpoint(
    checkpoint_path,
    dataset_path,
    teacher_task_id='612',
    evaluator_task_id='612',
    evaluator_job_id='',
    device_arg='auto',
    subset_manifest='',
    switch_cost=0.0,
    switch_cost_sweep='',
    rollout_dir_override='',
    eval_dir_override='',
    induced_output_dir='',
    force_rebuild=False,
    task634_ref_summary='',
    task635_ref_summary='',
    task636_ref_summary='',
    task639v3_ref_summary='',
    task640v3_ref_summary='',
    task640v2_ref_summary='',
):
    device = pick_device(device_arg)
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    dataset_payload = torch.load(dataset_path, map_location='cpu', weights_only=False)
    meta = dataset_payload['meta']
    subset_info = load_subset_manifest(subset_manifest)
    subset_file_ids = subset_info['all_file_ids'] if subset_info else split_file_ids(dataset_payload, split_name='val')
    subset_tag = subset_info['tag'] if subset_info else 'val'

    model = Task640Model(
        context_dim=int(checkpoint['context_dim']),
        nb_actions=int(checkpoint['nb_actions']),
        hidden_dim=int(checkpoint['hidden_dim']),
        dropout=float(checkpoint['dropout']),
    ).to(device)
    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    variant_tag = checkpoint.get('variant', 'task640')
    objective_name = checkpoint.get('objective', 'base')
    objective_config = checkpoint.get('objective_config', {})
    utility_temperature = float(checkpoint.get('utility_temperature', 0.25))
    state_variant = checkpoint.get('state_variant', 'task640_base')
    state_config = checkpoint.get('state_config', {})

    eval_dir = eval_dir_override or os.path.join(os.getcwd(), 'policy_eval', '{}_{}'.format(variant_tag, checkpoint['job_id']))
    os.makedirs(eval_dir, exist_ok=True)
    rollout_root = rollout_dir_override or os.path.join(os.getcwd(), 'teacher_actions', 'policy_rollouts', '{}_{}'.format(variant_tag, checkpoint['job_id']))
    os.makedirs(rollout_root, exist_ok=True)

    refs = compare_refs(
        subset_tag,
        task634_ref_summary,
        task635_ref_summary,
        task636_ref_summary,
        task639v3_ref_summary,
        task640v3_ref_summary,
        task640v2_ref_summary,
    )
    switch_values = parse_float_sweep(switch_cost, switch_cost_sweep)
    action_set = list(meta['task640_action_names'])
    switch_results = {}
    best_key = None
    best_summary = None
    best_seld = None

    for sc in switch_values:
        suffix = switch_cost_suffix(sc)
        rollout_dir = os.path.join(rollout_root, suffix)
        if os.path.isdir(rollout_dir):
            for name in glob.glob(os.path.join(rollout_dir, '*.csv')):
                os.remove(name)
        rollout_results = []
        for file_id in subset_file_ids:
            file_entry = dataset_payload['files'][file_id]
            rollout_results.append(rollout_file(
                model,
                file_id,
                file_entry,
                meta,
                device,
                switch_cost=sc,
                objective_name=objective_name,
                objective_config=objective_config,
                state_variant=state_variant,
                state_config=state_config,
            ))
        export_rollouts(rollout_dir, rollout_results)
        imitation_metrics = summarize_rollouts(
            rollout_results,
            meta,
            objective_name=objective_name,
            objective_config=objective_config,
            utility_temperature=utility_temperature,
        )
        induced_dir = os.path.join(induced_output_dir, suffix) if induced_output_dir else ''
        induced = evaluate_induced_seld_from_rollout_dir(
            rollout_dir=rollout_dir,
            evaluator_task_id=evaluator_task_id,
            evaluator_job_id=evaluator_job_id,
            device=device,
            subset_file_ids=subset_file_ids,
            subset_tag=subset_tag,
            oracle_suffix_tag='{}_{}_{}'.format(variant_tag, checkpoint['job_id'], suffix),
            force_rebuild=force_rebuild,
            induced_output_dir=induced_dir,
        )
        gaps = build_gaps(induced, refs)
        switch_results[suffix] = {
            'switch_cost': float(sc),
            'rollout_dir': rollout_dir,
            'imitation_metrics': imitation_metrics,
            'induced_seld': induced,
            'comparison_gaps': gaps,
        }
        seld = float(induced['SELD'])
        if best_seld is None or seld < best_seld:
            best_seld = seld
            best_key = suffix
            best_summary = switch_results[suffix]

    hold_subset = {
        'teacher_hold_near_best_ratio': best_summary['imitation_metrics'].get('teacher_hold_near_best_ratio'),
        'conditional_hold_activation_ratio': best_summary['imitation_metrics'].get('conditional_hold_activation_ratio'),
        'pred_hold_score_mean': best_summary['imitation_metrics'].get('hold_near_best_pred_hold_score_mean'),
        'pred_best_score_mean': best_summary['imitation_metrics'].get('hold_near_best_pred_best_score_mean'),
        'hold_chosen_ratio': best_summary['imitation_metrics'].get('hold_near_best_hold_chosen_ratio'),
        'conditional_activation_hold_chosen_ratio': best_summary['imitation_metrics'].get('conditional_hold_activation_hold_chosen_ratio'),
        'ordering_success_mean': best_summary['imitation_metrics'].get('hold_near_best_ordering_success_mean'),
        'pairwise_ordering_accuracy': best_summary['imitation_metrics'].get('hold_near_best_pairwise_ordering_accuracy'),
        'hold_would_win_without_switch_cost_ratio': best_summary['imitation_metrics'].get('hold_would_win_without_switch_cost_ratio'),
        'hold_would_win_after_target_shaping_ratio': best_summary['imitation_metrics'].get('hold_would_win_after_target_shaping_ratio'),
    }
    summary = {
        'variant': variant_tag,
        'checkpoint': checkpoint_path,
        'dataset_path': dataset_path,
        'teacher_task_id': str(teacher_task_id),
        'subset_manifest': subset_manifest,
        'subset_tag': subset_tag,
        'rollout_dir': best_summary['rollout_dir'],
        'rollout_dir_root': rollout_root,
        'action_set': action_set,
        'state_variant': state_variant,
        'state_description': checkpoint.get('state_description', 'task640 patch + context'),
        'state_feature_groups': checkpoint.get('state_feature_groups', []),
        'state_feature_notes': checkpoint.get('state_feature_notes', []),
        'loss_description': checkpoint.get('loss_description', 'soft preference distillation + top1 auxiliary CE'),
        'objective': checkpoint.get('objective', 'base'),
        'objective_config': checkpoint.get('objective_config', {}),
        'imitation_metrics': best_summary['imitation_metrics'],
        'hold_near_best_subset': hold_subset,
        'induced_seld': best_summary['induced_seld'],
        'comparison_refs': refs,
        'comparison_gaps': best_summary['comparison_gaps'],
        'switch_cost_results': switch_results,
        'best_switch_cost_by_induced_seld': best_key,
        'switch_cost': best_summary['switch_cost'],
        'hold_selection_diagnosis': build_hold_selection_diagnosis(best_summary['imitation_metrics']),
        'primary_selection_metric': 'induced_seld.SELD',
        'recommended_for_task64': False,
        'candidate_for_task64': bool(best_summary['induced_seld']['SELD'] < (refs.get('task636', 999.0) or 999.0)),
        'deprecated': False,
    }
    if str(state_variant).startswith('task641'):
        summary['experiment_purpose'] = 'task641 state-ablation evaluation on task640 all-prev-yaw utility dataset'
        summary['current_hypothesis'] = (
            'under-hold may come from insufficient temporal/alignment state, '
            'so task640v2_both objective is kept fixed while only state representation is strengthened'
        )
    else:
        summary['experiment_purpose'] = 'task640/task640v2 objective evaluation on all-prev-yaw utility dataset'
        summary['current_hypothesis'] = (
            'ordering and hold_near_best preservation may be the main bottleneck, '
            'so objective changes should be evaluated together with ordering metrics'
        )
    summary['interpretation'] = (
        '{} uses all-prev-yaw exact utility supervision and richer FOA patch state. '
        'This summary reports the best switch-cost config on the requested subset. '
        'Primary metric is induced SELD; ordering and hold_near_best metrics are reported to test whether the objective preserves teacher score structure. '
        'Hold diagnosis: {}'
    ).format(variant_tag, summary['hold_selection_diagnosis'])

    with open(os.path.join(eval_dir, 'summary.json'), 'w', encoding='utf-8') as fid:
        json.dump(summary, fid, indent=2, ensure_ascii=False)
    save_markdown_summary(os.path.join(eval_dir, 'summary.md'), summary)
    csv_path = os.path.join(eval_dir, 'summary.csv')
    with open(csv_path, 'w', encoding='utf-8', newline='') as fid:
        fieldnames = ['variant', 'subset_tag', 'best_switch_cost', 'induced_seld', 'hold_ratio', 'switch_rate', 'final_abs_yaw_mae', 'conditional_hold_activation_ratio', 'conditional_hold_activation_hold_chosen_ratio', 'pairwise_ordering_accuracy', 'hold_near_best_pairwise_ordering_accuracy', 'hold_vs_bad_ordering_accuracy', 'hold_would_win_without_switch_cost_ratio', 'hold_would_win_after_target_shaping_ratio', 'gap_to_task640v3', 'gap_to_task640v2', 'gap_to_task636', 'gap_to_task639v3', 'gap_to_lag_prev_teacher']
        writer = csv.DictWriter(fid, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow({
            'variant': variant_tag,
            'subset_tag': subset_tag,
            'best_switch_cost': best_summary['switch_cost'],
            'induced_seld': best_summary['induced_seld']['SELD'],
            'hold_ratio': best_summary['imitation_metrics']['hold_ratio'],
            'switch_rate': best_summary['imitation_metrics']['switch_rate'],
            'final_abs_ya   w_mae': best_summary['imitation_metrics']['final_absolute_yaw_sequence_mae'],
            'conditional_hold_activation_ratio': best_summary['imitation_metrics'].get('conditional_hold_activation_ratio'),
            'conditional_hold_activation_hold_chosen_ratio': best_summary['imitation_metrics'].get('conditional_hold_activation_hold_chosen_ratio'),
            'pairwise_ordering_accuracy': best_summary['imitation_metrics'].get('pairwise_ordering_accuracy'),
            'hold_near_best_pairwise_ordering_accuracy': best_summary['imitation_metrics'].get('hold_near_best_pairwise_ordering_accuracy'),
            'hold_vs_bad_ordering_accuracy': best_summary['imitation_metrics'].get('hold_vs_bad_ordering_accuracy'),
            'hold_would_win_without_switch_cost_ratio': best_summary['imitation_metrics'].get('hold_would_win_without_switch_cost_ratio'),
            'hold_would_win_after_target_shaping_ratio': best_summary['imitation_metrics'].get('hold_would_win_after_target_shaping_ratio'),
            'gap_to_task640v3': best_summary['comparison_gaps'].get('gap_to_task640v3_SELD'),
            'gap_to_task640v2': best_summary['comparison_gaps'].get('gap_to_task640v2_SELD'),
            'gap_to_task636': best_summary['comparison_gaps'].get('gap_to_task636_SELD'),
            'gap_to_task639v3': best_summary['comparison_gaps'].get('gap_to_task639v3_SELD'),
            'gap_to_lag_prev_teacher': best_summary['comparison_gaps'].get('gap_to_lag_prev_teacher_SELD'),
        })
    sweep_csv = os.path.join(eval_dir, 'switch_cost_sweep.csv')
    with open(sweep_csv, 'w', encoding='utf-8', newline='') as fid:
        fieldnames = ['switch_cost', 'induced_seld', 'hold_ratio', 'switch_rate', 'final_abs_yaw_mae', 'conditional_hold_activation_ratio', 'conditional_hold_activation_hold_chosen_ratio', 'pairwise_ordering_accuracy', 'hold_near_best_pairwise_ordering_accuracy', 'hold_vs_bad_ordering_accuracy', 'hold_would_win_without_switch_cost_ratio', 'hold_would_win_after_target_shaping_ratio', 'gap_to_task640v3', 'gap_to_task640v2', 'gap_to_task636', 'gap_to_task639v3', 'gap_to_lag_prev_teacher']
        writer = csv.DictWriter(fid, fieldnames=fieldnames)
        writer.writeheader()
        for key, item in switch_results.items():
            writer.writerow({
                'switch_cost': item['switch_cost'],
                'induced_seld': item['induced_seld']['SELD'],
                'hold_ratio': item['imitation_metrics']['hold_ratio'],
                'switch_rate': item['imitation_metrics']['switch_rate'],
                'final_abs_yaw_mae': item['imitation_metrics']['final_absolute_yaw_sequence_mae'],
                'conditional_hold_activation_ratio': item['imitation_metrics'].get('conditional_hold_activation_ratio'),
                'conditional_hold_activation_hold_chosen_ratio': item['imitation_metrics'].get('conditional_hold_activation_hold_chosen_ratio'),
                'pairwise_ordering_accuracy': item['imitation_metrics'].get('pairwise_ordering_accuracy'),
                'hold_near_best_pairwise_ordering_accuracy': item['imitation_metrics'].get('hold_near_best_pairwise_ordering_accuracy'),
                'hold_vs_bad_ordering_accuracy': item['imitation_metrics'].get('hold_vs_bad_ordering_accuracy'),
                'hold_would_win_without_switch_cost_ratio': item['imitation_metrics'].get('hold_would_win_without_switch_cost_ratio'),
                'hold_would_win_after_target_shaping_ratio': item['imitation_metrics'].get('hold_would_win_after_target_shaping_ratio'),
                'gap_to_task640v3': item['comparison_gaps'].get('gap_to_task640v3_SELD'),
                'gap_to_task640v2': item['comparison_gaps'].get('gap_to_task640v2_SELD'),
                'gap_to_task636': item['comparison_gaps'].get('gap_to_task636_SELD'),
                'gap_to_task639v3': item['comparison_gaps'].get('gap_to_task639v3_SELD'),
                'gap_to_lag_prev_teacher': item['comparison_gaps'].get('gap_to_lag_prev_teacher_SELD'),
            })
    return summary


def main():
    parser = argparse.ArgumentParser(description='Evaluate task640 checkpoint')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--dataset-path', required=True)
    parser.add_argument('--teacher-task-id', default='612')
    parser.add_argument('--evaluator-task-id', default='612')
    parser.add_argument('--evaluator-job-id', default='')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--subset-manifest', default='')
    parser.add_argument('--switch-cost', type=float, default=0.001)
    parser.add_argument('--switch-cost-sweep', default='')
    parser.add_argument('--rollout-dir-override', default='')
    parser.add_argument('--eval-dir-override', default='')
    parser.add_argument('--induced-output-dir', default='')
    parser.add_argument('--force-rebuild', action='store_true')
    parser.add_argument('--task634-ref-summary', default='')
    parser.add_argument('--task635-ref-summary', default='')
    parser.add_argument('--task636-ref-summary', default='')
    parser.add_argument('--task639v3-ref-summary', default='')
    parser.add_argument('--task640v3-ref-summary', default='')
    parser.add_argument('--task640v2-ref-summary', default='')
    args = parser.parse_args()

    evaluate_task640_checkpoint(
        checkpoint_path=args.checkpoint,
        dataset_path=args.dataset_path,
        teacher_task_id=args.teacher_task_id,
        evaluator_task_id=args.evaluator_task_id,
        evaluator_job_id=args.evaluator_job_id,
        device_arg=args.device,
        subset_manifest=args.subset_manifest,
        switch_cost=args.switch_cost,
        switch_cost_sweep=args.switch_cost_sweep,
        rollout_dir_override=args.rollout_dir_override,
        eval_dir_override=args.eval_dir_override,
        induced_output_dir=args.induced_output_dir,
        force_rebuild=args.force_rebuild,
        task634_ref_summary=args.task634_ref_summary,
        task635_ref_summary=args.task635_ref_summary,
        task636_ref_summary=args.task636_ref_summary,
        task639v3_ref_summary=args.task639v3_ref_summary,
        task640v3_ref_summary=args.task640v3_ref_summary,
        task640v2_ref_summary=args.task640v2_ref_summary,
    )


if __name__ == '__main__':
    main()
