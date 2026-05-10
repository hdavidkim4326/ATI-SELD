#!/usr/bin/env python3
import argparse
import copy
import glob
import json
import os
from time import gmtime, strftime

import numpy as np
import torch
import torch.nn as nn

import cls_data_generator
import cls_feature_class
import parameters
import seldnet_model
import train_seldnet
from cls_compute_seld_results import ComputeSELDResults
from task63_policy import (
    Task63APolicy,
    Task63BPolicy,
    Task632Policy,
    Task633Policy,
    Task634Policy,
    Task636Policy,
    action_space_size,
    build_rollout_sequences,
    build_teacher_sequences,
    ensure_dir,
    teacher_forced_states,
    load_policy_dataset,
    sanitize_tag,
    save_json,
    split_from_file_id,
    summarize_rollout_metrics,
    utility_action_metadata,
)


def pick_device(device_arg):
    if device_arg != 'auto':
        return torch.device(device_arg)
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def make_model(checkpoint, state_dim, nb_bins):
    if checkpoint['variant'] == 'task63a':
        return Task63APolicy(
            input_dim=state_dim * int(checkpoint['context_len']),
            nb_bins=nb_bins,
            hidden_dims=(int(checkpoint['hidden_dim']) * 2, int(checkpoint['hidden_dim']), max(int(checkpoint['hidden_dim']) // 2, 64)),
            dropout=float(checkpoint['dropout']),
        )
    if checkpoint['variant'] == 'task63b':
        return Task63BPolicy(
            input_dim=state_dim,
            nb_bins=nb_bins,
            hidden_dim=int(checkpoint['hidden_dim']),
            num_layers=2,
            dropout=float(checkpoint['dropout']),
        )
    if checkpoint['variant'] == 'task632':
        return Task632Policy(
            input_dim=state_dim,
            nb_bins=nb_bins,
            hidden_dim=int(checkpoint['hidden_dim']),
            num_layers=2,
            dropout=float(checkpoint['dropout']),
        )
    if checkpoint['variant'] in ('task634', 'task635'):
        return Task634Policy(
            input_dim=state_dim,
            nb_bins=nb_bins,
            hidden_dim=int(checkpoint['hidden_dim']),
            num_layers=1,
            dropout=float(checkpoint['dropout']),
        )
    if checkpoint['variant'] in ('task636', 'task636v2', 'task637', 'task638', 'task639', 'task639v2', 'task639v3'):
        return Task636Policy(
            input_dim=state_dim,
            nb_actions=nb_bins,
            hidden_dim=int(checkpoint['hidden_dim']),
            num_layers=1,
            dropout=float(checkpoint['dropout']),
        )
    return Task633Policy(
        input_dim=state_dim,
        nb_actions=nb_bins,
        hidden_dim=int(checkpoint['hidden_dim']),
        num_layers=2,
        dropout=float(checkpoint['dropout']),
    )


def export_rollouts_all_splits(model, checkpoint, dataset_payload, device, rollout_dir, keep_threshold=0.5, switch_cost=0.0):
    all_rollout_results = []
    for split_name in ('train', 'val'):
        _, rollout_results = build_rollout_sequences(
            model=model,
            variant=checkpoint['variant'],
            dataset_payload=dataset_payload,
            split_name=split_name,
            context_len=int(checkpoint['context_len']),
            device=device,
            keep_threshold=keep_threshold,
            switch_cost=switch_cost,
        )
        all_rollout_results.extend(rollout_results)

    from task63_policy import export_rollout_actions
    export_rollout_actions(rollout_dir, all_rollout_results, dataset_payload['meta'])
    return all_rollout_results


def find_teacher_seld(task_id, job_id):
    patterns = [
        os.path.join('logs', 'eval_task{}_{}_*_summary.txt'.format(task_id, job_id)),
        os.path.join('logs', 'task{}_{}_*_summary.txt'.format(task_id, job_id)),
    ]
    candidates = []
    for pattern in patterns:
        candidates.extend(glob.glob(pattern))
    if not candidates:
        return None
    latest = max(candidates, key=os.path.getmtime)
    with open(latest, 'r', encoding='utf-8') as fid:
        for line in fid:
            if line.startswith('SELD='):
                return float(line.strip().split('=', 1)[1])
            if 'SELD score (early stopping metric):' in line:
                tail = line.strip().split(':', 1)[1].strip().split()[0]
                return float(tail)
    return None


def normalize_file_id(file_name):
    return os.path.splitext(os.path.basename(str(file_name)))[0]


def load_subset_manifest(path):
    if not path:
        return None
    with open(path, 'r', encoding='utf-8') as fid:
        payload = json.load(fid)

    if isinstance(payload, list):
        file_ids = sorted({normalize_file_id(item) for item in payload})
        return {
            'tag': sanitize_tag(os.path.splitext(os.path.basename(path))[0]),
            'all_file_ids': file_ids,
            'train_file_ids': [fid for fid in file_ids if split_from_file_id(fid) == 'train'],
            'val_file_ids': [fid for fid in file_ids if split_from_file_id(fid) == 'val'],
        }

    def normalize_list(key_candidates):
        items = []
        for key in key_candidates:
            items.extend(payload.get(key, []) if isinstance(payload.get(key, []), list) else [])
        return sorted({normalize_file_id(item) for item in items})

    train_file_ids = normalize_list(['train_file_ids', 'train'])
    val_file_ids = normalize_list(['val_file_ids', 'val'])
    all_file_ids = normalize_list(['all_file_ids', 'file_ids', 'files'])
    if not all_file_ids:
        all_file_ids = sorted(set(train_file_ids + val_file_ids))
    if not train_file_ids:
        train_file_ids = [fid for fid in all_file_ids if split_from_file_id(fid) == 'train']
    if not val_file_ids:
        val_file_ids = [fid for fid in all_file_ids if split_from_file_id(fid) == 'val']

    return {
        'tag': sanitize_tag(payload.get('tag', os.path.splitext(os.path.basename(path))[0])),
        'all_file_ids': all_file_ids,
        'train_file_ids': train_file_ids,
        'val_file_ids': val_file_ids,
    }


def filter_dataset_payload(dataset_payload, allowed_file_ids=None):
    if not allowed_file_ids:
        return dataset_payload
    allowed = {normalize_file_id(file_id) for file_id in allowed_file_ids}
    return {
        'meta': dict(dataset_payload['meta']),
        'files': {
            file_id: file_entry
            for file_id, file_entry in dataset_payload['files'].items()
            if normalize_file_id(file_id) in allowed
        },
    }


def infer_splits_from_file_ids(file_ids):
    splits = []
    for file_id in file_ids or []:
        split_name = split_from_file_id(file_id)
        if split_name == 'train':
            splits.append(3)
        elif split_name == 'val':
            splits.append(4)
    return sorted(set(splits))


def infer_state_dim(dataset_payload, variant):
    for file_entry in dataset_payload['files'].values():
        states = teacher_forced_states(file_entry, dataset_payload['meta'], variant=variant)
        if states.shape[0] > 0:
            return int(states.shape[1])
    raise RuntimeError('No sequences available to infer state dimension')


def evaluate_induced_seld_from_rollout_dir(
    rollout_dir,
    evaluator_task_id,
    evaluator_job_id,
    device,
    subset_file_ids=None,
    subset_tag='all',
    oracle_suffix_tag='',
    force_rebuild=False,
    induced_output_dir='',
):
    evaluator_task_id = str(evaluator_task_id)
    evaluator_job_id = str(evaluator_job_id or 'oracle{}'.format(evaluator_task_id))
    eval_params = parameters.get_params(evaluator_task_id)
    reference_params = parameters.get_params(evaluator_task_id)
    reference_feat_cls = cls_feature_class.FeatureClass(reference_params, is_eval=False)
    eval_params['l2_enable'] = True
    eval_params['l2_mode'] = 'foa_external_yaw'
    eval_params['yaw_action_dir'] = rollout_dir
    eval_params['teacher_export_enable'] = False
    eval_params['oracle_suffix'] = sanitize_tag(
        oracle_suffix_tag or 'task63eval_external_{}_{}'.format(evaluator_task_id, subset_tag)
    )
    eval_params['normalized_wts_file_override'] = reference_feat_cls.get_normalized_wts_file()
    if subset_file_ids:
        eval_params['allowed_file_ids'] = sorted({normalize_file_id(file_id) for file_id in subset_file_ids})

    feat_cls = cls_feature_class.FeatureClass(eval_params, is_eval=False)
    norm_dir = feat_cls.get_normalized_feat_dir()
    label_dir = feat_cls.get_label_dir()
    need_build = force_rebuild
    if not os.path.isdir(norm_dir) or not any(name.endswith('.npy') for name in os.listdir(norm_dir)):
        need_build = True
    if label_dir is None or not os.path.isdir(label_dir) or not any(name.endswith('.npy') for name in os.listdir(label_dir)):
        need_build = True
    if need_build:
        feat_cls.extract_all_feature()
        feat_cls.preprocess_features()
        feat_cls.extract_all_labels()

    eval_splits = infer_splits_from_file_ids(subset_file_ids)
    if not eval_splits:
        eval_splits = [4] if '2024' in eval_params['dataset_dir'] else [4]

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

    out_dir = induced_output_dir or os.path.join(
        eval_params['dcase_output_dir'],
        '{}_{}_induced_{}'.format(
            sanitize_tag(os.path.basename(rollout_dir)),
            evaluator_task_id,
            strftime('%Y%m%d%H%M%S', gmtime()),
        ),
    )
    cls_feature_class.delete_and_create_folder(out_dir)
    test_loss = train_seldnet.test_epoch(data_gen_test, evaluator_model, criterion, out_dir, eval_params, device)
    score_obj = ComputeSELDResults(eval_params)
    ER, F, LE, DistE, RelDistE, LR, seld_scr, _ = score_obj.get_SELD_Results(out_dir)

    teacher_seld = find_teacher_seld(evaluator_task_id, evaluator_job_id)
    return {
        'task_id': evaluator_task_id,
        'job_id': evaluator_job_id,
        'model_path': model_path,
        'output_dir': out_dir,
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


def parse_keep_threshold_sweep(keep_threshold, keep_threshold_sweep):
    values = []
    if keep_threshold_sweep:
        tokens = str(keep_threshold_sweep).split(',')
        for token in tokens:
            token = token.strip()
            if not token:
                continue
            values.append(float(token))
    else:
        values.append(float(keep_threshold))
    dedup = []
    for val in values:
        if val not in dedup:
            dedup.append(val)
    return dedup or [0.5]


def keep_threshold_key(value):
    return '{:.1f}'.format(float(value))


def keep_threshold_suffix(value):
    return 'thr{}'.format(keep_threshold_key(value).replace('.', 'p'))


def switch_cost_key(value):
    value = float(value)
    key = ('{:.4f}'.format(value)).rstrip('0').rstrip('.')
    return key if key else '0'


def switch_cost_suffix(value):
    return 'sc{}'.format(switch_cost_key(value).replace('.', 'p'))


def load_optional_gap_refs(
    subset_tag,
    task634_ref_summary='',
    task635_ref_summary='',
    task636_ref_summary='',
    task639_ref_summary='',
    task639v3_ref_summary='',
):
    refs = {}
    if not subset_tag:
        return refs
    baseline_tags = [subset_tag]
    task632_tags = [subset_tag]
    task634_patterns = []
    task635_patterns = []
    task636_patterns = []
    task639_patterns = []
    task639v3_patterns = []
    if 'smallval' in subset_tag:
        baseline_tags.extend(['smallval', 'smallval8'])
        task632_tags.extend(['smallval', 'smallval8'])
        task634_patterns.extend([
            os.path.join(os.getcwd(), 'policy_eval', 'task634_*smallval*', 'summary_with_induced.json'),
            os.path.join(os.getcwd(), 'policy_eval', 'task634_*smallval*', 'summary.json'),
        ])
        task635_patterns.extend([
            os.path.join(os.getcwd(), 'policy_eval', 'task635_*smallval*', 'summary_with_induced.json'),
            os.path.join(os.getcwd(), 'policy_eval', 'task635_*smallval*', 'summary.json'),
        ])
        task636_patterns.extend([
            os.path.join(os.getcwd(), 'policy_eval', 'task636_*smallval*', 'summary.json'),
        ])
        task639_patterns.extend([
            os.path.join(os.getcwd(), 'policy_eval', 'task639_*smallval*', 'summary.json'),
        ])
        task639v3_patterns.extend([
            os.path.join(os.getcwd(), 'policy_eval', 'task639v3_*smallval*', 'summary.json'),
        ])
    if 'smoke' in subset_tag:
        baseline_tags.append('smoke')
        task632_tags.append('smoke')
        task634_patterns.extend([
            os.path.join(os.getcwd(), 'policy_eval', 'task634_*smoke*', 'summary_with_induced.json'),
            os.path.join(os.getcwd(), 'policy_eval', 'task634_*smoke*', 'summary.json'),
        ])
        task635_patterns.extend([
            os.path.join(os.getcwd(), 'policy_eval', 'task635_*smoke*', 'summary_with_induced.json'),
            os.path.join(os.getcwd(), 'policy_eval', 'task635_*smoke*', 'summary.json'),
        ])
        task636_patterns.extend([
            os.path.join(os.getcwd(), 'policy_eval', 'task636_*smoke*', 'summary.json'),
        ])
        task639_patterns.extend([
            os.path.join(os.getcwd(), 'policy_eval', 'task639_*smoke*', 'summary.json'),
        ])
        task639v3_patterns.extend([
            os.path.join(os.getcwd(), 'policy_eval', 'task639v3_*smoke*', 'summary.json'),
        ])
    baseline_tags = list(dict.fromkeys(baseline_tags))
    task632_tags = list(dict.fromkeys(task632_tags))

    for baseline_tag in baseline_tags:
        baseline_path = os.path.join(os.getcwd(), 'results_l2', 'baselines', baseline_tag, 'summary.json')
        if not os.path.isfile(baseline_path):
            continue
        with open(baseline_path, 'r', encoding='utf-8') as fid:
            baseline = json.load(fid)
        refs['baseline_summary_path'] = baseline_path
        refs['always_hold_neutral'] = baseline['baselines']['always_hold_neutral']['induced_seld']['SELD']
        refs['most_freq_abs_train'] = baseline['baselines']['most_freq_abs_train']['induced_seld']['SELD']
        refs['lag_prev_teacher'] = baseline['baselines']['lag_prev_teacher']['induced_seld']['SELD']
        refs['teacher_oracle_subset_ref'] = baseline['native_oracle_subset_ref']['SELD']
        break

    for task632_tag in task632_tags:
        task632_path = os.path.join(os.getcwd(), 'results_l2', 'task632_debug', task632_tag, 'summary.json')
        if not os.path.isfile(task632_path):
            continue
        with open(task632_path, 'r', encoding='utf-8') as fid:
            task632 = json.load(fid)
        refs['task632_summary_path'] = task632_path
        if task632.get('induced_seld') is not None:
            refs['task632'] = task632['induced_seld']['SELD']
        break

    task634_candidates = []
    if task634_ref_summary and os.path.isfile(task634_ref_summary):
        task634_path = task634_ref_summary
    else:
        for pattern in task634_patterns:
            task634_candidates.extend(glob.glob(pattern))
        task634_candidates = [path for path in task634_candidates if os.path.isfile(path)]
        task634_path = max(task634_candidates, key=os.path.getmtime) if task634_candidates else ''
    if task634_path:
        with open(task634_path, 'r', encoding='utf-8') as fid:
            task634 = json.load(fid)
        refs['task634_summary_path'] = task634_path
        induced = task634.get('induced_seld')
        if induced is not None and 'SELD' in induced:
            refs['task634'] = induced['SELD']
    task635_candidates = []
    if task635_ref_summary and os.path.isfile(task635_ref_summary):
        task635_path = task635_ref_summary
    else:
        for pattern in task635_patterns:
            task635_candidates.extend(glob.glob(pattern))
        task635_candidates = [path for path in task635_candidates if os.path.isfile(path)]
        task635_path = max(task635_candidates, key=os.path.getmtime) if task635_candidates else ''
    if task635_path:
        with open(task635_path, 'r', encoding='utf-8') as fid:
            task635 = json.load(fid)
        refs['task635_summary_path'] = task635_path
        induced = task635.get('induced_seld')
        if induced is not None and 'SELD' in induced:
            refs['task635'] = induced['SELD']

    task636_candidates = []
    if task636_ref_summary and os.path.isfile(task636_ref_summary):
        task636_path = task636_ref_summary
    else:
        for pattern in task636_patterns:
            task636_candidates.extend(glob.glob(pattern))
        task636_candidates = [path for path in task636_candidates if os.path.isfile(path)]
        task636_path = max(task636_candidates, key=os.path.getmtime) if task636_candidates else ''
    if task636_path:
        with open(task636_path, 'r', encoding='utf-8') as fid:
            task636 = json.load(fid)
        refs['task636_summary_path'] = task636_path
        induced = task636.get('induced_seld')
        if induced is not None and 'SELD' in induced:
            refs['task636'] = induced['SELD']
    task639_candidates = []
    if task639_ref_summary and os.path.isfile(task639_ref_summary):
        task639_path = task639_ref_summary
    else:
        for pattern in task639_patterns:
            task639_candidates.extend(glob.glob(pattern))
        task639_candidates = [path for path in task639_candidates if os.path.isfile(path)]
        task639_path = max(task639_candidates, key=os.path.getmtime) if task639_candidates else ''
    if task639_path:
        with open(task639_path, 'r', encoding='utf-8') as fid:
            task639 = json.load(fid)
        refs['task639_summary_path'] = task639_path
        induced = task639.get('induced_seld')
        if induced is not None and 'SELD' in induced:
            refs['task639'] = induced['SELD']
    task639v3_candidates = []
    if task639v3_ref_summary and os.path.isfile(task639v3_ref_summary):
        task639v3_path = task639v3_ref_summary
    else:
        for pattern in task639v3_patterns:
            task639v3_candidates.extend(glob.glob(pattern))
        task639v3_candidates = [path for path in task639v3_candidates if os.path.isfile(path)]
        task639v3_path = max(task639v3_candidates, key=os.path.getmtime) if task639v3_candidates else ''
    if task639v3_path:
        with open(task639v3_path, 'r', encoding='utf-8') as fid:
            task639v3 = json.load(fid)
        refs['task639v3_summary_path'] = task639v3_path
        induced = task639v3.get('induced_seld')
        if induced is not None and 'SELD' in induced:
            refs['task639v3'] = induced['SELD']
    return refs


def build_gap_summary(induced_summary, gap_refs):
    if induced_summary is None:
        return None
    summary = {}
    induced_seld = float(induced_summary['SELD'])
    for key in ('always_hold_neutral', 'most_freq_abs_train', 'lag_prev_teacher', 'task632', 'task634', 'task635', 'task636', 'task639', 'task639v3', 'teacher_oracle_subset_ref'):
        if key not in gap_refs:
            continue
        ref_val = float(gap_refs[key])
        summary[key] = ref_val
        summary['gap_to_{}_SELD'.format(key)] = float(induced_seld - ref_val)
        summary['beats_{}'.format(key)] = bool(induced_seld < ref_val)

    required_keys = ('always_hold_neutral', 'most_freq_abs_train', 'lag_prev_teacher', 'task632')
    if all(key in gap_refs for key in required_keys):
        summary['passes_smallval_acceptance'] = bool(
            induced_seld < float(gap_refs['always_hold_neutral']) and
            induced_seld < float(gap_refs['most_freq_abs_train']) and
            induced_seld < float(gap_refs['lag_prev_teacher']) and
            induced_seld < float(gap_refs['task632'])
        )
    return summary


def rollout_signature(rollout_results):
    payload = []
    for rollout in sorted(rollout_results, key=lambda item: item.file_id):
        payload.append({
            'file_id': rollout.file_id,
            'pred_action_ids': np.asarray(rollout.pred_action_ids, dtype=np.int64).tolist(),
            'pred_bins': np.asarray(rollout.pred_bins, dtype=np.int64).tolist(),
        })
    return json.dumps(payload, sort_keys=True, ensure_ascii=False)


def export_rollouts_for_split_names(
    model,
    checkpoint,
    dataset_payload,
    device,
    split_names,
    rollout_dir,
    keep_threshold=0.5,
    switch_cost=0.0,
    tau_hold=0.0,
    tau_margin=0.0,
    tau_amb=None,
    tau_hold_amb=0.0,
    score_temperature=1.0,
):
    all_rollout_results = []
    for split_name in split_names:
        _, rollout_results = build_rollout_sequences(
            model=model,
            variant=checkpoint['variant'],
            dataset_payload=dataset_payload,
            split_name=split_name,
            context_len=int(checkpoint['context_len']),
            device=device,
            keep_threshold=keep_threshold,
            switch_cost=switch_cost,
            tau_hold=tau_hold,
            tau_margin=tau_margin,
            tau_amb=tau_amb,
            tau_hold_amb=tau_hold_amb,
            score_temperature=score_temperature,
        )
        all_rollout_results.extend(rollout_results)

    from task63_policy import export_rollout_actions
    export_rollout_actions(rollout_dir, all_rollout_results, dataset_payload['meta'])
    return all_rollout_results


def parse_float_sweep(default_value, sweep_text):
    values = []
    raw = str(sweep_text or '').strip()
    if raw:
        for token in raw.split(','):
            token = token.strip()
            if token:
                values.append(float(token))
    if not values:
        values = [float(default_value)]
    dedup = []
    for value in values:
        if value not in dedup:
            dedup.append(value)
    return dedup


def parse_switch_cost_sweep(default_value, sweep_text):
    return parse_float_sweep(default_value, sweep_text)


def parse_tau_sweep(default_value, sweep_text):
    return parse_float_sweep(default_value, sweep_text)


def parse_optional_tau_sweep(default_value, sweep_text):
    values = []
    raw = str(sweep_text or '').strip()
    if raw:
        tokens = raw.split(',')
    elif default_value is None:
        tokens = []
    else:
        tokens = [default_value]
    for token in tokens:
        token = str(token).strip()
        if not token:
            continue
        if token.lower() in ('disabled', 'none', 'off'):
            values.append(None)
        else:
            values.append(float(token))
    if not values:
        values = [default_value]
    dedup = []
    for value in values:
        if value not in dedup:
            dedup.append(value)
    return dedup


def optional_tau_key(value):
    if value is None:
        return 'off'
    return switch_cost_key(value)


def save_switch_sweep_artifacts(eval_dir, results, subset_tag):
    if not results:
        return
    csv_path = os.path.join(eval_dir, 'sweep_results.csv')
    summary_csv_path = os.path.join(eval_dir, 'summary.csv')
    json_path = os.path.join(eval_dir, 'sweep_results.json')
    md_path = os.path.join(eval_dir, 'sweep_results.md')
    rows = []
    def safe_float(value):
        return float('nan') if value is None else float(value)
    for key, payload in results.items():
        metrics = payload.get('imitation_metrics') or {}
        induced = payload.get('induced_seld') or {}
        gaps = payload.get('comparison_gaps') or {}
        rows.append({
            'switch_cost': float(payload.get('switch_cost', key)),
            'tau_hold': float(payload.get('tau_hold', 0.0)),
            'tau_margin': float(payload.get('tau_margin', 0.0)),
            'tau_amb': 'disabled' if payload.get('tau_amb') is None else float(payload.get('tau_amb')),
            'tau_hold_amb': float(payload.get('tau_hold_amb', 0.0)),
            'score_temperature': float(payload.get('score_temperature', 1.0)),
            'induced_seld': safe_float(induced.get('SELD', float('nan'))),
            'gap_to_lag_prev_teacher': safe_float(gaps.get('gap_to_lag_prev_teacher_SELD', float('nan'))),
            'switch_rate': safe_float(metrics.get('switch_rate', float('nan'))),
            'final_abs_yaw_mae': safe_float(metrics.get('final_absolute_yaw_sequence_mae', float('nan'))),
            'action_accuracy': safe_float(metrics.get('action_accuracy', float('nan'))),
            'hold_ratio': safe_float(metrics.get('hold_ratio', float('nan'))),
        })
    rows = sorted(
        rows,
        key=lambda row: (
            row['switch_cost'],
            row['tau_hold'],
            row['tau_margin'],
            -1.0 if row['tau_amb'] == 'disabled' else float(row['tau_amb']),
            row['tau_hold_amb'],
            row['score_temperature'],
        ),
    )
    header = 'switch_cost,tau_hold,tau_margin,tau_amb,tau_hold_amb,score_temperature,induced_seld,gap_to_lag_prev_teacher,switch_rate,final_abs_yaw_mae,action_accuracy,hold_ratio\n'
    for path in (csv_path, summary_csv_path):
        with open(path, 'w', encoding='utf-8') as fid:
            fid.write(header)
            for row in rows:
                fid.write('{switch_cost},{tau_hold},{tau_margin},{tau_amb},{tau_hold_amb},{score_temperature},{induced_seld},{gap_to_lag_prev_teacher},{switch_rate},{final_abs_yaw_mae},{action_accuracy},{hold_ratio}\n'.format(**row))
    save_json(json_path, {'subset_tag': subset_tag, 'rows': rows})
    with open(md_path, 'w', encoding='utf-8') as fid:
        fid.write('# Switch Sweep Summary\n\n')
        fid.write('| switch_cost | tau_hold | tau_margin | tau_amb | tau_hold_amb | temperature | induced SELD | gap to lag_prev_teacher | switch rate | final abs yaw MAE | action acc | hold ratio |\n')
        fid.write('|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n')
        for row in rows:
            fid.write('| {switch_cost:.4f} | {tau_hold:.4f} | {tau_margin:.4f} | {tau_amb} | {tau_hold_amb:.4f} | {score_temperature:.4f} | {induced_seld:.6f} | {gap_to_lag_prev_teacher:.6f} | {switch_rate:.6f} | {final_abs_yaw_mae:.6f} | {action_accuracy:.6f} | {hold_ratio:.6f} |\n'.format(**row))


def write_policy_summary_md(eval_dir, summary, checkpoint):
    path = os.path.join(eval_dir, 'summary.md')
    comparison = summary.get('comparison_gaps') or {}
    metrics = summary.get('imitation_metrics') or {}
    induced = summary.get('induced_seld') or {}
    action_set = summary.get('action_set') or []
    if checkpoint['variant'] == 'task639v3':
        target_definition = (
            'temperature-softmax over teacher utility, then hold probability is boosted when hold is near-best '
            'according to hold-aware margin and top1-top2 near-tie structure'
        )
    else:
        target_definition = 'see checkpoint variant defaults'
    with open(path, 'w', encoding='utf-8') as fid:
        fid.write('# Policy Eval Summary\n\n')
        if summary.get('experiment_purpose'):
            fid.write('- experiment_purpose: `{}`\n'.format(summary.get('experiment_purpose')))
        if summary.get('evaluation_variant'):
            fid.write('- evaluation_variant: `{}`\n'.format(summary.get('evaluation_variant')))
        fid.write('- variant: `{}`\n'.format(checkpoint['variant']))
        fid.write('- teacher_task_id: `{}`\n'.format(summary.get('teacher_task_id')))
        fid.write('- subset_tag: `{}`\n'.format(summary.get('subset_tag')))
        fid.write('- action_set: `{}`\n'.format(', '.join(map(str, action_set))))
        fid.write('- model_structure: `1-layer GRU shared encoder + preference/utility head`\n')
        fid.write('- target_definition: `{}`\n'.format(target_definition))
        fid.write('- inference_rule: `argmax(score/T - lambda_switch * switch_cost)` with optional hold-vs-best, best-vs-second, ambiguity-aware hold calibration\n')
        if checkpoint['variant'] == 'task639v3':
            fid.write('- hold_aware_margin: `{}`\n'.format(checkpoint.get('hold_aware_margin')))
            fid.write('- hold_aware_tie_margin: `{}`\n'.format(checkpoint.get('hold_aware_tie_margin')))
            fid.write('- hold_aware_boost: `{}`\n'.format(checkpoint.get('hold_aware_boost')))
        if summary.get('calibration_rules'):
            fid.write('- calibration_rules: `{}`\n'.format(summary.get('calibration_rules')))
        if summary.get('sweep_grid'):
            fid.write('- sweep_grid: `{}`\n'.format(summary.get('sweep_grid')))
        fid.write('\n## Main Result\n')
        if induced:
            fid.write('- induced SELD: `{:.6f}`\n'.format(float(induced.get('SELD', float('nan')))))
        for key in ['action_accuracy', 'final_absolute_yaw_sequence_mae', 'hold_ratio', 'switch_rate', 'pred_action_entropy_mean']:
            if key in metrics:
                fid.write('- {}: `{}`\n'.format(key, metrics[key]))
        fid.write('\n## Baseline Comparison\n')
        for key, value in comparison.items():
            fid.write('- {}: `{}`\n'.format(key, value))
        if summary.get('best_switch_cost_by_induced_seld') is not None:
            fid.write('\n## Best Switch Config\n')
            fid.write('- best_switch_cost_by_induced_seld: `{}`\n'.format(summary.get('best_switch_cost_by_induced_seld')))
            fid.write('- best_tau_hold_by_induced_seld: `{}`\n'.format(summary.get('best_tau_hold_by_induced_seld')))
            fid.write('- best_tau_margin_by_induced_seld: `{}`\n'.format(summary.get('best_tau_margin_by_induced_seld')))
            fid.write('- best_tau_amb_by_induced_seld: `{}`\n'.format(summary.get('best_tau_amb_by_induced_seld')))
            fid.write('- best_tau_hold_amb_by_induced_seld: `{}`\n'.format(summary.get('best_tau_hold_amb_by_induced_seld')))
            fid.write('- best_score_temperature_by_induced_seld: `{}`\n'.format(summary.get('best_score_temperature_by_induced_seld')))


def evaluate_checkpoint(
    checkpoint_path,
    dataset_path='',
    teacher_task_id='612',
    evaluator_task_id='',
    evaluator_job_id='',
    device_arg='auto',
    force_rebuild=False,
    skip_induced_seld=False,
    subset_manifest_path='',
    rollout_dir_override='',
    eval_dir_override='',
    induced_output_dir='',
    keep_threshold=0.5,
    keep_threshold_sweep='',
    task634_ref_summary='',
    task635_ref_summary='',
    task636_ref_summary='',
    task639_ref_summary='',
    task639v3_ref_summary='',
    switch_cost=0.01,
    switch_cost_sweep='',
    tau_hold=0.0,
    tau_hold_sweep='',
    tau_margin=0.0,
    tau_margin_sweep='',
    tau_amb=None,
    tau_amb_sweep='',
    tau_hold_amb=0.0,
    tau_hold_amb_sweep='',
    score_temperature=1.0,
    score_temperature_sweep='',
    evaluation_variant='',
    experiment_purpose='',
):
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    dataset_path = dataset_path or checkpoint['dataset_path']
    dataset_payload = load_policy_dataset(dataset_path)
    subset_manifest = load_subset_manifest(subset_manifest_path)
    subset_file_ids = None if subset_manifest is None else subset_manifest['all_file_ids']
    filtered_payload = filter_dataset_payload(dataset_payload, subset_file_ids)
    if not filtered_payload['files']:
        raise RuntimeError('No files left after applying subset manifest: {}'.format(subset_manifest_path))

    meta = filtered_payload['meta']
    device = pick_device(device_arg)
    state_dim = infer_state_dim(filtered_payload, checkpoint['variant'])
    nb_bins = action_space_size(meta, checkpoint['variant'])
    action_set = utility_action_metadata(meta, checkpoint['variant'])['names'] if checkpoint['variant'] in ('task636', 'task636v2', 'task637', 'task638', 'task639', 'task639v2', 'task639v3') else []

    model = make_model(checkpoint, state_dim, nb_bins).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()

    if subset_manifest is None:
        metric_split_names = ['val']
        export_split_names = ['train', 'val']
    else:
        metric_split_names = sorted({file_entry['split'] for file_entry in filtered_payload['files'].values()})
        export_split_names = metric_split_names

    policy_tag = sanitize_tag('{}_{}'.format(checkpoint['variant'], checkpoint['job_id']))
    subset_tag = 'all'
    if subset_manifest is not None:
        subset_tag = subset_manifest['tag']
    gap_refs = load_optional_gap_refs(
        subset_tag,
        task634_ref_summary=task634_ref_summary,
        task635_ref_summary=task635_ref_summary,
        task636_ref_summary=task636_ref_summary,
        task639_ref_summary=task639_ref_summary,
        task639v3_ref_summary=task639v3_ref_summary,
    )

    threshold_values = [float(keep_threshold)]
    if checkpoint['variant'] in ('task634', 'task635'):
        threshold_values = parse_keep_threshold_sweep(keep_threshold, keep_threshold_sweep)
    elif checkpoint['variant'] in ('task636', 'task636v2', 'task637', 'task638', 'task639', 'task639v2', 'task639v3'):
        switch_values = parse_switch_cost_sweep(switch_cost, switch_cost_sweep)
        tau_hold_values = parse_tau_sweep(tau_hold, tau_hold_sweep)
        tau_margin_values = parse_tau_sweep(tau_margin, tau_margin_sweep)
        tau_amb_values = parse_optional_tau_sweep(tau_amb, tau_amb_sweep)
        tau_hold_amb_values = parse_tau_sweep(tau_hold_amb, tau_hold_amb_sweep)
        score_temperature_values = parse_float_sweep(score_temperature, score_temperature_sweep)
        threshold_values = [
            {
                'switch_cost': float(sc),
                'tau_hold': float(th),
                'tau_margin': float(tm),
                'tau_amb': ta,
                'tau_hold_amb': float(tha),
                'score_temperature': float(temp),
            }
            for sc in switch_values
            for th in tau_hold_values
            for tm in tau_margin_values
            for ta in tau_amb_values
            for tha in tau_hold_amb_values
            for temp in score_temperature_values
        ]

    rollout_dir_root = rollout_dir_override or os.path.join(os.getcwd(), 'teacher_actions', 'policy_rollouts', policy_tag)
    threshold_results = {}
    induced_cache = {}
    for thr in threshold_values:
        if checkpoint['variant'] in ('task636', 'task636v2', 'task637', 'task638', 'task639', 'task639v2', 'task639v3'):
            active_switch_cost = float(thr['switch_cost'])
            active_tau_hold = float(thr.get('tau_hold', 0.0))
            active_tau_margin = float(thr.get('tau_margin', 0.0))
            active_tau_amb = thr.get('tau_amb')
            active_tau_hold_amb = float(thr.get('tau_hold_amb', 0.0))
            active_score_temperature = float(thr.get('score_temperature', 1.0))
            thr_key = 'sc{}_th{}_tm{}_ta{}_tha{}_temp{}'.format(
                switch_cost_key(active_switch_cost),
                switch_cost_key(active_tau_hold),
                switch_cost_key(active_tau_margin),
                optional_tau_key(active_tau_amb),
                switch_cost_key(active_tau_hold_amb),
                switch_cost_key(active_score_temperature),
            )
            thr_suffix = thr_key.replace('.', 'p')
        else:
            thr_key = keep_threshold_key(thr)
            thr_suffix = keep_threshold_suffix(thr)
            active_switch_cost = float(switch_cost)
            active_tau_hold = 0.0
            active_tau_margin = 0.0
            active_tau_amb = None
            active_tau_hold_amb = 0.0
            active_score_temperature = 1.0
        if checkpoint['variant'] in ('task634', 'task635', 'task636', 'task636v2', 'task637', 'task638', 'task639', 'task639v2', 'task639v3') and len(threshold_values) > 1:
            rollout_dir = os.path.join(rollout_dir_root, thr_suffix)
        else:
            rollout_dir = rollout_dir_root

        cls_feature_class.delete_and_create_folder(rollout_dir)
        export_rollouts_for_split_names(
            model,
            checkpoint,
            filtered_payload,
            device,
            export_split_names,
            rollout_dir,
            keep_threshold=thr if checkpoint['variant'] in ('task634', 'task635') else keep_threshold,
            switch_cost=active_switch_cost,
            tau_hold=active_tau_hold,
            tau_margin=active_tau_margin,
            tau_amb=active_tau_amb,
            tau_hold_amb=active_tau_hold_amb,
            score_temperature=active_score_temperature,
        )

        metric_rollout_results = []
        for split_name in metric_split_names:
            _, rollout_results = build_rollout_sequences(
                model=model,
                variant=checkpoint['variant'],
                dataset_payload=filtered_payload,
                split_name=split_name,
                context_len=int(checkpoint['context_len']),
                device=device,
                keep_threshold=thr if checkpoint['variant'] in ('task634', 'task635') else keep_threshold,
                switch_cost=active_switch_cost,
                tau_hold=active_tau_hold,
                tau_margin=active_tau_margin,
                tau_amb=active_tau_amb,
                tau_hold_amb=active_tau_hold_amb,
                score_temperature=active_score_temperature,
            )
            metric_rollout_results.extend(rollout_results)
        imitation_metrics = summarize_rollout_metrics(metric_rollout_results, meta, variant=checkpoint['variant'])

        induced_summary = None
        if not skip_induced_seld:
            signature = rollout_signature(metric_rollout_results)
            if signature in induced_cache:
                induced_summary = copy.deepcopy(induced_cache[signature])
            else:
                if induced_output_dir:
                    if checkpoint['variant'] in ('task634', 'task635', 'task636', 'task636v2', 'task637', 'task638', 'task639', 'task639v2', 'task639v3') and len(threshold_values) > 1:
                        threshold_induced_output_dir = os.path.join(induced_output_dir, thr_suffix)
                    else:
                        threshold_induced_output_dir = induced_output_dir
                elif checkpoint['variant'] in ('task634', 'task635'):
                    threshold_induced_output_dir = os.path.join(
                        os.getcwd(),
                        'results_audio',
                        '{}_{}_{}_induced_{}'.format(
                            policy_tag,
                            str(evaluator_task_id or teacher_task_id),
                            thr_suffix,
                            subset_tag,
                        ),
                    )
                else:
                    threshold_induced_output_dir = ''

                induced_summary = evaluate_induced_seld_from_rollout_dir(
                    rollout_dir=rollout_dir,
                    evaluator_task_id=str(evaluator_task_id or teacher_task_id),
                    evaluator_job_id=str(evaluator_job_id or 'oracle{}'.format(evaluator_task_id or teacher_task_id)),
                    device=device,
                    subset_file_ids=subset_file_ids,
                    subset_tag=subset_tag,
                    oracle_suffix_tag='task63eval_{}_{}_{}_{}'.format(
                        policy_tag,
                        str(evaluator_task_id or teacher_task_id),
                        subset_tag,
                        thr_suffix,
                    ),
                    force_rebuild=force_rebuild,
                    induced_output_dir=threshold_induced_output_dir,
                )
                induced_cache[signature] = copy.deepcopy(induced_summary)

        threshold_results[thr_key] = {
            'keep_threshold': float(thr) if checkpoint['variant'] in ('task634', 'task635') else float(keep_threshold),
            'switch_cost': active_switch_cost,
            'tau_hold': active_tau_hold,
            'tau_margin': active_tau_margin,
            'tau_amb': active_tau_amb,
            'tau_hold_amb': active_tau_hold_amb,
            'score_temperature': active_score_temperature,
            'rollout_dir': rollout_dir,
            'imitation_metrics': imitation_metrics,
            'induced_seld': induced_summary,
            'comparison_gaps': build_gap_summary(induced_summary, gap_refs),
        }

    best_threshold_key = None
    if checkpoint['variant'] in ('task634', 'task635', 'task636', 'task636v2', 'task637', 'task638', 'task639', 'task639v2', 'task639v3') and threshold_results:
        candidate_items = [
            (key, payload) for key, payload in threshold_results.items()
            if payload.get('induced_seld') is not None
        ]
        if candidate_items:
            best_threshold_key = min(candidate_items, key=lambda item: item[1]['induced_seld']['SELD'])[0]
        else:
            best_threshold_key = min(
                threshold_results.items(),
                key=lambda item: item[1]['imitation_metrics'].get('final_absolute_yaw_sequence_mae', 1e9),
            )[0]
    elif threshold_results:
        best_threshold_key = next(iter(threshold_results.keys()))

    best_threshold_payload = threshold_results[best_threshold_key] if best_threshold_key is not None else None
    rollout_dir = '' if best_threshold_payload is None else best_threshold_payload['rollout_dir']
    imitation_metrics = None if best_threshold_payload is None else best_threshold_payload['imitation_metrics']
    induced_summary = None if best_threshold_payload is None else best_threshold_payload['induced_seld']

    eval_dir = ensure_dir(eval_dir_override or os.path.join(os.getcwd(), 'policy_eval', policy_tag))
    summary = {
        'checkpoint': checkpoint_path,
        'dataset_path': dataset_path,
        'teacher_task_id': str(teacher_task_id),
        'action_set': action_set,
        'subset_manifest': subset_manifest_path,
        'subset_tag': subset_tag,
        'rollout_dir': rollout_dir,
        'rollout_dir_root': rollout_dir_root,
        'imitation_metrics': imitation_metrics,
        'induced_seld': induced_summary,
        'comparison_refs': gap_refs,
        'comparison_gaps': None if best_threshold_payload is None else best_threshold_payload['comparison_gaps'],
        'evaluation_variant': evaluation_variant or checkpoint['variant'],
        'experiment_purpose': experiment_purpose,
        'calibration_rules': {
            'hold_vs_best_margin_rule': 'choose hold if best_nonhold - hold <= tau_hold',
            'best_vs_second_margin_rule': 'choose hold if best - second <= tau_margin',
            'ambiguity_hold_rule': 'choose hold if ambiguity >= tau_amb and best_nonhold - hold <= tau_hold_amb',
            'temperature_rule': 'score = score / T before switch cost and hold competition',
        } if checkpoint['variant'] in ('task636', 'task636v2', 'task637', 'task638', 'task639', 'task639v2', 'task639v3') else None,
        'sweep_grid': {
            'switch_costs': parse_switch_cost_sweep(switch_cost, switch_cost_sweep) if checkpoint['variant'] in ('task636', 'task636v2', 'task637', 'task638', 'task639', 'task639v2', 'task639v3') else None,
            'tau_holds': parse_tau_sweep(tau_hold, tau_hold_sweep) if checkpoint['variant'] in ('task636', 'task636v2', 'task637', 'task638', 'task639', 'task639v2', 'task639v3') else None,
            'tau_margins': parse_tau_sweep(tau_margin, tau_margin_sweep) if checkpoint['variant'] in ('task636', 'task636v2', 'task637', 'task638', 'task639', 'task639v2', 'task639v3') else None,
            'tau_ambs': parse_optional_tau_sweep(tau_amb, tau_amb_sweep) if checkpoint['variant'] in ('task636', 'task636v2', 'task637', 'task638', 'task639', 'task639v2', 'task639v3') else None,
            'tau_hold_ambs': parse_tau_sweep(tau_hold_amb, tau_hold_amb_sweep) if checkpoint['variant'] in ('task636', 'task636v2', 'task637', 'task638', 'task639', 'task639v2', 'task639v3') else None,
            'score_temperatures': parse_float_sweep(score_temperature, score_temperature_sweep) if checkpoint['variant'] in ('task636', 'task636v2', 'task637', 'task638', 'task639', 'task639v2', 'task639v3') else None,
        },
        'threshold_results': threshold_results if checkpoint['variant'] in ('task634', 'task635') else None,
        'best_threshold_by_induced_seld': best_threshold_key if checkpoint['variant'] in ('task634', 'task635') else None,
        'switch_cost_results': threshold_results if checkpoint['variant'] in ('task636', 'task636v2', 'task637', 'task638', 'task639', 'task639v2', 'task639v3') else None,
        'best_switch_cost_by_induced_seld': best_threshold_key if checkpoint['variant'] in ('task636', 'task636v2', 'task637', 'task638', 'task639', 'task639v2', 'task639v3') else None,
        'best_tau_hold_by_induced_seld': None if best_threshold_payload is None else best_threshold_payload.get('tau_hold'),
        'best_tau_margin_by_induced_seld': None if best_threshold_payload is None else best_threshold_payload.get('tau_margin'),
        'best_tau_amb_by_induced_seld': None if best_threshold_payload is None else best_threshold_payload.get('tau_amb'),
        'best_tau_hold_amb_by_induced_seld': None if best_threshold_payload is None else best_threshold_payload.get('tau_hold_amb'),
        'best_score_temperature_by_induced_seld': None if best_threshold_payload is None else best_threshold_payload.get('score_temperature'),
        'switch_cost': None if best_threshold_payload is None else best_threshold_payload.get('switch_cost'),
        'primary_selection_metric': 'induced_seld.SELD',
        'recommended_for_task64': False,
        'candidate_for_task64': checkpoint['variant'] in ('task636', 'task636v2', 'task637', 'task638', 'task639', 'task639v2', 'task639v3'),
        'deprecated': checkpoint['variant'] in ('task63b', 'task633'),
    }
    summary_path = os.path.join(eval_dir, 'summary.json')
    save_json(summary_path, summary)
    if checkpoint['variant'] in ('task636', 'task636v2', 'task637', 'task638', 'task639', 'task639v2', 'task639v3'):
        save_switch_sweep_artifacts(eval_dir, threshold_results, subset_tag)
    write_policy_summary_md(eval_dir, summary, checkpoint)
    return summary, summary_path


def main():
    parser = argparse.ArgumentParser(description='Evaluate task63 policy and induced SELD')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--dataset-path', default='')
    parser.add_argument('--teacher-task-id', default=os.environ.get('TEACHER_TASK_ID', '612'))
    parser.add_argument('--evaluator-task-id', default='')
    parser.add_argument('--evaluator-job-id', default='')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--force-rebuild', action='store_true')
    parser.add_argument('--skip-induced-seld', action='store_true')
    parser.add_argument('--subset-manifest', default='')
    parser.add_argument('--rollout-dir-override', default='')
    parser.add_argument('--eval-dir-override', default='')
    parser.add_argument('--induced-output-dir', default='')
    parser.add_argument('--keep-threshold', type=float, default=0.5)
    parser.add_argument('--keep-threshold-sweep', default='')
    parser.add_argument('--task634-ref-summary', default='')
    parser.add_argument('--task635-ref-summary', default='')
    parser.add_argument('--task636-ref-summary', default='')
    parser.add_argument('--task639-ref-summary', default='')
    parser.add_argument('--task639v3-ref-summary', default='')
    parser.add_argument('--switch-cost', type=float, default=0.01)
    parser.add_argument('--switch-cost-sweep', default='')
    parser.add_argument('--tau-hold', type=float, default=0.0)
    parser.add_argument('--tau-hold-sweep', default='')
    parser.add_argument('--tau-margin', type=float, default=0.0)
    parser.add_argument('--tau-margin-sweep', default='')
    parser.add_argument('--tau-amb', default='disabled')
    parser.add_argument('--tau-amb-sweep', default='')
    parser.add_argument('--tau-hold-amb', type=float, default=0.0)
    parser.add_argument('--tau-hold-amb-sweep', default='')
    parser.add_argument('--score-temperature', type=float, default=1.0)
    parser.add_argument('--score-temperature-sweep', default='')
    parser.add_argument('--evaluation-variant', default='')
    parser.add_argument('--experiment-purpose', default='')
    args = parser.parse_args()

    tau_amb_value = None if str(args.tau_amb).strip().lower() in ('', 'disabled', 'none', 'off') else float(args.tau_amb)

    summary, summary_path = evaluate_checkpoint(
        checkpoint_path=args.checkpoint,
        dataset_path=args.dataset_path,
        teacher_task_id=args.teacher_task_id,
        evaluator_task_id=args.evaluator_task_id,
        evaluator_job_id=args.evaluator_job_id,
        device_arg=args.device,
        force_rebuild=args.force_rebuild,
        skip_induced_seld=args.skip_induced_seld,
        subset_manifest_path=args.subset_manifest,
        rollout_dir_override=args.rollout_dir_override,
        eval_dir_override=args.eval_dir_override,
        induced_output_dir=args.induced_output_dir,
        keep_threshold=args.keep_threshold,
        keep_threshold_sweep=args.keep_threshold_sweep,
        task634_ref_summary=args.task634_ref_summary,
        task635_ref_summary=args.task635_ref_summary,
        task636_ref_summary=args.task636_ref_summary,
        task639_ref_summary=args.task639_ref_summary,
        task639v3_ref_summary=args.task639v3_ref_summary,
        switch_cost=args.switch_cost,
        switch_cost_sweep=args.switch_cost_sweep,
        tau_hold=args.tau_hold,
        tau_hold_sweep=args.tau_hold_sweep,
        tau_margin=args.tau_margin,
        tau_margin_sweep=args.tau_margin_sweep,
        tau_amb=tau_amb_value,
        tau_amb_sweep=args.tau_amb_sweep,
        tau_hold_amb=args.tau_hold_amb,
        tau_hold_amb_sweep=args.tau_hold_amb_sweep,
        score_temperature=args.score_temperature,
        score_temperature_sweep=args.score_temperature_sweep,
        evaluation_variant=args.evaluation_variant,
        experiment_purpose=args.experiment_purpose,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print('summary_json:', summary_path)


if __name__ == '__main__':
    main()
