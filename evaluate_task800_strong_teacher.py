#!/usr/bin/env python3
import argparse
import csv
import json
import math
import os
from collections import defaultdict

import numpy as np
import torch


EPS = 1e-8


def ensure_dir(path):
    if path:
        os.makedirs(path, exist_ok=True)


def wrap_angle_deg(x):
    return float(((float(x) + 180.0) % 360.0) - 180.0)


def angular_distance_deg(a, b):
    diff = abs(wrap_angle_deg(float(a) - float(b)))
    return float(min(diff, 360.0 - diff))


def change_stats(yaw_deg_seq):
    yaw_deg_seq = np.asarray(yaw_deg_seq, dtype=np.float32)
    if yaw_deg_seq.size <= 1:
        return {
            'transition_count': 0,
            'change_ratio_any': 0.0,
            'change_ratio_ge_5deg': 0.0,
            'change_ratio_ge_10deg': 0.0,
            'change_ratio_ge_20deg': 0.0,
            'mean_abs_change_deg': 0.0,
            'mean_abs_change_given_change_deg': 0.0,
            'mean_abs_change_given_ge_10deg': 0.0,
        }
    dif = np.asarray([angular_distance_deg(cur, prev) for prev, cur in zip(yaw_deg_seq[:-1], yaw_deg_seq[1:])], dtype=np.float32)
    any_mask = dif > 1e-4
    ge5 = dif >= 5.0
    ge10 = dif >= 10.0
    ge20 = dif >= 20.0
    return {
        'transition_count': int(dif.shape[0]),
        'change_ratio_any': float(np.mean(any_mask)),
        'change_ratio_ge_5deg': float(np.mean(ge5)),
        'change_ratio_ge_10deg': float(np.mean(ge10)),
        'change_ratio_ge_20deg': float(np.mean(ge20)),
        'mean_abs_change_deg': float(np.mean(dif)),
        'mean_abs_change_given_change_deg': float(np.mean(dif[any_mask])) if np.any(any_mask) else 0.0,
        'mean_abs_change_given_ge_10deg': float(np.mean(dif[ge10])) if np.any(ge10) else 0.0,
    }


def episode_stats(yaw_deg_seq, candidate_yaws_deg, chunk_segments):
    yaw_deg_seq = np.asarray(yaw_deg_seq, dtype=np.float32)
    chunk_segments = max(1, int(chunk_segments))
    candidate_yaws_deg = [float(v) for v in candidate_yaws_deg]
    chunks = []
    for start in range(0, yaw_deg_seq.shape[0], chunk_segments):
        seg = yaw_deg_seq[start:start + chunk_segments]
        if seg.size == 0:
            continue
        dif = np.asarray([angular_distance_deg(cur, prev) for prev, cur in zip(seg[:-1], seg[1:])], dtype=np.float32)
        change_count = int(np.sum(dif > 1e-4))
        best_static_mae = 0.0
        best_static_yaw = 0.0
        if candidate_yaws_deg:
            mae_list = []
            for yaw_deg in candidate_yaws_deg:
                mae = float(np.mean([angular_distance_deg(v, yaw_deg) for v in seg]))
                mae_list.append((mae, float(yaw_deg)))
            mae_list.sort(key=lambda item: (item[0], abs(item[1])))
            best_static_mae, best_static_yaw = mae_list[0]
        chunks.append({
            'length': int(seg.shape[0]),
            'change_count': change_count,
            'unique_yaw_count': int(np.unique(np.round(seg, 6)).shape[0]),
            'best_static_fit_mae_deg': float(best_static_mae),
            'best_static_fit_yaw_deg': float(best_static_yaw),
        })
    if not chunks:
        return {
            'episode_count': 0,
            'episode_no_change_ratio': 0.0,
            'episode_at_least_3_change_ratio': 0.0,
            'episode_mean_change_count': 0.0,
            'episode_mean_unique_yaw_count': 0.0,
            'episode_mean_best_static_fit_mae_deg': 0.0,
            'episode_p90_best_static_fit_mae_deg': 0.0,
        }
    change_counts = np.asarray([row['change_count'] for row in chunks], dtype=np.float32)
    unique_counts = np.asarray([row['unique_yaw_count'] for row in chunks], dtype=np.float32)
    static_fit = np.asarray([row['best_static_fit_mae_deg'] for row in chunks], dtype=np.float32)
    return {
        'episode_count': int(len(chunks)),
        'episode_no_change_ratio': float(np.mean(change_counts <= 0)),
        'episode_at_least_3_change_ratio': float(np.mean(change_counts >= 3)),
        'episode_mean_change_count': float(np.mean(change_counts)),
        'episode_mean_unique_yaw_count': float(np.mean(unique_counts)),
        'episode_mean_best_static_fit_mae_deg': float(np.mean(static_fit)),
        'episode_p90_best_static_fit_mae_deg': float(np.percentile(static_fit, 90)),
    }


def load_teacher_rows(csv_path):
    rows = []
    with open(csv_path, 'r', encoding='utf-8') as fid:
        reader = csv.DictReader(fid)
        for row in reader:
            rows.append(row)
    return rows


def compare_with_reference(file_id, teacher_yaw_deg, ref_dir):
    if not ref_dir:
        return None
    csv_path = os.path.join(ref_dir, f'{file_id}.csv')
    if not os.path.isfile(csv_path):
        return None
    rows = load_teacher_rows(csv_path)
    ref_deg = np.asarray([float(row.get('yaw_deg', 0.0)) for row in rows], dtype=np.float32)
    cur_deg = np.asarray(teacher_yaw_deg, dtype=np.float32)
    n = min(cur_deg.shape[0], ref_deg.shape[0])
    if n <= 0:
        return None
    cur_deg = cur_deg[:n]
    ref_deg = ref_deg[:n]
    abs_err = np.asarray([angular_distance_deg(a, b) for a, b in zip(cur_deg, ref_deg)], dtype=np.float32)
    return {
        'matched_segments': int(n),
        'mean_abs_yaw_diff_deg': float(np.mean(abs_err)),
        'p90_abs_yaw_diff_deg': float(np.percentile(abs_err, 90)),
        'same_within_5deg_ratio': float(np.mean(abs_err <= 5.0)),
        'same_within_10deg_ratio': float(np.mean(abs_err <= 10.0)),
    }


def summarize_split(rows):
    def arr(key):
        return np.asarray([float(row[key]) for row in rows], dtype=np.float32)

    out = {
        'num_files': int(len({row['file_id'] for row in rows})),
        'num_segments': int(len(rows)),
    }
    for key, prefix in [
        ('teacher_best_loss', 'best_loss'),
        ('teacher_loss_margin', 'loss_margin'),
    ]:
        values = arr(key)
        out[f'{prefix}_mean'] = float(np.mean(values)) if values.size else 0.0
        out[f'{prefix}_median'] = float(np.median(values)) if values.size else 0.0
        out[f'{prefix}_p90'] = float(np.percentile(values, 90)) if values.size else 0.0
        out[f'{prefix}_p10'] = float(np.percentile(values, 10)) if values.size else 0.0
    silence = arr('teacher_is_silence_hold')
    out['silence_hold_ratio'] = float(np.mean(silence > 0.5)) if silence.size else 0.0
    return out


def build_report(dataset_payload, ref_teacher_dir, chunk_segments):
    meta = dataset_payload['meta']
    files = dataset_payload['files']
    candidate_yaws_deg = meta.get('strong_teacher_yaw_deg') or meta.get('task640_action_yaw_deg') or []

    per_file_rows = []
    ref_rows = []
    split_segment_rows = defaultdict(list)

    for file_id, file_entry in sorted(files.items()):
        split = str(file_entry['split'])
        yaw_deg = np.asarray(file_entry['teacher_yaw_deg'], dtype=np.float32)
        best_loss = np.asarray(file_entry.get('teacher_best_loss', np.zeros((yaw_deg.shape[0],), dtype=np.float32)), dtype=np.float32)
        loss_margin = np.asarray(file_entry.get('teacher_loss_margin', np.zeros((yaw_deg.shape[0],), dtype=np.float32)), dtype=np.float32)
        silence_hold = np.asarray(file_entry.get('teacher_is_silence_hold', np.zeros((yaw_deg.shape[0],), dtype=np.int64)), dtype=np.int64)
        base = {
            'file_id': file_id,
            'split': split,
            'num_segments': int(yaw_deg.shape[0]),
            'unique_yaw_count': int(np.unique(np.round(yaw_deg, 6)).shape[0]),
            'mean_abs_yaw_deg': float(np.mean(np.abs(yaw_deg))) if yaw_deg.size else 0.0,
            'best_loss_mean': float(np.mean(best_loss)) if best_loss.size else 0.0,
            'loss_margin_mean': float(np.mean(loss_margin)) if loss_margin.size else 0.0,
            'loss_margin_p10': float(np.percentile(loss_margin, 10)) if loss_margin.size else 0.0,
            'loss_margin_ge_0p01_ratio': float(np.mean(loss_margin >= 0.01)) if loss_margin.size else 0.0,
            'loss_margin_ge_0p05_ratio': float(np.mean(loss_margin >= 0.05)) if loss_margin.size else 0.0,
            'silence_hold_ratio': float(np.mean(silence_hold > 0)) if silence_hold.size else 0.0,
        }
        base.update(change_stats(yaw_deg))
        base.update(episode_stats(yaw_deg, candidate_yaws_deg, chunk_segments))
        ref_comp = compare_with_reference(file_id, yaw_deg, ref_teacher_dir)
        if ref_comp is not None:
            base.update(ref_comp)
            ref_rows.append(ref_comp)
        per_file_rows.append(base)

        for idx in range(yaw_deg.shape[0]):
            split_segment_rows[split].append({
                'file_id': file_id,
                'teacher_best_loss': float(best_loss[idx]) if idx < best_loss.shape[0] else 0.0,
                'teacher_loss_margin': float(loss_margin[idx]) if idx < loss_margin.shape[0] else 0.0,
                'teacher_is_silence_hold': int(silence_hold[idx]) if idx < silence_hold.shape[0] else 0,
            })

    split_summary = {}
    for split in sorted(split_segment_rows.keys()):
        split_rows = summarize_split(split_segment_rows[split])
        file_rows = [row for row in per_file_rows if row['split'] == split]
        if file_rows:
            for key in [
                'change_ratio_any',
                'change_ratio_ge_5deg',
                'change_ratio_ge_10deg',
                'change_ratio_ge_20deg',
                'mean_abs_change_deg',
                'mean_abs_change_given_change_deg',
                'episode_no_change_ratio',
                'episode_at_least_3_change_ratio',
                'episode_mean_change_count',
                'episode_mean_unique_yaw_count',
                'episode_mean_best_static_fit_mae_deg',
                'episode_p90_best_static_fit_mae_deg',
            ]:
                split_rows[key] = float(np.mean([float(row[key]) for row in file_rows]))
            split_rows['file_mean_unique_yaw_count'] = float(np.mean([float(row['unique_yaw_count']) for row in file_rows]))
        split_summary[split] = split_rows

    compare_summary = {}
    if ref_rows:
        for key in ref_rows[0].keys():
            compare_summary[key] = float(np.mean([float(row[key]) for row in ref_rows]))

    return {
        'teacher_task_id': meta.get('teacher_task_id'),
        'teacher_source': meta.get('teacher_source'),
        'strong_teacher_yaw_deg': meta.get('strong_teacher_yaw_deg', []),
        'chunk_segments': int(chunk_segments),
        'num_files': int(len(files)),
        'splits': split_summary,
        'compare_to_reference_teacher': compare_summary,
        'per_file_rows': per_file_rows,
    }


def write_csv(rows, path):
    ensure_dir(os.path.dirname(path))
    if not rows:
        with open(path, 'w', newline='', encoding='utf-8') as f:
            f.write('')
        return
    keys = []
    for row in rows:
        for key in row.keys():
            if key not in keys:
                keys.append(key)
    with open(path, 'w', newline='', encoding='utf-8') as fid:
        writer = csv.DictWriter(fid, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def write_md(report, path):
    ensure_dir(os.path.dirname(path))
    lines = []
    lines.append('# Strong Teacher Evaluation')
    lines.append('')
    lines.append(f"- teacher_task_id: `{report['teacher_task_id']}`")
    lines.append(f"- teacher_source: `{report['teacher_source']}`")
    lines.append(f"- strong_teacher_yaw_deg: `{report['strong_teacher_yaw_deg']}`")
    lines.append(f"- num_files: `{report['num_files']}`")
    lines.append(f"- chunk_segments: `{report['chunk_segments']}`")
    lines.append('')
    for split, stats in report['splits'].items():
        lines.append(f'## Split: {split}')
        for key in [
            'num_files',
            'num_segments',
            'best_loss_mean',
            'best_loss_median',
            'loss_margin_mean',
            'loss_margin_p10',
            'silence_hold_ratio',
            'change_ratio_any',
            'change_ratio_ge_10deg',
            'mean_abs_change_deg',
            'episode_no_change_ratio',
            'episode_at_least_3_change_ratio',
            'episode_mean_change_count',
            'episode_mean_best_static_fit_mae_deg',
        ]:
            if key in stats:
                lines.append(f"- {key}: `{stats[key]}`")
        lines.append('')
    if report['compare_to_reference_teacher']:
        lines.append('## Compare To Reference Teacher')
        for key, value in report['compare_to_reference_teacher'].items():
            lines.append(f"- {key}: `{value}`")
        lines.append('')
    with open(path, 'w', encoding='utf-8') as fid:
        fid.write('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser(description='Evaluate strong teacher dynamics and decisiveness from task63 dataset payload')
    parser.add_argument('--dataset-path', required=True)
    parser.add_argument('--reference-teacher-dir', default='')
    parser.add_argument('--chunk-segments', type=int, default=10)
    parser.add_argument('--summary-json', required=True)
    parser.add_argument('--summary-md', required=True)
    parser.add_argument('--summary-csv', required=True)
    args = parser.parse_args()

    payload = torch.load(args.dataset_path, map_location='cpu', weights_only=False)
    report = build_report(payload, args.reference_teacher_dir, args.chunk_segments)
    ensure_dir(os.path.dirname(args.summary_json))
    with open(args.summary_json, 'w', encoding='utf-8') as fid:
        json.dump({k: v for k, v in report.items() if k != 'per_file_rows'}, fid, indent=2, ensure_ascii=False)
    write_md(report, args.summary_md)
    write_csv(report['per_file_rows'], args.summary_csv)
    print(json.dumps({
        'dataset_path': args.dataset_path,
        'teacher_source': report['teacher_source'],
        'num_files': report['num_files'],
        'summary_json': args.summary_json,
    }, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
