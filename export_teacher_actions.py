#!/usr/bin/env python3
import argparse
import os

import parameters
from cls_feature_class import FeatureClass


def iter_file_ids(feature_cls):
    for sub_folder in sorted(os.listdir(feature_cls._aud_dir)):
        loc_aud_folder = os.path.join(feature_cls._aud_dir, sub_folder)
        if not os.path.isdir(loc_aud_folder):
            continue
        for file_name in sorted(os.listdir(loc_aud_folder)):
            if not file_name.endswith('.wav'):
                continue
            yield os.path.splitext(file_name)[0]


def main():
    parser = argparse.ArgumentParser(description='task611/612/613 oracle teacher action export')
    parser.add_argument('--teacher-task-id', default=os.environ.get('TEACHER_TASK_ID', '612'))
    parser.add_argument('--limit-files', type=int, default=0)
    args = parser.parse_args()

    params = parameters.get_params(str(args.teacher_task_id))
    params['teacher_export_enable'] = True
    feature_cls = FeatureClass(params, is_eval=False)
    teacher_dir = feature_cls.get_teacher_action_dir()

    count = 0
    for file_id in iter_file_ids(feature_cls):
        feature_cls._compute_oracle_yaw_label(file_id, None)
        count += 1
        if args.limit_files > 0 and count >= args.limit_files:
            break

    print('teacher_task_id:', args.teacher_task_id)
    print('teacher_dir:', teacher_dir)
    print('exported_files:', count)


if __name__ == '__main__':
    main()
