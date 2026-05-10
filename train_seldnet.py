#
# A wrapper script that trains the SELDnet. The training stops when the early stopping metric - SELD error stops improving.
#

import os
import sys
import time
import faulthandler


def _boot_log(msg):
    if os.environ.get('SELD_BOOT_LOG', '0') == '1':
        print('[BOOT {}] {}'.format(time.strftime('%Y-%m-%d %H:%M:%S'), msg), flush=True)


_boot_log('train_seldnet.py import 시작')

import numpy as np
_boot_log('numpy import 완료')
import matplotlib.pyplot as plot
_boot_log('matplotlib import 완료')
import cls_feature_class
_boot_log('cls_feature_class import 완료')
import cls_data_generator
_boot_log('cls_data_generator import 완료')
import parameters
from time import gmtime, strftime
import torch
_boot_log('torch import 완료')
import torch.nn as nn
import torch.optim as optim
plot.switch_backend('agg')
try:
    from IPython import embed
except ImportError:
    def embed(*args, **kwargs):
        return None
from cls_compute_seld_results import ComputeSELDResults, reshape_3Dto2D
from SELD_evaluation_metrics import distance_between_cartesian_coordinates
import seldnet_model 
_boot_log('모듈 import 완료')


def _is_metric_improved(params, val_F, val_seld_scr, best_F, best_seld_scr):
    # 개선 판정 로직: 기본은 F-score, task35/36은 SELD, task37은 F-SELD 하이브리드 사용 가능
    metric = params.get('early_stop_metric', 'f_score')
    min_delta = float(params.get('early_stop_min_delta', 0.0))
    if metric == 'seld_score':
        return val_seld_scr < (best_seld_scr - min_delta)
    if metric == 'f_seld_hybrid':
        seld_w = float(params.get('early_stop_seld_weight', 0.35))
        cur_score = val_F - seld_w * val_seld_scr
        best_score = best_F - seld_w * best_seld_scr
        return cur_score > (best_score + min_delta)
    return val_F > (best_F + min_delta)


def _load_state_dict_flexible_input(model, state_dict, verbose=True):
    """
    체크포인트와 현재 모델의 입력 채널 수가 다를 때(예: 7 -> 8) 첫 Conv 가중치를 보정해 로드한다.
    - 공통 채널은 복사
    - 새로 늘어난 채널은 0으로 초기화 (기존 동작 보존)
    """
    model_state = model.state_dict()
    merged_state = {}
    adapted_keys = []
    skipped_keys = []

    for key, src_tensor in state_dict.items():
        if key not in model_state:
            continue
        dst_tensor = model_state[key]

        if src_tensor.shape == dst_tensor.shape:
            merged_state[key] = src_tensor
            continue

        can_adapt_conv_in = (
            src_tensor.ndim == 4 and dst_tensor.ndim == 4 and
            src_tensor.shape[0] == dst_tensor.shape[0] and
            src_tensor.shape[2:] == dst_tensor.shape[2:]
        )
        if can_adapt_conv_in:
            adapted = dst_tensor.clone()
            common_in_ch = min(src_tensor.shape[1], dst_tensor.shape[1])
            adapted[:, :common_in_ch, :, :] = src_tensor[:, :common_in_ch, :, :]
            if dst_tensor.shape[1] > src_tensor.shape[1]:
                adapted[:, src_tensor.shape[1]:, :, :] = 0.0
            merged_state[key] = adapted
            adapted_keys.append((key, tuple(src_tensor.shape), tuple(dst_tensor.shape)))
            continue

        skipped_keys.append((key, tuple(src_tensor.shape), tuple(dst_tensor.shape)))

    model_state.update(merged_state)
    model.load_state_dict(model_state, strict=False)

    if verbose:
        if adapted_keys:
            print('[Info] 입력 채널 불일치 가중치 보정 로드:')
            for key, src_shape, dst_shape in adapted_keys:
                print('  - {}: {} -> {}'.format(key, src_shape, dst_shape))
        if skipped_keys:
            print('[Info] shape 불일치로 스킵된 키: {}'.format(len(skipped_keys)))
            for key, src_shape, dst_shape in skipped_keys[:8]:
                print('  - {}: {} -> {}'.format(key, src_shape, dst_shape))
            if len(skipped_keys) > 8:
                print('  ... and {} more'.format(len(skipped_keys) - 8))


def _apply_trainable_scope(model, scope):
    """
    Tiny-domain adaptation helper.
    - all: 기존처럼 전체 모델 파인튜닝
    - fnn: CNN/GRU/attention backbone은 고정하고 FNN head만 학습
    - fnn_output: 마지막 출력층만 학습해서 기존 표현을 최대한 보존
    """
    scope = str(scope or 'all').lower()
    if scope == 'all':
        for param in model.parameters():
            param.requires_grad = True
    elif scope == 'fnn':
        for name, param in model.named_parameters():
            param.requires_grad = name.startswith('fnn_list.')
    elif scope in ('fnn_output', 'output_head', 'last'):
        for name, param in model.named_parameters():
            param.requires_grad = name.startswith('fnn_list.1.')
    else:
        raise ValueError("Unknown trainable_scope: {}".format(scope))

    total_params = sum(param.numel() for param in model.parameters())
    trainable_params = sum(param.numel() for param in model.parameters() if param.requires_grad)
    trainable_names = [name for name, param in model.named_parameters() if param.requires_grad]
    print('[Debug] trainable_scope={}: trainable_params={}/{} ({:.2f}%)'.format(
        scope, trainable_params, total_params, 100.0 * trainable_params / max(total_params, 1)
    ))
    print('[Debug] trainable parameter tensors: {}'.format(', '.join(trainable_names[:12])))
    if len(trainable_names) > 12:
        print('[Debug] ... and {} more trainable tensors'.format(len(trainable_names) - 12))
    return [param for param in model.parameters() if param.requires_grad]


def _parse_loss_class_weights(spec, nb_classes):
    weights = np.ones(int(nb_classes), dtype=np.float32)
    spec = str(spec or '').strip()
    if not spec:
        return weights
    for item in spec.split(','):
        item = item.strip()
        if not item:
            continue
        if ':' not in item:
            raise ValueError("loss_class_weights item must be class_id:weight, got {!r}".format(item))
        class_id, weight = item.split(':', 1)
        class_id = int(class_id.strip())
        if not 0 <= class_id < int(nb_classes):
            raise ValueError("loss_class_weights class_id out of range: {}".format(class_id))
        weights[class_id] = float(weight)
    return weights


def _build_criterion(params):
    if params['multi_accdoa'] is True:
        loss_type = str(params.get('loss_type', 'adpit')).lower()
        if loss_type == 'weighted_adpit':
            class_weights = _parse_loss_class_weights(
                params.get('loss_class_weights', ''),
                params['unique_classes'],
            )
            print('[Debug] Using weighted ADPIT loss: active_weight={}, inactive_weight={}, class_weights={}'.format(
                params.get('loss_active_weight', 1.0),
                params.get('loss_inactive_weight', 1.0),
                class_weights.tolist(),
            ))
            return seldnet_model.MSELoss_ADPIT(
                active_weight=float(params.get('loss_active_weight', 1.0)),
                inactive_weight=float(params.get('loss_inactive_weight', 1.0)),
                class_weights=class_weights,
            )
        return seldnet_model.MSELoss_ADPIT()
    return nn.MSELoss()


def get_accdoa_labels(accdoa_in, nb_classes, sed_threshold=0.5):
    x, y, z = accdoa_in[:, :, :nb_classes], accdoa_in[:, :, nb_classes:2*nb_classes], accdoa_in[:, :, 2*nb_classes:]
    sed = np.sqrt(x**2 + y**2 + z**2) > float(sed_threshold)
      
    return sed, accdoa_in


def get_multi_accdoa_labels(accdoa_in, nb_classes, sed_threshold=0.5):
    """
    Args:
        accdoa_in:  [batch_size, frames, num_track*num_axis*num_class=3*3*12]
        nb_classes: scalar
    Return:
        sedX:       [batch_size, frames, num_class=12]
        doaX:       [batch_size, frames, num_axis*num_class=3*12]
    """
    x0, y0, z0 = accdoa_in[:, :, :1*nb_classes], accdoa_in[:, :, 1*nb_classes:2*nb_classes], accdoa_in[:, :, 2*nb_classes:3*nb_classes]
    dist0 = accdoa_in[:, :, 3*nb_classes:4*nb_classes]
    dist0[dist0 < 0.] = 0.
    sed0 = np.sqrt(x0**2 + y0**2 + z0**2) > float(sed_threshold)
    doa0 = accdoa_in[:, :, :3*nb_classes]

    x1, y1, z1 = accdoa_in[:, :, 4*nb_classes:5*nb_classes], accdoa_in[:, :, 5*nb_classes:6*nb_classes], accdoa_in[:, :, 6*nb_classes:7*nb_classes]
    dist1 = accdoa_in[:, :, 7*nb_classes:8*nb_classes]
    dist1[dist1<0.] = 0.
    sed1 = np.sqrt(x1**2 + y1**2 + z1**2) > float(sed_threshold)
    doa1 = accdoa_in[:, :, 4*nb_classes: 7*nb_classes]

    x2, y2, z2 = accdoa_in[:, :, 8*nb_classes:9*nb_classes], accdoa_in[:, :, 9*nb_classes:10*nb_classes], accdoa_in[:, :, 10*nb_classes:11*nb_classes]
    dist2 = accdoa_in[:, :, 11*nb_classes:]
    dist2[dist2<0.] = 0.
    sed2 = np.sqrt(x2**2 + y2**2 + z2**2) > float(sed_threshold)
    doa2 = accdoa_in[:, :, 8*nb_classes:11*nb_classes]

    return sed0, doa0, dist0, sed1, doa1, dist1, sed2, doa2, dist2


def determine_similar_location(sed_pred0, sed_pred1, doa_pred0, doa_pred1, class_cnt, thresh_unify, nb_classes):
    if (sed_pred0 == 1) and (sed_pred1 == 1):
        if distance_between_cartesian_coordinates(doa_pred0[class_cnt], doa_pred0[class_cnt+1*nb_classes], doa_pred0[class_cnt+2*nb_classes],
                                                  doa_pred1[class_cnt], doa_pred1[class_cnt+1*nb_classes], doa_pred1[class_cnt+2*nb_classes]) < thresh_unify:
            return 1
        else:
            return 0
    else:
        return 0


def eval_epoch(data_generator, model, dcase_output_folder, params, device):
    eval_filelist = data_generator.get_filelist()
    sed_threshold = float(params.get('accdoa_sed_thresh', 0.5))
    model.eval()
    file_cnt = 0
    with torch.no_grad():
        for values in data_generator.generate():
            if len(values) == 2: # audio visual
                data, vid_feat = values
                data, vid_feat = torch.tensor(data).to(device).float(), torch.tensor(vid_feat).to(device).float()
                output = model(data, vid_feat)
            else:
                data = values
                data = torch.tensor(data).to(device).float()
                output = model(data)

            if params['multi_accdoa'] is True:
                sed_pred0, doa_pred0, dist_pred0, sed_pred1, doa_pred1, dist_pred1, sed_pred2, doa_pred2, dist_pred2 = get_multi_accdoa_labels(
                    output.detach().cpu().numpy(), params['unique_classes'], sed_threshold=sed_threshold
                )
                sed_pred0 = reshape_3Dto2D(sed_pred0)
                doa_pred0 = reshape_3Dto2D(doa_pred0)
                dist_pred0 = reshape_3Dto2D(dist_pred0)
                sed_pred1 = reshape_3Dto2D(sed_pred1)
                doa_pred1 = reshape_3Dto2D(doa_pred1)
                dist_pred1 = reshape_3Dto2D(dist_pred1)
                sed_pred2 = reshape_3Dto2D(sed_pred2)
                doa_pred2 = reshape_3Dto2D(doa_pred2)
                dist_pred2 = reshape_3Dto2D(dist_pred2)
            else:
                sed_pred, doa_pred = get_accdoa_labels(
                    output.detach().cpu().numpy(), params['unique_classes'], sed_threshold=sed_threshold
                )
                sed_pred = reshape_3Dto2D(sed_pred)
                doa_pred = reshape_3Dto2D(doa_pred)

            # dump SELD results to the correspondin file

            output_file = os.path.join(dcase_output_folder, eval_filelist[file_cnt].replace('.npy', '.csv'))
            file_cnt += 1
            output_dict = {}
            if params['multi_accdoa'] is True:
                for frame_cnt in range(sed_pred0.shape[0]):
                    for class_cnt in range(sed_pred0.shape[1]):
                        # determine whether track0 is similar to track1
                        flag_0sim1 = determine_similar_location(sed_pred0[frame_cnt][class_cnt], sed_pred1[frame_cnt][class_cnt], doa_pred0[frame_cnt], doa_pred1[frame_cnt], class_cnt, params['thresh_unify'], params['unique_classes'])
                        flag_1sim2 = determine_similar_location(sed_pred1[frame_cnt][class_cnt], sed_pred2[frame_cnt][class_cnt], doa_pred1[frame_cnt], doa_pred2[frame_cnt], class_cnt, params['thresh_unify'], params['unique_classes'])
                        flag_2sim0 = determine_similar_location(sed_pred2[frame_cnt][class_cnt], sed_pred0[frame_cnt][class_cnt], doa_pred2[frame_cnt], doa_pred0[frame_cnt], class_cnt, params['thresh_unify'], params['unique_classes'])
                        # unify or not unify according to flag
                        if flag_0sim1 + flag_1sim2 + flag_2sim0 == 0:
                            if sed_pred0[frame_cnt][class_cnt]>0.5:
                                if frame_cnt not in output_dict:
                                    output_dict[frame_cnt] = []
                                output_dict[frame_cnt].append([class_cnt, doa_pred0[frame_cnt][class_cnt], doa_pred0[frame_cnt][class_cnt+params['unique_classes']], doa_pred0[frame_cnt][class_cnt+2*params['unique_classes']], dist_pred0[frame_cnt][class_cnt]])
                            if sed_pred1[frame_cnt][class_cnt]>0.5:
                                if frame_cnt not in output_dict:
                                    output_dict[frame_cnt] = []
                                output_dict[frame_cnt].append([class_cnt, doa_pred1[frame_cnt][class_cnt], doa_pred1[frame_cnt][class_cnt+params['unique_classes']], doa_pred1[frame_cnt][class_cnt+2*params['unique_classes']], dist_pred1[frame_cnt][class_cnt]])
                            if sed_pred2[frame_cnt][class_cnt]>0.5:
                                if frame_cnt not in output_dict:
                                    output_dict[frame_cnt] = []
                                output_dict[frame_cnt].append([class_cnt, doa_pred2[frame_cnt][class_cnt], doa_pred2[frame_cnt][class_cnt+params['unique_classes']], doa_pred2[frame_cnt][class_cnt+2*params['unique_classes']], dist_pred2[frame_cnt][class_cnt]])
                        elif flag_0sim1 + flag_1sim2 + flag_2sim0 == 1:
                            if frame_cnt not in output_dict:
                                output_dict[frame_cnt] = []
                            if flag_0sim1:
                                if sed_pred2[frame_cnt][class_cnt]>0.5:
                                    output_dict[frame_cnt].append([class_cnt, doa_pred2[frame_cnt][class_cnt], doa_pred2[frame_cnt][class_cnt+params['unique_classes']], doa_pred2[frame_cnt][class_cnt+2*params['unique_classes']], dist_pred2[frame_cnt][class_cnt]])
                                doa_pred_fc = (doa_pred0[frame_cnt] + doa_pred1[frame_cnt]) / 2
                                dist_pred_fc = (dist_pred0[frame_cnt] + dist_pred1[frame_cnt]) / 2
                                output_dict[frame_cnt].append([class_cnt, doa_pred_fc[class_cnt], doa_pred_fc[class_cnt+params['unique_classes']], doa_pred_fc[class_cnt+2*params['unique_classes']], dist_pred_fc[class_cnt]])
                            elif flag_1sim2:
                                if sed_pred0[frame_cnt][class_cnt]>0.5:
                                    output_dict[frame_cnt].append([class_cnt, doa_pred0[frame_cnt][class_cnt], doa_pred0[frame_cnt][class_cnt+params['unique_classes']], doa_pred0[frame_cnt][class_cnt+2*params['unique_classes']], dist_pred0[frame_cnt][class_cnt]])
                                doa_pred_fc = (doa_pred1[frame_cnt] + doa_pred2[frame_cnt]) / 2
                                dist_pred_fc = (dist_pred1[frame_cnt] + dist_pred2[frame_cnt]) / 2
                                output_dict[frame_cnt].append([class_cnt, doa_pred_fc[class_cnt], doa_pred_fc[class_cnt+params['unique_classes']], doa_pred_fc[class_cnt+2*params['unique_classes']], dist_pred_fc[class_cnt]])
                            elif flag_2sim0:
                                if sed_pred1[frame_cnt][class_cnt]>0.5:
                                    output_dict[frame_cnt].append([class_cnt, doa_pred1[frame_cnt][class_cnt], doa_pred1[frame_cnt][class_cnt+params['unique_classes']], doa_pred1[frame_cnt][class_cnt+2*params['unique_classes']], dist_pred1[frame_cnt][class_cnt]])
                                doa_pred_fc = (doa_pred2[frame_cnt] + doa_pred0[frame_cnt]) / 2
                                dist_pred_fc = (dist_pred2[frame_cnt] + dist_pred0[frame_cnt]) / 2
                                output_dict[frame_cnt].append([class_cnt, doa_pred_fc[class_cnt], doa_pred_fc[class_cnt+params['unique_classes']], doa_pred_fc[class_cnt+2*params['unique_classes']], dist_pred_fc[class_cnt]])
                        elif flag_0sim1 + flag_1sim2 + flag_2sim0 >= 2:
                            if frame_cnt not in output_dict:
                                output_dict[frame_cnt] = []
                            doa_pred_fc = (doa_pred0[frame_cnt] + doa_pred1[frame_cnt] + doa_pred2[frame_cnt]) / 3
                            dist_pred_fc = (dist_pred0[frame_cnt] + dist_pred1[frame_cnt] + dist_pred2[frame_cnt]) / 3
                            output_dict[frame_cnt].append([class_cnt, doa_pred_fc[class_cnt], doa_pred_fc[class_cnt+params['unique_classes']], doa_pred_fc[class_cnt+2*params['unique_classes']], dist_pred_fc[class_cnt]])
            else:
                for frame_cnt in range(sed_pred.shape[0]):
                    for class_cnt in range(sed_pred.shape[1]):
                        if sed_pred[frame_cnt][class_cnt]>0.5:
                            if frame_cnt not in output_dict:
                                output_dict[frame_cnt] = []
                            output_dict[frame_cnt].append([class_cnt, doa_pred[frame_cnt][class_cnt], doa_pred[frame_cnt][class_cnt+params['unique_classes']], doa_pred[frame_cnt][class_cnt+2*params['unique_classes']]])
            data_generator.write_output_format_file(output_file, output_dict)


def test_epoch(data_generator, model, criterion, dcase_output_folder, params, device):
    # Number of frames for a 60 second audio with 100ms hop length = 600 frames
    # Number of frames in one batch (batch_size* sequence_length) consists of all the 600 frames above with zero padding in the remaining frames
    test_filelist = data_generator.get_filelist()

    nb_test_batches, test_loss = 0, 0.
    sed_threshold = float(params.get('accdoa_sed_thresh', 0.5))
    model.eval()
    file_cnt = 0
    with torch.no_grad():
        for values in data_generator.generate():
            if len(values) == 2:
                data, target = values
                data, target = torch.tensor(data).to(device).float(), torch.tensor(target).to(device).float()
                output = model(data)
            elif len(values) == 3:
                data, vid_feat, target = values
                data, vid_feat, target = torch.tensor(data).to(device).float(), torch.tensor(vid_feat).to(device).float(), torch.tensor(target).to(device).float()
                output = model(data, vid_feat)
            loss = criterion(output, target)

            if params['multi_accdoa'] is True:
                sed_pred0, doa_pred0, dist_pred0, sed_pred1, doa_pred1, dist_pred1, sed_pred2, doa_pred2, dist_pred2 = get_multi_accdoa_labels(
                    output.detach().cpu().numpy(), params['unique_classes'], sed_threshold=sed_threshold
                )
                sed_pred0 = reshape_3Dto2D(sed_pred0)
                doa_pred0 = reshape_3Dto2D(doa_pred0)
                dist_pred0 = reshape_3Dto2D(dist_pred0)
                sed_pred1 = reshape_3Dto2D(sed_pred1)
                doa_pred1 = reshape_3Dto2D(doa_pred1)
                dist_pred1 = reshape_3Dto2D(dist_pred1)
                sed_pred2 = reshape_3Dto2D(sed_pred2)
                doa_pred2 = reshape_3Dto2D(doa_pred2)
                dist_pred2 = reshape_3Dto2D(dist_pred2)
            else:
                sed_pred, doa_pred = get_accdoa_labels(
                    output.detach().cpu().numpy(), params['unique_classes'], sed_threshold=sed_threshold
                )
                sed_pred = reshape_3Dto2D(sed_pred)
                doa_pred = reshape_3Dto2D(doa_pred)

            # dump SELD results to the correspondin file

            output_file = os.path.join(dcase_output_folder, test_filelist[file_cnt].replace('.npy', '.csv'))
            file_cnt += 1
            output_dict = {}
            if params['multi_accdoa'] is True:
                for frame_cnt in range(sed_pred0.shape[0]):
                    for class_cnt in range(sed_pred0.shape[1]):
                        # determine whether track0 is similar to track1
                        flag_0sim1 = determine_similar_location(sed_pred0[frame_cnt][class_cnt], sed_pred1[frame_cnt][class_cnt], doa_pred0[frame_cnt], doa_pred1[frame_cnt], class_cnt, params['thresh_unify'], params['unique_classes'])
                        flag_1sim2 = determine_similar_location(sed_pred1[frame_cnt][class_cnt], sed_pred2[frame_cnt][class_cnt], doa_pred1[frame_cnt], doa_pred2[frame_cnt], class_cnt, params['thresh_unify'], params['unique_classes'])
                        flag_2sim0 = determine_similar_location(sed_pred2[frame_cnt][class_cnt], sed_pred0[frame_cnt][class_cnt], doa_pred2[frame_cnt], doa_pred0[frame_cnt], class_cnt, params['thresh_unify'], params['unique_classes'])
                        # unify or not unify according to flag
                        if flag_0sim1 + flag_1sim2 + flag_2sim0 == 0:
                            if sed_pred0[frame_cnt][class_cnt]>0.5:
                                if frame_cnt not in output_dict:
                                    output_dict[frame_cnt] = []
                                output_dict[frame_cnt].append([class_cnt, doa_pred0[frame_cnt][class_cnt], doa_pred0[frame_cnt][class_cnt+params['unique_classes']], doa_pred0[frame_cnt][class_cnt+2*params['unique_classes']], dist_pred0[frame_cnt][class_cnt]])
                            if sed_pred1[frame_cnt][class_cnt]>0.5:
                                if frame_cnt not in output_dict:
                                    output_dict[frame_cnt] = []
                                output_dict[frame_cnt].append([class_cnt, doa_pred1[frame_cnt][class_cnt], doa_pred1[frame_cnt][class_cnt+params['unique_classes']], doa_pred1[frame_cnt][class_cnt+2*params['unique_classes']], dist_pred1[frame_cnt][class_cnt]])
                            if sed_pred2[frame_cnt][class_cnt]>0.5:
                                if frame_cnt not in output_dict:
                                    output_dict[frame_cnt] = []
                                output_dict[frame_cnt].append([class_cnt, doa_pred2[frame_cnt][class_cnt], doa_pred2[frame_cnt][class_cnt+params['unique_classes']], doa_pred2[frame_cnt][class_cnt+2*params['unique_classes']], dist_pred2[frame_cnt][class_cnt]])
                        elif flag_0sim1 + flag_1sim2 + flag_2sim0 == 1:
                            if frame_cnt not in output_dict:
                                output_dict[frame_cnt] = []
                            if flag_0sim1:
                                if sed_pred2[frame_cnt][class_cnt]>0.5:
                                    output_dict[frame_cnt].append([class_cnt, doa_pred2[frame_cnt][class_cnt], doa_pred2[frame_cnt][class_cnt+params['unique_classes']], doa_pred2[frame_cnt][class_cnt+2*params['unique_classes']], dist_pred2[frame_cnt][class_cnt]])
                                doa_pred_fc = (doa_pred0[frame_cnt] + doa_pred1[frame_cnt]) / 2
                                dist_pred_fc = (dist_pred0[frame_cnt] + dist_pred1[frame_cnt]) / 2
                                output_dict[frame_cnt].append([class_cnt, doa_pred_fc[class_cnt], doa_pred_fc[class_cnt+params['unique_classes']], doa_pred_fc[class_cnt+2*params['unique_classes']], dist_pred_fc[class_cnt]])
                            elif flag_1sim2:
                                if sed_pred0[frame_cnt][class_cnt]>0.5:
                                    output_dict[frame_cnt].append([class_cnt, doa_pred0[frame_cnt][class_cnt], doa_pred0[frame_cnt][class_cnt+params['unique_classes']], doa_pred0[frame_cnt][class_cnt+2*params['unique_classes']], dist_pred0[frame_cnt][class_cnt]])
                                doa_pred_fc = (doa_pred1[frame_cnt] + doa_pred2[frame_cnt]) / 2
                                dist_pred_fc = (dist_pred1[frame_cnt] + dist_pred2[frame_cnt]) / 2
                                output_dict[frame_cnt].append([class_cnt, doa_pred_fc[class_cnt], doa_pred_fc[class_cnt+params['unique_classes']], doa_pred_fc[class_cnt+2*params['unique_classes']], dist_pred_fc[class_cnt]])
                            elif flag_2sim0:
                                if sed_pred1[frame_cnt][class_cnt]>0.5:
                                    output_dict[frame_cnt].append([class_cnt, doa_pred1[frame_cnt][class_cnt], doa_pred1[frame_cnt][class_cnt+params['unique_classes']], doa_pred1[frame_cnt][class_cnt+2*params['unique_classes']], dist_pred1[frame_cnt][class_cnt]])
                                doa_pred_fc = (doa_pred2[frame_cnt] + doa_pred0[frame_cnt]) / 2
                                dist_pred_fc = (dist_pred2[frame_cnt] + dist_pred0[frame_cnt]) / 2
                                output_dict[frame_cnt].append([class_cnt, doa_pred_fc[class_cnt], doa_pred_fc[class_cnt+params['unique_classes']], doa_pred_fc[class_cnt+2*params['unique_classes']], dist_pred_fc[class_cnt]])
                        elif flag_0sim1 + flag_1sim2 + flag_2sim0 >= 2:
                            if frame_cnt not in output_dict:
                                output_dict[frame_cnt] = []
                            doa_pred_fc = (doa_pred0[frame_cnt] + doa_pred1[frame_cnt] + doa_pred2[frame_cnt]) / 3
                            dist_pred_fc = (dist_pred0[frame_cnt] + dist_pred1[frame_cnt] + dist_pred2[frame_cnt]) / 3
                            output_dict[frame_cnt].append([class_cnt, doa_pred_fc[class_cnt], doa_pred_fc[class_cnt+params['unique_classes']], doa_pred_fc[class_cnt+2*params['unique_classes']], dist_pred_fc[class_cnt]])
            else:
                for frame_cnt in range(sed_pred.shape[0]):
                    for class_cnt in range(sed_pred.shape[1]):
                        if sed_pred[frame_cnt][class_cnt]>0.5:
                            if frame_cnt not in output_dict:
                                output_dict[frame_cnt] = []
                            output_dict[frame_cnt].append([class_cnt, doa_pred[frame_cnt][class_cnt], doa_pred[frame_cnt][class_cnt+params['unique_classes']], doa_pred[frame_cnt][class_cnt+2*params['unique_classes']]]) 
            data_generator.write_output_format_file(output_file, output_dict)


            test_loss += loss.item()
            nb_test_batches += 1
            if params['quick_test'] and nb_test_batches == 4:
                break

        test_loss /= nb_test_batches

    return test_loss


def train_epoch(data_generator, optimizer, model, criterion, params, device):
    nb_train_batches, train_loss = 0, 0.
    model.train()
    
    print("  -> [Debug] train_epoch 시작: 첫 번째 배치를 기다리는 중...")
    
    batch_start_time = time.time()
    for values in data_generator.generate():
        # 데이터 로딩에 걸린 시간 측정
        data_load_time = time.time() - batch_start_time
        
        compute_start_time = time.time()
        
        # load one batch of data
        if len(values) == 2:
            data, target = values
            data, target = torch.tensor(data).to(device).float(), torch.tensor(target).to(device).float()
            optimizer.zero_grad()
            output = model(data)
        elif len(values) == 3:
            data, vid_feat, target = values
            data, vid_feat, target = torch.tensor(data).to(device).float(), torch.tensor(vid_feat).to(device).float(), torch.tensor(target).to(device).float()
            optimizer.zero_grad()
            output = model(data, vid_feat)

        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        
        train_loss += loss.item()
        nb_train_batches += 1
        
        # GPU 연산에 걸린 시간 측정
        compute_time = time.time() - compute_start_time
        
        # 50 배치마다 진행 상황 및 시간 로깅
        if nb_train_batches % 50 == 0:
            print(f"  -> [Debug] Train Batch {nb_train_batches} | Loss: {loss.item():.4f} | "
                  f"Data Load Time: {data_load_time:.4f}s | GPU Compute Time: {compute_time:.4f}s")

        if params['quick_test'] and nb_train_batches == 4:
            break
            
        # 다음 배치 시간 측정 리셋
        batch_start_time = time.time()

    train_loss /= nb_train_batches if nb_train_batches > 0 else 1

    return train_loss

def main(argv):
    """
    Main wrapper for training sound event localization and detection network.

    :param argv: expects two optional inputs.
        first input: task_id - (optional) To chose the system configuration in parameters.py.
                                (default) 1 - uses default parameters
        second input: job_id - (optional) all the output files will be uniquely represented with this.
                              (default) 1

    """
    print(argv)
    if len(argv) != 3:
        print('\n\n')
        print('-------------------------------------------------------------------------------------------------------')
        print('The code expected two optional inputs')
        print('\t>> python seld.py <task-id> <job-id>')
        print('\t\t<task-id> is used to choose the user-defined parameter set from parameter.py')
        print('Using default inputs for now')
        print('\t\t<job-id> is a unique identifier which is used for output filenames (models, training plots). '
              'You can use any number or string for this.')
        print('-------------------------------------------------------------------------------------------------------')
        print('\n\n')

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    torch.autograd.set_detect_anomaly(False)
    print('[Debug] CUDA_VISIBLE_DEVICES={}'.format(os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')), flush=True)
    print('[Debug] torch.cuda.is_available()={}, device_count={}, selected_device={}'.format(
        use_cuda, torch.cuda.device_count(), device
    ), flush=True)

    trace_sec = int(os.environ.get('SELD_TRACEBACK_TIMER_SEC', '0'))
    if trace_sec > 0:
        faulthandler.enable()
        faulthandler.dump_traceback_later(trace_sec, repeat=True)
        print('[Debug] 주기적 traceback 덤프 활성화: {}초'.format(trace_sec), flush=True)

    # use parameter set defined by user
    task_id = '1' if len(argv) < 2 else argv[1]
    print('[Debug] parameters.get_params 시작 (task_id={})'.format(task_id), flush=True)
    params = parameters.get_params(task_id)
    print('[Debug] parameters.get_params 완료', flush=True)

    job_id = 1 if len(argv) < 3 else argv[-1]

    # Training setup
    train_splits, val_splits, test_splits = None, None, None

    if params['mode'] == 'dev':
        if '2020' in params['dataset_dir']:
            test_splits = [1]
            val_splits = [2]
            train_splits = [[3, 4, 5, 6]]

        elif '2021' in params['dataset_dir']:
            test_splits = [6]
            val_splits = [5]
            train_splits = [[1, 2, 3, 4]]

        elif '2022' in params['dataset_dir']:
            test_splits = [[4]]
            val_splits = [[4]]
            train_splits = [[1, 2, 3]] 
        elif '2023' in params['dataset_dir']:
            test_splits = [[4]]
            val_splits = [[4]]
            train_splits = [[1, 2, 3]] 
        elif '2024' in params['dataset_dir']:
            test_splits = [[4]]
            val_splits = [[4]]
            train_splits = [[3]]

        else:
            print('ERROR: Unknown dataset splits')
            exit()

        for split_cnt, split in enumerate(test_splits):
            print('\n\n---------------------------------------------------------------------------------------------------')
            print('------------------------------------      SPLIT {}   -----------------------------------------------'.format(split))
            print('---------------------------------------------------------------------------------------------------')

            # Unique name for the run
            loc_feat = params['dataset']
            if params['dataset'] == 'mic':
                if params['use_salsalite']:
                    loc_feat = '{}_salsa'.format(params['dataset'])
                else:
                    loc_feat = '{}_gcc'.format(params['dataset'])
            loc_output = 'multiaccdoa' if params['multi_accdoa'] else 'accdoa'

            cls_feature_class.create_folder(params['model_dir'])
            unique_name = '{}_{}_{}_split{}_{}_{}'.format(
                task_id, job_id, params['mode'], split_cnt, loc_output, loc_feat
            )
            model_name = '{}_model.h5'.format(os.path.join(params['model_dir'], unique_name))
            print("unique_name: {}\n".format(unique_name))

            # Load train and validation data
            print('Loading training dataset:')
            data_gen_train = cls_data_generator.DataGenerator(
                params=params, split=train_splits[split_cnt]
            )

            print('Loading validation dataset:')
            data_gen_val = cls_data_generator.DataGenerator(
                params=params, split=val_splits[split_cnt], shuffle=False, per_file=True
            )

            # Collect i/o data size and load model configuration
            if params['modality'] == 'audio_visual':
                data_in, vid_data_in, data_out = data_gen_train.get_data_sizes()
                model = seldnet_model.SeldModel(data_in, data_out, params, vid_data_in).to(device)
            else:
                data_in, data_out = data_gen_train.get_data_sizes()
                model = seldnet_model.SeldModel(data_in, data_out, params).to(device)

            if params.get('l2_mode') == 'foa_l3_guided_reinforcement':
                expected_mel_ch = int(params.get('nb_channels', 5))
                expected_total_ch = expected_mel_ch + 3  # mel 채널 + IV(3채널)
                print('[Task36] expected mel channels: {}, expected total input channels: {}'.format(
                    expected_mel_ch, expected_total_ch
                ))
                if data_in[1] != expected_total_ch:
                    print('[Task36] 경고: 실제 data_in 채널({}) != 기대 채널({})'.format(data_in[1], expected_total_ch))

            if params['finetune_mode']:
                print('Running in finetuning mode. Initializing the model to the weights - {}'.format(params['pretrained_model_weights']))
                state_dict = torch.load(params['pretrained_model_weights'], map_location='cpu')
                if params['modality'] == 'audio_visual':
                    state_dict = {k: v for k, v in state_dict.items() if 'fnn' not in k}
                _load_state_dict_flexible_input(model, state_dict, verbose=True)
            trainable_parameters = _apply_trainable_scope(model, params.get('trainable_scope', 'all'))

            print('---------------- SELD-net -------------------')
            print('FEATURES:\n\tdata_in: {}\n\tdata_out: {}\n'.format(data_in, data_out))
            print('MODEL:\n\tdropout_rate: {}\n\tCNN: nb_cnn_filt: {}, f_pool_size{}, t_pool_size{}\n, rnn_size: {}\n, nb_attention_blocks: {}\n, fnn_size: {}\n'.format(
                params['dropout_rate'], params['nb_cnn2d_filt'], params['f_pool_size'], params['t_pool_size'], params['rnn_size'], params['nb_self_attn_layers'],
                params['fnn_size']))
            print(model)

            # Dump results in DCASE output format for calculating final scores
            dcase_output_val_folder = os.path.join(params['dcase_output_dir'], '{}_{}_val'.format(unique_name, strftime("%Y%m%d%H%M%S", gmtime())))
            cls_feature_class.delete_and_create_folder(dcase_output_val_folder)
            print('Dumping recording-wise val results in: {}'.format(dcase_output_val_folder))

            # Initialize evaluation metric class
            ref_init_start = time.time()
            print('[Debug] ComputeSELDResults 초기화 시작', flush=True)
            score_obj = ComputeSELDResults(params)
            print('[Debug] ComputeSELDResults 초기화 완료 ({:.2f}s)'.format(time.time() - ref_init_start), flush=True)

            # start training
            best_val_epoch = -1
            best_ER, best_F, best_LE, best_LR, best_seld_scr, best_dist_err, best_rel_dist_err = 1., 0., 180., 0., 9999, 999999., 999999.
            patience_cnt = 0
            print('[Debug] Early stopping 설정: metric={}, patience={}, min_delta={}'.format(
                params.get('early_stop_metric', 'f_score'),
                params['patience'],
                params.get('early_stop_min_delta', 0.0)
            ))
            if params.get('early_stop_metric', 'f_score') == 'f_seld_hybrid':
                print('[Debug] Hybrid early stop weight (SELD): {}'.format(params.get('early_stop_seld_weight', 0.35)))
            print('[Debug] ACCDOA SED threshold: {}'.format(params.get('accdoa_sed_thresh', 0.5)))

            nb_epoch = 2 if params['quick_test'] else params['nb_epochs']
            optimizer = optim.Adam(trainable_parameters, lr=params['lr'])
            criterion = _build_criterion(params)

            for epoch_cnt in range(nb_epoch):
                # ---------------------------------------------------------------------
                # TRAINING
                # ---------------------------------------------------------------------
                print(f"\n[Debug] ================== Epoch {epoch_cnt} 시작 ==================")
                start_time = time.time()
                train_loss = train_epoch(data_gen_train, optimizer, model, criterion, params, device)
                train_time = time.time() - start_time
                # ---------------------------------------------------------------------
                # VALIDATION
                # ---------------------------------------------------------------------

                start_time = time.time()
                val_loss = test_epoch(data_gen_val, model, criterion, dcase_output_val_folder, params, device)
                # Calculate the DCASE 2021 metrics - Location-aware detection and Class-aware localization scores

                val_ER, val_F, val_LE, val_dist_err, val_rel_dist_err, val_LR, val_seld_scr, classwise_val_scr = score_obj.get_SELD_Results(dcase_output_val_folder)

                val_time = time.time() - start_time

                # 설정된 지표 기준으로 best 모델 갱신
                if _is_metric_improved(params, val_F, val_seld_scr, best_F, best_seld_scr):
                    best_val_epoch, best_ER, best_F, best_LE, best_LR, best_seld_scr, best_dist_err = epoch_cnt, val_ER, val_F, val_LE, val_LR, val_seld_scr, val_dist_err
                    best_rel_dist_err = val_rel_dist_err
                    torch.save(model.state_dict(), model_name)
                    patience_cnt = 0
                else:
                    patience_cnt += 1

                # Print stats
                print(
                    'epoch: {}, time: {:0.2f}/{:0.2f}, '
                    'train_loss: {:0.4f}, val_loss: {:0.4f}, '
                    'F/AE/Dist_err/Rel_dist_err/SELD: {}, '
                    'best_val_epoch: {} {}'.format(
                        epoch_cnt, train_time, val_time,
                        train_loss, val_loss,
                        '{:0.2f}/{:0.2f}/{:0.2f}/{:0.2f}/{:0.2f}'.format(val_F, val_LE, val_dist_err, val_rel_dist_err, val_seld_scr),
                        best_val_epoch,
                        '({:0.2f}/{:0.2f}/{:0.2f}/{:0.2f}/{:0.2f})'.format( best_F, best_LE, best_dist_err, best_rel_dist_err, best_seld_scr))
                )

                if patience_cnt > params['patience']:
                    print('[Debug] Early stopping 발동: {} epochs 동안 개선 없음'.format(patience_cnt))
                    break

            # ---------------------------------------------------------------------
            # Evaluate on unseen test data
            # ---------------------------------------------------------------------
            print('Load best model weights')
            model.load_state_dict(torch.load(model_name, map_location='cpu'))

            print('Loading unseen test dataset:')
            data_gen_test = cls_data_generator.DataGenerator(
                params=params, split=test_splits[split_cnt], shuffle=False, per_file=True
            )

            # Dump results in DCASE output format for calculating final scores
            dcase_output_test_folder = os.path.join(params['dcase_output_dir'], '{}_{}_test'.format(unique_name, strftime("%Y%m%d%H%M%S", gmtime())))
            cls_feature_class.delete_and_create_folder(dcase_output_test_folder)
            print('Dumping recording-wise test results in: {}'.format(dcase_output_test_folder))


            test_loss = test_epoch(data_gen_test, model, criterion, dcase_output_test_folder, params, device)

            use_jackknife=True
            test_ER, test_F, test_LE, test_dist_err, test_rel_dist_err, test_LR, test_seld_scr, classwise_test_scr = score_obj.get_SELD_Results(dcase_output_test_folder, is_jackknife=use_jackknife )

            print('SELD score (early stopping metric): {:0.2f} {}'.format(test_seld_scr[0] if use_jackknife else test_seld_scr, '[{:0.2f}, {:0.2f}]'.format(test_seld_scr[1][0], test_seld_scr[1][1]) if use_jackknife else ''))
            print('SED metrics: F-score: {:0.1f} {}'.format(100* test_F[0]  if use_jackknife else 100* test_F, '[{:0.2f}, {:0.2f}]'.format(100* test_F[1][0], 100* test_F[1][1]) if use_jackknife else ''))
            print('DOA metrics: Angular error: {:0.1f} {}'.format(test_LE[0] if use_jackknife else test_LE, '[{:0.2f} , {:0.2f}]'.format(test_LE[1][0], test_LE[1][1]) if use_jackknife else ''))
            print('Distance metrics: {:0.2f} {}'.format(test_dist_err[0] if use_jackknife else test_dist_err, '[{:0.2f} , {:0.2f}]'.format(test_dist_err[1][0], test_dist_err[1][1]) if use_jackknife else ''))
            print('Relative Distance metrics: {:0.2f} {}'.format(test_rel_dist_err[0] if use_jackknife else test_rel_dist_err, '[{:0.2f} , {:0.2f}]'.format(test_rel_dist_err[1][0], test_rel_dist_err[1][1]) if use_jackknife else ''))

            if params['average']=='macro':
                print('Classwise results on unseen test data')
                print('Class\tF\tAE\tdist_err\treldist_err\tSELD_score')
                for cls_cnt in range(params['unique_classes']):
                    print('{}\t{:0.2f} {}\t{:0.2f} {}\t{:0.2f} {}\t{:0.2f} {}\t{:0.2f} {}'.format(
                        cls_cnt,

                        classwise_test_scr[0][1][cls_cnt] if use_jackknife else classwise_test_scr[1][cls_cnt],
                        '[{:0.2f}, {:0.2f}]'.format(classwise_test_scr[1][1][cls_cnt][0],
                                                    classwise_test_scr[1][1][cls_cnt][1]) if use_jackknife else '',
                        classwise_test_scr[0][2][cls_cnt] if use_jackknife else classwise_test_scr[2][cls_cnt],
                        '[{:0.2f}, {:0.2f}]'.format(classwise_test_scr[1][2][cls_cnt][0],
                                                    classwise_test_scr[1][2][cls_cnt][1]) if use_jackknife else '',
                        classwise_test_scr[0][3][cls_cnt] if use_jackknife else classwise_test_scr[3][cls_cnt],
                        '[{:0.2f}, {:0.2f}]'.format(classwise_test_scr[1][3][cls_cnt][0],
                                                    classwise_test_scr[1][3][cls_cnt][1]) if use_jackknife else '',
                        classwise_test_scr[0][4][cls_cnt] if use_jackknife else classwise_test_scr[4][cls_cnt],
                        '[{:0.2f}, {:0.2f}]'.format(classwise_test_scr[1][4][cls_cnt][0],
                                                    classwise_test_scr[1][4][cls_cnt][1]) if use_jackknife else '',

                        classwise_test_scr[0][6][cls_cnt] if use_jackknife else classwise_test_scr[6][cls_cnt],
                        '[{:0.2f}, {:0.2f}]'.format(classwise_test_scr[1][6][cls_cnt][0],
                                                    classwise_test_scr[1][6][cls_cnt][1]) if use_jackknife else ''))

    if params['mode'] == 'eval':

        print('Loading evaluation dataset:')
        data_gen_eval = cls_data_generator.DataGenerator(
            params=params, shuffle=False, per_file=True, is_eval=True)

        if params['modality'] == 'audio_visual':
            data_in, vid_data_in, data_out = data_gen_eval.get_data_sizes()
            model = seldnet_model.SeldModel(data_in, data_out, params, vid_data_in).to(device)
        else:
            data_in, data_out = data_gen_eval.get_data_sizes()
            model = seldnet_model.SeldModel(data_in, data_out, params).to(device)

        print('Load best model weights')
        model_name = os.path.join(params['model_dir'], '3_1_dev_split0_multiaccdoa_foa_model.h5')
        model.load_state_dict(torch.load(model_name, map_location='cpu'))

        # Dump results in DCASE output format for calculating final scores
        loc_output = 'multiaccdoa' if params['multi_accdoa'] else 'accdoa'

        dcase_output_test_folder = os.path.join(params['dcase_output_dir'], '{}_{}_{}_eval'.format(params['dataset'], loc_output, strftime("%Y%m%d%H%M%S", gmtime())))
        cls_feature_class.delete_and_create_folder(dcase_output_test_folder)
        print('Dumping recording-wise eval results in: {}'.format(dcase_output_test_folder))

        eval_epoch(data_gen_eval, model, dcase_output_test_folder, params, device)


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv))
    except (ValueError, IOError) as e:
        sys.exit(e)
