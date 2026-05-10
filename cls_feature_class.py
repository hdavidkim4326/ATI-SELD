# Contains routines for labels creation, features extraction and normalization
#

try:
    from PIL import Image
except ImportError:
    Image = None
import os
import glob
import numpy as np
import scipy.io.wavfile as wav
from sklearn import preprocessing
import joblib
try:
    from IPython import embed
except ImportError:
    def embed(*args, **kwargs):
        return None
import matplotlib.pyplot as plot
try:
    import librosa
except ImportError:
    librosa = None
plot.switch_backend('agg')
import shutil
import math
import wave
import contextlib
try:
    import cv2
except ImportError:
    cv2 = None



def nCr(n, r):
    return math.factorial(n) // math.factorial(r) // math.factorial(n-r)


class FeatureClass:
    def __init__(self, params, is_eval=False):
        """

        :param params: parameters dictionary
        :param is_eval: if True, does not load dataset labels.
        """

        # Input directories
        self._feat_label_dir = params['feat_label_dir']
        self._dataset_dir = params['dataset_dir']
        self._dataset_combination = '{}_{}'.format(params['dataset'], 'eval' if is_eval else 'dev')
        self._aud_dir = os.path.join(self._dataset_dir, self._dataset_combination)

        self._desc_dir = None if is_eval else os.path.join(self._dataset_dir, 'metadata_dev')

        self._vid_dir = os.path.join(self._dataset_dir, 'video_{}'.format('eval' if is_eval else 'dev'))
        # Output directories
        self._label_dir = None
        self._feat_dir = None
        self._feat_dir_norm = None
        self._vid_feat_dir = None

        # Local parameters
        self._is_eval = is_eval

        self._fs = params['fs']
        self._hop_len_s = params['hop_len_s']
        self._hop_len = int(self._fs * self._hop_len_s)

        self._label_hop_len_s = params['label_hop_len_s']
        self._label_hop_len = int(self._fs * self._label_hop_len_s)
        self._label_frame_res = self._fs / float(self._label_hop_len)
        self._nb_label_frames_1s = int(self._label_frame_res)

        self._win_len = 2 * self._hop_len
        self._nfft = self._next_greater_power_of_2(self._win_len)

        self._dataset = params['dataset']
        self._eps = 1e-8
        self._nb_channels = 4

        if librosa is None:
            raise ImportError('librosa is required for feature extraction. Please install librosa.')

        # L2 입력 제어
        self._l2_mode = params.get('l2_mode', 'foa_tf_softmask')
        self._l2_enable = bool(params.get('l2_enable', False))
        if self._l2_enable:
            if self._dataset == 'foa':
                self._l2_enable = self._l2_mode.startswith('foa_')
            elif self._dataset == 'mic':
                self._l2_enable = self._l2_mode == 'mic_salsa_beambank_frontend'
            else:
                self._l2_enable = False
        self._l2_mask_tau = float(params.get('l2_mask_tau', 0.05))
        self._l2_mask_tau_base = float(params.get('l2_mask_tau_base', 0.2))
        self._l2_mask_k = float(params.get('l2_mask_k', 10.0))
        self._l2_diffuseness_alpha = float(params.get('l2_diffuseness_alpha', 0.5))
        self._l2_iv_blend_lambda = float(params.get('l2_iv_blend_lambda', 0.5))
        self._l2_iv_blend_lambda_min = float(params.get('l2_iv_blend_lambda_min', 0.2))
        self._l2_iv_blend_lambda_max = float(params.get('l2_iv_blend_lambda_max', 0.6))
        self._l2_iv_blend_gamma = float(params.get('l2_iv_blend_gamma', 1.5))
        self._l3_prior_dir = params.get('l3_prior_dir', '')
        self._l3_prior_topk = int(params.get('l3_prior_topk', 3))
        self._l3_saliency_beta = float(params.get('l3_saliency_beta', 12.0))
        self._l3_saliency_tau = float(params.get('l3_saliency_tau', 0.15))
        self._l3_saliency_default = float(params.get('l3_saliency_default', 0.5))
        self._l3_saliency_temp_smooth = float(params.get('l3_saliency_temp_smooth', 0.8))
        self._l3_saliency_use_energy_gate = bool(params.get('l3_saliency_use_energy_gate', True))
        self._l3_saliency_energy_gamma = float(params.get('l3_saliency_energy_gamma', 0.5))
        self._l3_iv_gain_max = float(params.get('l3_iv_gain_max', 0.35))
        self._l3_iv_delta_clip = float(params.get('l3_iv_delta_clip', 0.30))
        self._l3_iv_conf_gamma = float(params.get('l3_iv_conf_gamma', 1.2))
        self._l3_iv_conf_floor = float(params.get('l3_iv_conf_floor', 0.05))
        self._oracle_mode = str(params.get('oracle_mode', 'unconstrained')).lower()
        self._oracle_update_frames = int(params.get('oracle_update_frames', 10))
        self._oracle_slew_deg_per_sec = float(params.get('oracle_slew_deg_per_sec', 30.0))
        self._oracle_suffix = str(params.get('oracle_suffix', 'oracleyaw')).lower()
        self._teacher_export_enable = bool(params.get('teacher_export_enable', False))
        self._teacher_action_tag = str(params.get('teacher_action_tag', '')).strip()
        self._teacher_yaw_bin_step_deg = float(params.get('teacher_yaw_bin_step_deg', 10.0))
        self._yaw_action_dir = str(params.get('yaw_action_dir', '')).strip()
        self._l2_topk_k = max(1, int(params.get('l2_topk_k', 2)))
        self._l2_topk_blend_alpha = float(params.get('l2_topk_blend_alpha', 0.5))
        self._l2_topk_weight_power = float(params.get('l2_topk_weight_power', 1.0))
        self._l2_topk_confidence_floor = float(params.get('l2_topk_confidence_floor', 0.25))
        self._normalized_wts_file_override = str(params.get('normalized_wts_file_override', '')).strip()
        self._allowed_file_ids = self._normalize_allowed_file_ids(params.get('allowed_file_ids', []))
        self._beam_azimuths_deg = list(params.get('beam_azimuths_deg', [-90, -60, -30, 0, 30, 60, 90]))
        self._beam_patterns = list(params.get('beam_patterns', ['omni', 'cardioid', 'narrow']))
        self._beam_update_frames = int(params.get('beam_update_frames', 10))
        self._beam_switch_penalty_weight = float(params.get('beam_switch_penalty_weight', 0.0))
        self._beam_alpha = float(params.get('beam_alpha', 0.5))
        self._beam_alpha_set = [float(val) for val in params.get('beam_alpha_set', [0.0, 0.2, 0.4, 0.6])]
        self._beam_oracle_mode = str(params.get('beam_oracle_mode', 'surrogate')).lower()
        self._beam_oracle_cov_weight = float(params.get('beam_oracle_cov_weight', 1.0))
        self._beam_oracle_multi_weight = float(params.get('beam_oracle_multi_weight', 0.6))
        self._beam_oracle_narrow_penalty_weight = float(params.get('beam_oracle_narrow_penalty_weight', 0.5))
        self._beam_oracle_alpha_target_weight = float(params.get('beam_oracle_alpha_target_weight', 0.25))
        self._beam_oracle_top2_min_score = float(params.get('beam_oracle_top2_min_score', 0.10))
        self._beam_oracle_top2_max_gap = float(params.get('beam_oracle_top2_max_gap', 0.30))
        self._beam_selector_train = str(params.get('beam_selector_train', 'gt_oracle')).lower()
        self._beam_selector_eval = str(params.get('beam_selector_eval', 'simple_proxy')).lower()
        self._task72_version = str(params.get('task72_version', 'v1')).lower()
        self._mic_geometry_profile = str(params.get('mic_geometry_profile', 'starss23')).lower()

        self._multi_accdoa = params['multi_accdoa']
        self._use_salsalite = params['use_salsalite']
        if self._use_salsalite and self._dataset=='mic':
            # Initialize the spatial feature constants
            self._lower_bin = int(np.floor(params['fmin_doa_salsalite'] * self._nfft / float(self._fs)))
            self._lower_bin = np.max((1, self._lower_bin))
            self._upper_bin = int(np.floor(np.min((params['fmax_doa_salsalite'], self._fs//2)) * self._nfft / float(self._fs)))


            # Normalization factor for salsalite
            c = 343
            self._delta = 2 * np.pi * self._fs / (self._nfft * c)
            self._freq_vector = np.arange(self._nfft//2 + 1)
            self._freq_vector[0] = 1
            self._freq_vector = self._freq_vector[None, :, None]  # 1 x n_bins x 1

            # Initialize spectral feature constants
            self._cutoff_bin = int(np.floor(params['fmax_spectra_salsalite'] * self._nfft / float(self._fs)))
            assert self._upper_bin <= self._cutoff_bin, 'Upper bin for doa featurei {} is higher than cutoff bin for spectrogram {}!'.format()
            self._nb_mel_bins = self._cutoff_bin - self._lower_bin
        else:
            self._nb_mel_bins = params['nb_mel_bins']
            self._mel_wts = librosa.filters.mel(sr=self._fs, n_fft=self._nfft, n_mels=self._nb_mel_bins).T
        # Sound event classes dictionary
        self._nb_unique_classes = params['unique_classes']

        self._filewise_frames = {}
        self._debug_plot_saved = False
        self._l3_prior_csv_by_file = {}
        self._l3_prior_cache = {}
        self._metadata_csv_by_file = {}
        self._oracle_desc_cache = {}
        self._oracle_yaw_label_cache = {}
        self._oracle_yaw_feat_cache = {}
        self._external_yaw_csv_by_file = {}
        self._external_yaw_label_cache = {}
        self._external_topk_yaw_cache = {}
        self._oracle_debug_printed = False
        self._teacher_action_exported = set()
        self._beam_candidates = []
        self._beam_oracle_label_cache = {}
        self._beam_oracle_feat_cache = {}
        self._beam_model_oracle_label_cache = {}
        self._beam_model_oracle_feat_cache = {}
        self._beam_debug_printed = False
        self._mic_beam_action_label_cache = {}
        self._mic_beam_channel_weights = None
        self._mic_beam_debug_printed = False

        if self._oracle_update_frames <= 0:
            self._oracle_update_frames = 1
        if self._beam_update_frames <= 0:
            self._beam_update_frames = 1
        if len(self._beam_alpha_set) == 0:
            self._beam_alpha_set = [self._beam_alpha]
        self._beam_alpha_set = sorted(set([float(np.clip(alpha, 0.0, 1.0)) for alpha in self._beam_alpha_set]))
        if self._oracle_mode not in ('unconstrained', 'realistic'):
            print('[{}] 경고: 알 수 없는 oracle_mode={} -> unconstrained로 대체'.format(
                self._get_foa_oracle_task_tag(), self._oracle_mode
            ))
            self._oracle_mode = 'unconstrained'
        if not self._oracle_suffix:
            self._oracle_suffix = 'oracleyaw'
        if self._teacher_yaw_bin_step_deg <= 0.0:
            self._teacher_yaw_bin_step_deg = 10.0
        if self._allowed_file_ids:
            print('[FeatureClass] allowed_file_ids: {}'.format(len(self._allowed_file_ids)))

        if self._l2_enable and self._l2_mode in ('foa_l3_guided_reinforcement', 'foa_tf_iv_l3_aware_residual_dynamic'):
            self._l3_prior_csv_by_file = self._index_l3_prior_csv_files()
            print('[Task36] L3 prior indexed files: {}'.format(len(self._l3_prior_csv_by_file)))
        if self._l2_enable and self._l2_mode in (
            'foa_oracle_yaw',
            'foa_beambank_oracle',
            'foa_beambank_model_oracle',
            'mic_salsa_beambank_frontend',
        ):
            self._metadata_csv_by_file = self._index_metadata_csv_files()
            if self._l2_mode == 'foa_beambank_model_oracle':
                mode_tag = 'Task62-v2'
            elif self._l2_mode == 'foa_beambank_oracle':
                mode_tag = 'Task62-v1'
            elif self._l2_mode == 'mic_salsa_beambank_frontend':
                mode_tag = self._get_mic_beam_task_tag()
            else:
                mode_tag = self._get_foa_oracle_task_tag()
            print('[{}] metadata indexed files: {}'.format(mode_tag, len(self._metadata_csv_by_file)))
        if self._l2_enable and self._l2_mode in ('foa_external_yaw', 'foa_external_topk_yaw'):
            self._external_yaw_csv_by_file = self._index_external_yaw_csv_files()
            print('[Task63-Eval] external yaw csv indexed files: {}'.format(len(self._external_yaw_csv_by_file)))
        if self._l2_enable and self._l2_mode in (
            'foa_beambank_oracle',
            'foa_beambank_model_oracle',
            'mic_salsa_beambank_frontend',
        ):
            self._beam_candidates = self._build_beam_candidates()
            if self._l2_mode == 'foa_beambank_model_oracle':
                mode_tag = 'Task62-v2'
            elif self._l2_mode == 'foa_beambank_oracle':
                mode_tag = 'Task62-v1'
            else:
                mode_tag = self._get_mic_beam_task_tag()
            print('[{}] beam candidates: {}'.format(mode_tag, len(self._beam_candidates)))

    def get_frame_stats(self):

        if len(self._filewise_frames) != 0:
            return

        print('Computing frame stats:')
        print('\t\taud_dir {}\n\t\tdesc_dir {}\n\t\tfeat_dir {}'.format(
            self._aud_dir, self._desc_dir, self._feat_dir))
        for file_id, wav_path in self._iter_audio_files():
            with contextlib.closing(wave.open(wav_path, 'r')) as f:
                audio_len = f.getnframes()
            nb_feat_frames = int(audio_len / float(self._hop_len))
            nb_label_frames = int(audio_len / float(self._label_hop_len))
            self._filewise_frames[file_id] = [nb_feat_frames, nb_label_frames]
        return

    @staticmethod
    def _normalize_file_id(file_name):
        return os.path.splitext(os.path.basename(str(file_name)))[0]

    def _normalize_allowed_file_ids(self, allowed_file_ids):
        if allowed_file_ids is None:
            return set()
        if isinstance(allowed_file_ids, str):
            allowed_file_ids = [token.strip() for token in allowed_file_ids.split(',') if token.strip()]
        normalized = set()
        for file_name in allowed_file_ids:
            file_id = self._normalize_file_id(file_name)
            if file_id:
                normalized.add(file_id)
        return normalized

    def _is_allowed_file_id(self, file_id):
        return (not self._allowed_file_ids) or (str(file_id) in self._allowed_file_ids)

    def _iter_audio_files(self):
        if not os.path.isdir(self._aud_dir):
            return
        for sub_folder in sorted(os.listdir(self._aud_dir)):
            loc_aud_folder = os.path.join(self._aud_dir, sub_folder)
            if not os.path.isdir(loc_aud_folder):
                continue
            for file_name in sorted(os.listdir(loc_aud_folder)):
                if not file_name.endswith('.wav'):
                    continue
                file_id = self._normalize_file_id(file_name)
                if not self._is_allowed_file_id(file_id):
                    continue
                yield file_id, os.path.join(loc_aud_folder, file_name)

    def _iter_desc_files(self):
        if self._desc_dir is None or not os.path.isdir(self._desc_dir):
            return
        for sub_folder in sorted(os.listdir(self._desc_dir)):
            loc_desc_folder = os.path.join(self._desc_dir, sub_folder)
            if not os.path.isdir(loc_desc_folder):
                continue
            for file_name in sorted(os.listdir(loc_desc_folder)):
                if not file_name.endswith('.csv'):
                    continue
                file_id = self._normalize_file_id(file_name)
                if not self._is_allowed_file_id(file_id):
                    continue
                yield file_id, os.path.join(loc_desc_folder, file_name)

    def _load_audio(self, audio_path):
        fs, audio = wav.read(audio_path)
        audio = audio[:, :self._nb_channels] / 32768.0 + self._eps
        return audio, fs

    # INPUT FEATURES
    @staticmethod
    def _next_greater_power_of_2(x):
        return 2 ** (x - 1).bit_length()

    def _spectrogram(self, audio_input, _nb_frames):
        _nb_ch = audio_input.shape[1]
        nb_bins = self._nfft // 2
        spectra = []
        for ch_cnt in range(_nb_ch):
            stft_ch = librosa.core.stft(np.asfortranarray(audio_input[:, ch_cnt]), n_fft=self._nfft, hop_length=self._hop_len,
                                        win_length=self._win_len, window='hann')
            spectra.append(stft_ch[:, :_nb_frames])
        return np.array(spectra).T

    def _get_feature_variant_suffix(self):
        if self._l2_enable and self._dataset == 'foa':
            if self._l2_mode == 'foa_tf_softmask':
                return '_l2foa'
            if self._l2_mode == 'foa_tf_adaptive_softmask':
                return '_l2foa_adapt'
            if self._l2_mode == 'foa_tf_decoupled_adaptive_softmask':
                return '_l2foa_decoupled'
            if self._l2_mode == 'foa_tf_iv_adaptive_residual':
                return '_l2foa_ivres'
            if self._l2_mode == 'foa_tf_iv_adaptive_residual_dynamic':
                return '_l2foa_ivresdyn'
            if self._l2_mode == 'foa_l3_guided_reinforcement':
                return '_l2foa_l3ssa'
            if self._l2_mode == 'foa_tf_iv_l3_aware_residual_dynamic':
                return '_l2foa_l3ivact'
            if self._l2_mode == 'foa_oracle_yaw':
                return '_l2foa_{}'.format(self._oracle_suffix)
            if self._l2_mode == 'foa_external_yaw':
                return '_l2foa_{}'.format(self._oracle_suffix)
            if self._l2_mode == 'foa_external_topk_yaw':
                return '_l2foa_{}_topk{}'.format(self._oracle_suffix, int(self._l2_topk_k))
            if self._l2_mode == 'foa_beambank_oracle':
                return '_l2foa_beamoracle'
            if self._l2_mode == 'foa_beambank_model_oracle':
                return '_l2foa_beamoraclev2'
        if self._l2_enable and self._dataset == 'mic':
            if self._l2_mode == 'mic_salsa_beambank_frontend':
                if self._task72_version in ('upper', 'ub', 'task721'):
                    return '_l2mic_salsa_beam721ub'
                return '_l2mic_salsa_beam72'
        return ''

    def _get_mic_beam_task_tag(self):
        if self._task72_version in ('upper', 'ub', 'task721'):
            return 'Task721-UB'
        return 'Task72-v1'

    def _get_foa_oracle_task_tag(self):
        oracle_task_map = {
            'oracleyaw': 'Task61',
            'oracleyaw611': 'Task611',
            'oracleyaw612': 'Task612',
            'oracleyaw613': 'Task613',
        }
        return oracle_task_map.get(self._oracle_suffix, 'Task61')

    def _index_metadata_csv_files(self):
        csv_by_file = {}
        if self._desc_dir is None or not os.path.isdir(self._desc_dir):
            return csv_by_file
        for root, _, files in os.walk(self._desc_dir):
            for file_name in files:
                if not file_name.endswith('.csv'):
                    continue
                file_id = os.path.splitext(file_name)[0]
                csv_path = os.path.join(root, file_name)
                if file_id not in csv_by_file:
                    csv_by_file[file_id] = csv_path
        return csv_by_file

    def _get_metadata_csv_for_file(self, file_id):
        return self._metadata_csv_by_file.get(file_id)

    def _index_external_yaw_csv_files(self):
        csv_by_file = {}
        if not self._yaw_action_dir:
            return csv_by_file

        yaw_dir = self._yaw_action_dir
        if not os.path.isabs(yaw_dir):
            yaw_dir = os.path.abspath(os.path.join(os.getcwd(), yaw_dir))
        if not os.path.isdir(yaw_dir):
            print('[Task63-Eval] 경고: yaw_action_dir를 찾지 못했습니다: {}'.format(yaw_dir))
            return csv_by_file

        for csv_path in glob.glob(os.path.join(yaw_dir, '*.csv')):
            file_id = os.path.splitext(os.path.basename(csv_path))[0]
            csv_by_file[file_id] = csv_path
        return csv_by_file

    def _load_gt_desc_cartesian_for_file(self, file_id):
        if file_id in self._oracle_desc_cache:
            return self._oracle_desc_cache[file_id]

        csv_path = self._get_metadata_csv_for_file(file_id)
        if csv_path is None:
            self._oracle_desc_cache[file_id] = {}
            return {}

        try:
            desc_file_polar = self.load_output_format_file(csv_path)
            desc_file = self.convert_output_format_polar_to_cartesian(desc_file_polar)
        except Exception as err:
            print('[Oracle] 경고: metadata 로딩 실패 {} ({})'.format(csv_path, err))
            desc_file = {}

        self._oracle_desc_cache[file_id] = desc_file
        return desc_file

    @staticmethod
    def _wrap_angle_rad(angle_rad):
        return (angle_rad + np.pi) % (2.0 * np.pi) - np.pi

    def _compute_mean_dir_from_events(self, events):
        if not events:
            return None
        dirs = []
        for event in events:
            if len(event) < 5:
                continue
            vec = np.array(event[2:5], dtype=np.float32)
            norm = np.linalg.norm(vec)
            if norm < self._eps:
                continue
            dirs.append(vec / (norm + self._eps))
        if not dirs:
            return None
        mean_vec = np.sum(np.stack(dirs, axis=0), axis=0)
        mean_norm = np.linalg.norm(mean_vec)
        if mean_norm < self._eps:
            return None
        return mean_vec / (mean_norm + self._eps)

    def get_teacher_action_dir(self):
        action_tag = self._teacher_action_tag if self._teacher_action_tag else self._oracle_suffix
        return os.path.join(os.getcwd(), 'teacher_actions', action_tag)

    def _quantize_yaw_deg_to_bin(self, yaw_deg):
        step_deg = max(self._teacher_yaw_bin_step_deg, self._eps)
        yaw_wrapped = ((float(yaw_deg) + 180.0) % 360.0) - 180.0
        bin_idx = int(np.floor((yaw_wrapped + 180.0) / step_deg))
        nb_bins = max(1, int(np.ceil(360.0 / step_deg)))
        if bin_idx >= nb_bins:
            bin_idx = nb_bins - 1
        if bin_idx < 0:
            bin_idx = 0
        return bin_idx

    def _export_oracle_teacher_actions(self, file_id, yaw_label):
        if not self._teacher_export_enable:
            return
        if file_id in self._teacher_action_exported:
            return

        teacher_dir = self.get_teacher_action_dir()
        create_folder(teacher_dir)
        csv_path = os.path.join(teacher_dir, '{}.csv'.format(file_id))
        update_frames = max(1, int(self._oracle_update_frames))

        with open(csv_path, 'w') as fid:
            fid.write(
                'file_id,segment_idx,start_label_frame,start_time_s,duration_frames,'
                'yaw_rad,yaw_deg,yaw_bin,oracle_mode,oracle_update_frames,oracle_slew_deg_per_sec\n'
            )
            segment_idx = 0
            for start_frame in range(0, len(yaw_label), update_frames):
                yaw_rad = float(yaw_label[start_frame]) if len(yaw_label) else 0.0
                yaw_deg = float(np.rad2deg(yaw_rad))
                yaw_bin = self._quantize_yaw_deg_to_bin(yaw_deg)
                duration_frames = min(update_frames, len(yaw_label) - start_frame)
                fid.write(
                    '{},{},{},{:.3f},{},{:.6f},{:.3f},{},{},{},{}\n'.format(
                        file_id,
                        segment_idx,
                        start_frame,
                        start_frame * self._label_hop_len_s,
                        duration_frames,
                        yaw_rad,
                        yaw_deg,
                        yaw_bin,
                        self._oracle_mode,
                        update_frames,
                        self._oracle_slew_deg_per_sec,
                    )
                )
                segment_idx += 1

        self._teacher_action_exported.add(file_id)

    def _load_external_yaw_label(self, file_id, nb_label_frames=None):
        cached = self._external_yaw_label_cache.get(file_id)
        if cached is not None and (nb_label_frames is None or len(cached) == int(nb_label_frames)):
            return cached

        csv_path = self._external_yaw_csv_by_file.get(file_id)
        if csv_path is None:
            if nb_label_frames is None:
                return np.zeros((0,), dtype=np.float32)
            yaw_label = np.zeros((int(nb_label_frames),), dtype=np.float32)
            self._external_yaw_label_cache[file_id] = yaw_label
            return yaw_label

        rows = []
        max_frame = -1
        with open(csv_path, 'r') as fid:
            header = fid.readline().strip().split(',')
            for line in fid:
                words = line.strip().split(',')
                if len(words) < 5:
                    continue
                row = {header[idx]: words[idx] for idx in range(min(len(header), len(words)))}
                start_frame = int(float(row.get('start_label_frame', words[2])))
                duration_frames = int(float(row.get('duration_frames', words[4])))
                if 'yaw_rad' in row:
                    yaw_rad = float(row['yaw_rad'])
                elif 'yaw_deg' in row:
                    yaw_rad = float(np.deg2rad(float(row['yaw_deg'])))
                else:
                    yaw_rad = 0.0
                rows.append((start_frame, duration_frames, yaw_rad))
                max_frame = max(max_frame, start_frame + max(duration_frames, 1))

        if nb_label_frames is None:
            nb_label_frames = max_frame
        nb_label_frames = max(0, int(nb_label_frames))
        yaw_label = np.zeros((nb_label_frames,), dtype=np.float32)
        current_yaw = 0.0
        prev_end = 0
        for start_frame, duration_frames, yaw_rad in sorted(rows, key=lambda x: x[0]):
            start_frame = max(0, min(start_frame, nb_label_frames))
            end_frame = max(start_frame, min(start_frame + max(duration_frames, 1), nb_label_frames))
            if prev_end < start_frame:
                yaw_label[prev_end:start_frame] = current_yaw
            current_yaw = self._wrap_angle_rad(yaw_rad)
            yaw_label[start_frame:end_frame] = current_yaw
            prev_end = end_frame
        if prev_end < nb_label_frames:
            yaw_label[prev_end:] = current_yaw

        self._external_yaw_label_cache[file_id] = yaw_label
        return yaw_label

    def _match_external_topk_frame_count(self, payload, nb_label_frames):
        nb_label_frames = max(0, int(nb_label_frames))
        out = {}
        for key, value in payload.items():
            arr = np.asarray(value)
            if arr.ndim == 1:
                matched = np.zeros((nb_label_frames,), dtype=arr.dtype)
                use = min(nb_label_frames, arr.shape[0])
                if use > 0:
                    matched[:use] = arr[:use]
                    if use < nb_label_frames:
                        matched[use:] = arr[use - 1]
            elif arr.ndim == 2:
                matched = np.zeros((nb_label_frames, arr.shape[1]), dtype=arr.dtype)
                use = min(nb_label_frames, arr.shape[0])
                if use > 0:
                    matched[:use, :] = arr[:use, :]
                    if use < nb_label_frames:
                        matched[use:, :] = arr[use - 1, :]
            else:
                matched = arr
            out[key] = matched
        return out

    def _load_external_topk_schedule(self, file_id, nb_label_frames=None):
        cached = self._external_topk_yaw_cache.get(file_id)
        if cached is None:
            csv_path = self._external_yaw_csv_by_file.get(file_id)
            if csv_path is None:
                empty = {
                    'expected_yaw_rad': np.zeros((0,), dtype=np.float32),
                    'top1_prob': np.zeros((0,), dtype=np.float32),
                    'entropy_norm': np.ones((0,), dtype=np.float32),
                    'yaw_topk_rad': np.zeros((0, int(self._l2_topk_k)), dtype=np.float32),
                    'weight_topk': np.zeros((0, int(self._l2_topk_k)), dtype=np.float32),
                }
                return self._match_external_topk_frame_count(empty, nb_label_frames or 0)

            rows = []
            max_frame = -1
            max_k = 0
            with open(csv_path, 'r') as fid:
                header = fid.readline().strip().split(',')
                for line in fid:
                    words = line.strip().split(',')
                    if len(words) < 5:
                        continue
                    row = {header[idx]: words[idx] for idx in range(min(len(header), len(words)))}
                    start_frame = int(float(row.get('start_label_frame', words[2])))
                    duration_frames = int(float(row.get('duration_frames', words[4])))
                    expected_yaw_rad = float(row.get('expected_yaw_rad', row.get('yaw_rad', 0.0) or 0.0))
                    top1_prob = float(row.get('top1_prob', row.get('weight_1', 1.0) or 1.0))
                    entropy_norm = float(row.get('entropy_norm', 0.0) or 0.0)
                    yaw_vals = []
                    weight_vals = []
                    for k_idx in range(1, int(self._l2_topk_k) + 1):
                        yaw_key = 'yaw_rad_{}'.format(k_idx)
                        yaw_deg_key = 'yaw_deg_{}'.format(k_idx)
                        weight_key = 'weight_{}'.format(k_idx)
                        if yaw_key in row and row[yaw_key] != '':
                            yaw_rad = float(row[yaw_key])
                        elif yaw_deg_key in row and row[yaw_deg_key] != '':
                            yaw_rad = float(np.deg2rad(float(row[yaw_deg_key])))
                        elif k_idx == 1:
                            yaw_rad = float(expected_yaw_rad)
                        else:
                            continue
                        if weight_key in row and row[weight_key] != '':
                            weight = float(row[weight_key])
                        elif k_idx == 1:
                            weight = 1.0
                        else:
                            weight = 0.0
                        yaw_vals.append(float(self._wrap_angle_rad(yaw_rad)))
                        weight_vals.append(max(float(weight), 0.0))
                    max_k = max(max_k, len(yaw_vals))
                    rows.append((start_frame, duration_frames, expected_yaw_rad, top1_prob, entropy_norm, yaw_vals, weight_vals))
                    max_frame = max(max_frame, start_frame + max(duration_frames, 1))

            if nb_label_frames is None:
                nb_label_frames = max_frame
            nb_label_frames = max(0, int(nb_label_frames))
            topk_dim = max(1, min(int(self._l2_topk_k), int(max_k) if max_k > 0 else 1))
            expected_yaw = np.zeros((nb_label_frames,), dtype=np.float32)
            top1_prob = np.zeros((nb_label_frames,), dtype=np.float32)
            entropy_norm = np.ones((nb_label_frames,), dtype=np.float32)
            yaw_topk = np.zeros((nb_label_frames, topk_dim), dtype=np.float32)
            weight_topk = np.zeros((nb_label_frames, topk_dim), dtype=np.float32)
            prev_expected = 0.0
            prev_yaw_vals = [0.0] * topk_dim
            prev_weight_vals = [1.0] + [0.0] * (topk_dim - 1)
            prev_end = 0
            for start_frame, duration_frames, expected_yaw_rad, row_top1_prob, row_entropy, yaw_vals, weight_vals in sorted(rows, key=lambda x: x[0]):
                start_frame = max(0, min(int(start_frame), nb_label_frames))
                end_frame = max(start_frame, min(start_frame + max(int(duration_frames), 1), nb_label_frames))
                if prev_end < start_frame:
                    expected_yaw[prev_end:start_frame] = prev_expected
                    top1_prob[prev_end:start_frame] = top1_prob[prev_end - 1] if prev_end > 0 else 0.0
                    entropy_norm[prev_end:start_frame] = entropy_norm[prev_end - 1] if prev_end > 0 else 1.0
                    yaw_topk[prev_end:start_frame, :] = np.asarray(prev_yaw_vals, dtype=np.float32)
                    weight_topk[prev_end:start_frame, :] = np.asarray(prev_weight_vals, dtype=np.float32)
                padded_yaws = list(yaw_vals[:topk_dim])
                padded_weights = list(weight_vals[:topk_dim])
                while len(padded_yaws) < topk_dim:
                    padded_yaws.append(float(expected_yaw_rad))
                    padded_weights.append(0.0 if len(padded_yaws) > 1 else 1.0)
                weights_np = np.asarray(padded_weights, dtype=np.float32)
                weight_sum = float(weights_np.sum())
                if weight_sum <= self._eps:
                    weights_np[0] = 1.0
                    weight_sum = 1.0
                weights_np = weights_np / weight_sum
                expected_yaw[start_frame:end_frame] = float(self._wrap_angle_rad(expected_yaw_rad))
                top1_prob[start_frame:end_frame] = float(np.clip(row_top1_prob, 0.0, 1.0))
                entropy_norm[start_frame:end_frame] = float(np.clip(row_entropy, 0.0, 1.0))
                yaw_topk[start_frame:end_frame, :] = np.asarray(padded_yaws, dtype=np.float32)
                weight_topk[start_frame:end_frame, :] = weights_np
                prev_expected = float(self._wrap_angle_rad(expected_yaw_rad))
                prev_yaw_vals = padded_yaws
                prev_weight_vals = weights_np.tolist()
                prev_end = end_frame
            if prev_end < nb_label_frames:
                expected_yaw[prev_end:] = prev_expected
                top1_prob[prev_end:] = top1_prob[prev_end - 1] if prev_end > 0 else 0.0
                entropy_norm[prev_end:] = entropy_norm[prev_end - 1] if prev_end > 0 else 1.0
                yaw_topk[prev_end:, :] = np.asarray(prev_yaw_vals, dtype=np.float32)
                weight_topk[prev_end:, :] = np.asarray(prev_weight_vals, dtype=np.float32)
            cached = {
                'expected_yaw_rad': expected_yaw,
                'top1_prob': top1_prob,
                'entropy_norm': entropy_norm,
                'yaw_topk_rad': yaw_topk,
                'weight_topk': weight_topk,
            }
            self._external_topk_yaw_cache[file_id] = cached

        if nb_label_frames is None:
            return cached
        return self._match_external_topk_frame_count(cached, nb_label_frames)

    def _get_active_yaw_label(self, file_id, nb_label_frames=None):
        if self._l2_mode == 'foa_oracle_yaw':
            return self._compute_oracle_yaw_label(file_id, nb_label_frames)
        if self._l2_mode == 'foa_external_yaw':
            return self._load_external_yaw_label(file_id, nb_label_frames)
        return np.zeros((0,), dtype=np.float32)

    def _compute_oracle_yaw_label(self, file_id, nb_label_frames=None):
        cached = self._oracle_yaw_label_cache.get(file_id)
        if cached is not None and (nb_label_frames is None or len(cached) == int(nb_label_frames)):
            return cached

        desc_file = self._load_gt_desc_cartesian_for_file(file_id)
        if nb_label_frames is None:
            nb_label_frames = (max(desc_file.keys()) + 1) if len(desc_file) else 0
        nb_label_frames = max(0, int(nb_label_frames))

        yaw_label = np.zeros((nb_label_frames,), dtype=np.float32)
        if nb_label_frames == 0:
            self._oracle_yaw_label_cache[file_id] = yaw_label
            return yaw_label

        if self._oracle_mode == 'realistic':
            current_yaw = 0.0
            target_yaw = 0.0
            max_delta = np.deg2rad(
                self._oracle_slew_deg_per_sec * (self._oracle_update_frames * self._label_hop_len_s)
            )
            for frame_idx in range(nb_label_frames):
                if frame_idx % self._oracle_update_frames == 0:
                    mean_dir = self._compute_mean_dir_from_events(desc_file.get(frame_idx, []))
                    if mean_dir is not None:
                        target_yaw = -np.arctan2(mean_dir[1], mean_dir[0])
                    delta = self._wrap_angle_rad(target_yaw - current_yaw)
                    delta = np.clip(delta, -max_delta, max_delta)
                    current_yaw = self._wrap_angle_rad(current_yaw + delta)
                yaw_label[frame_idx] = current_yaw
        else:
            current_yaw = 0.0
            for frame_idx in range(nb_label_frames):
                mean_dir = self._compute_mean_dir_from_events(desc_file.get(frame_idx, []))
                if mean_dir is not None:
                    current_yaw = self._wrap_angle_rad(-np.arctan2(mean_dir[1], mean_dir[0]))
                yaw_label[frame_idx] = current_yaw

        self._oracle_yaw_label_cache[file_id] = yaw_label
        self._export_oracle_teacher_actions(file_id, yaw_label)

        if not self._oracle_debug_printed:
            self._oracle_rotation_unit_test()
            yaw_deg = np.rad2deg(yaw_label)
            first_five = np.round(yaw_deg[:5], 2).tolist()
            mean_abs_yaw = float(np.mean(np.abs(yaw_deg)))
            print('[{}] {} yaw(first5 deg): {}, mean_abs_yaw(deg): {:.2f}'.format(
                self._get_foa_oracle_task_tag(),
                file_id, first_five, mean_abs_yaw
            ))
            self._oracle_debug_printed = True

        return yaw_label

    def _upsample_yaw_label_to_feat(self, yaw_label, nb_feat_frames):
        nb_feat_frames = max(0, int(nb_feat_frames))
        if nb_feat_frames == 0:
            return np.zeros((0,), dtype=np.float32)
        if yaw_label is None or len(yaw_label) == 0:
            return np.zeros((nb_feat_frames,), dtype=np.float32)

        feat_times = np.arange(nb_feat_frames, dtype=np.float64) * self._hop_len_s
        label_indices = np.floor(feat_times / self._label_hop_len_s).astype(np.int64)
        label_indices = np.clip(label_indices, 0, len(yaw_label) - 1)
        return yaw_label[label_indices].astype(np.float32, copy=False)

    def _upsample_label_matrix_to_feat(self, label_mat, nb_feat_frames):
        nb_feat_frames = max(0, int(nb_feat_frames))
        if nb_feat_frames == 0:
            return np.zeros((0,) + tuple(np.asarray(label_mat).shape[1:]), dtype=np.float32)
        arr = np.asarray(label_mat, dtype=np.float32)
        if arr.shape[0] == 0:
            return np.zeros((nb_feat_frames,) + tuple(arr.shape[1:]), dtype=np.float32)
        feat_times = np.arange(nb_feat_frames, dtype=np.float64) * self._hop_len_s
        label_indices = np.floor(feat_times / self._label_hop_len_s).astype(np.int64)
        label_indices = np.clip(label_indices, 0, arr.shape[0] - 1)
        return arr[label_indices].astype(np.float32, copy=False)

    def _rotate_xyz_by_yaw(self, xyz, yaw):
        if xyz.shape[-1] != 3:
            return xyz

        x = xyz[..., 0]
        y = xyz[..., 1]
        z = xyz[..., 2]

        if np.ndim(yaw) == 0:
            cos_y = np.cos(float(yaw))
            sin_y = np.sin(float(yaw))
        else:
            yaw = np.asarray(yaw, dtype=np.float32).reshape((-1,))
            if xyz.shape[0] != yaw.shape[0]:
                raise ValueError('yaw 길이({})와 xyz 시간축({})이 다릅니다.'.format(yaw.shape[0], xyz.shape[0]))
            reshape_shape = (yaw.shape[0],) + (1,) * (xyz.ndim - 2)
            cos_y = np.cos(yaw).reshape(reshape_shape)
            sin_y = np.sin(yaw).reshape(reshape_shape)

        x_rot = cos_y * x - sin_y * y
        y_rot = sin_y * x + cos_y * y
        return np.stack((x_rot, y_rot, z), axis=-1)

    def _apply_foa_oracle_yaw(self, linear_spectra, file_id, nb_feat_frames, nb_label_frames):
        if linear_spectra.shape[-1] < 4:
            return linear_spectra

        yaw_label = self._get_active_yaw_label(file_id, nb_label_frames)
        yaw_feat = self._upsample_yaw_label_to_feat(yaw_label, nb_feat_frames)
        self._oracle_yaw_feat_cache[file_id] = yaw_feat

        W_keep = linear_spectra[:, :, 0:1]
        xyz = linear_spectra[:, :, 1:4]
        xyz_rot = self._rotate_xyz_by_yaw(xyz, yaw_feat)
        return np.concatenate((W_keep, xyz_rot), axis=-1)

    def _apply_foa_external_topk_yaw(self, linear_spectra, file_id, nb_feat_frames, nb_label_frames):
        if linear_spectra.shape[-1] < 4:
            return linear_spectra

        schedule = self._load_external_topk_schedule(file_id, nb_label_frames)
        yaw_topk_feat = self._upsample_label_matrix_to_feat(schedule['yaw_topk_rad'], nb_feat_frames)
        weight_topk_feat = self._upsample_label_matrix_to_feat(schedule['weight_topk'], nb_feat_frames)
        top1_prob_feat = self._upsample_yaw_label_to_feat(schedule['top1_prob'], nb_feat_frames)
        entropy_feat = self._upsample_yaw_label_to_feat(schedule['entropy_norm'], nb_feat_frames)

        weights = np.asarray(weight_topk_feat, dtype=np.float32)
        if float(self._l2_topk_weight_power) != 1.0:
            weights = np.power(np.clip(weights, 0.0, None), float(self._l2_topk_weight_power)).astype(np.float32, copy=False)
        weight_sum = np.clip(weights.sum(axis=1, keepdims=True), self._eps, None)
        weights = weights / weight_sum

        W_keep = linear_spectra[:, :, 0:1]
        xyz = linear_spectra[:, :, 1:4]
        xyz_mix = np.zeros_like(xyz)
        for topk_idx in range(weights.shape[1]):
            cur_weight = weights[:, topk_idx].reshape((-1, 1, 1))
            cur_yaw = yaw_topk_feat[:, topk_idx]
            xyz_mix += cur_weight * self._rotate_xyz_by_yaw(xyz, cur_yaw)

        floor = float(np.clip(self._l2_topk_confidence_floor, 0.0, 0.999))
        conf_prob = np.clip((top1_prob_feat - floor) / max(1.0 - floor, self._eps), 0.0, 1.0)
        conf_entropy = np.clip(1.0 - entropy_feat, 0.0, 1.0)
        confidence = conf_prob * (0.5 + 0.5 * conf_entropy)
        alpha = float(np.clip(self._l2_topk_blend_alpha, 0.0, 1.0)) * confidence
        alpha = alpha.reshape((-1, 1, 1))
        xyz_out = (1.0 - alpha) * xyz + alpha * xyz_mix
        return np.concatenate((W_keep, xyz_out), axis=-1)

    def _rotate_desc_cartesian_with_yaw(self, desc_file, yaw_label, nb_label_frames):
        rotated_desc = {}
        if nb_label_frames <= 0:
            return rotated_desc

        for frame_idx, active_event_list in desc_file.items():
            if frame_idx >= nb_label_frames:
                continue
            yaw = yaw_label[frame_idx] if frame_idx < len(yaw_label) else yaw_label[-1]
            rotated_events = []
            for active_event in active_event_list:
                if len(active_event) < 5:
                    continue
                rotated_event = list(active_event)
                vec = np.array([[rotated_event[2], rotated_event[3], rotated_event[4]]], dtype=np.float32)
                vec_rot = self._rotate_xyz_by_yaw(vec, yaw)[0]
                rotated_event[2] = float(vec_rot[0])
                rotated_event[3] = float(vec_rot[1])
                rotated_event[4] = float(vec_rot[2])
                rotated_events.append(rotated_event)
            if rotated_events:
                rotated_desc[frame_idx] = rotated_events
        return rotated_desc

    def _rotate_label_tensor_xyz(self, label_mat, yaw_label):
        if label_mat is None or len(yaw_label) == 0:
            return label_mat
        rotated = np.array(label_mat, copy=True)

        if rotated.ndim == 4 and rotated.shape[2] >= 4:
            nb_frames = min(rotated.shape[0], len(yaw_label))
            for frame_idx in range(nb_frames):
                yaw = yaw_label[frame_idx]
                cos_y = np.cos(yaw)
                sin_y = np.sin(yaw)
                x_val = rotated[frame_idx, :, 1, :].copy()
                y_val = rotated[frame_idx, :, 2, :].copy()
                rotated[frame_idx, :, 1, :] = cos_y * x_val - sin_y * y_val
                rotated[frame_idx, :, 2, :] = sin_y * x_val + cos_y * y_val
            return rotated

        if rotated.ndim == 2 and rotated.shape[1] >= (4 * self._nb_unique_classes):
            nb_frames = min(rotated.shape[0], len(yaw_label))
            x_start = self._nb_unique_classes
            y_start = 2 * self._nb_unique_classes
            z_start = 3 * self._nb_unique_classes
            for frame_idx in range(nb_frames):
                yaw = yaw_label[frame_idx]
                cos_y = np.cos(yaw)
                sin_y = np.sin(yaw)
                x_val = rotated[frame_idx, x_start:y_start].copy()
                y_val = rotated[frame_idx, y_start:z_start].copy()
                rotated[frame_idx, x_start:y_start] = cos_y * x_val - sin_y * y_val
                rotated[frame_idx, y_start:z_start] = sin_y * x_val + cos_y * y_val
            return rotated

        return rotated

    def _oracle_rotation_unit_test(self):
        test_vec = np.array([[0.37, -0.41, 0.21]], dtype=np.float32)
        test_yaw = np.deg2rad(33.0)
        rotated = self._rotate_xyz_by_yaw(test_vec, test_yaw)
        recovered = self._rotate_xyz_by_yaw(rotated, -test_yaw)
        err = float(np.linalg.norm(test_vec - recovered))
        print('[{}] oracle rotation unit-test err={:.6e}'.format(self._get_foa_oracle_task_tag(), err))

    def _inverse_rotate_output_dict(self, output_dict, yaw_label):
        if yaw_label is None or len(yaw_label) == 0:
            return output_dict

        rotated_output = {}
        max_idx = len(yaw_label) - 1
        for frame_idx, values in output_dict.items():
            frame_idx_int = int(frame_idx)
            yaw = yaw_label[min(max(frame_idx_int, 0), max_idx)]
            inv_yaw = -yaw
            rotated_values = []
            for value in values:
                if len(value) < 4:
                    rotated_values.append(value)
                    continue
                vec = np.array([[float(value[1]), float(value[2]), float(value[3])]], dtype=np.float32)
                vec_rot = self._rotate_xyz_by_yaw(vec, inv_yaw)[0]
                if len(value) >= 5:
                    rotated_values.append([value[0], float(vec_rot[0]), float(vec_rot[1]), float(vec_rot[2]), value[4]])
                else:
                    rotated_values.append([value[0], float(vec_rot[0]), float(vec_rot[1]), float(vec_rot[2])])
            rotated_output[frame_idx_int] = rotated_values

        return rotated_output

    def _get_beam_pattern_ab(self, pattern):
        pattern = str(pattern).strip().lower()
        if pattern == 'omni':
            return 1.0, 0.0
        if pattern == 'cardioid':
            return 0.5, 0.5
        if pattern == 'narrow':
            # hypercardioid
            return 0.25, 0.75
        print('[Task62] 경고: 알 수 없는 beam pattern={}, 해당 패턴은 건너뜁니다.'.format(pattern))
        return None

    def _build_beam_candidates(self):
        beam_candidates = []
        candidate_id = 0
        for pattern in self._beam_patterns:
            ab_pair = self._get_beam_pattern_ab(pattern)
            if ab_pair is None:
                continue
            a_val, b_val = ab_pair
            for azimuth_deg in self._beam_azimuths_deg:
                azimuth_deg = float(azimuth_deg)
                azimuth_rad = np.deg2rad(azimuth_deg)
                beam_candidates.append({
                    'id': candidate_id,
                    'pattern': str(pattern).strip().lower(),
                    'azimuth_deg': azimuth_deg,
                    'a': float(a_val),
                    'b': float(b_val),
                    'ux': float(np.cos(azimuth_rad)),
                    'uy': float(np.sin(azimuth_rad)),
                    'uz': 0.0,
                })
                candidate_id += 1

        if not beam_candidates:
            # 안전장치: 후보가 비어도 task62가 바로 깨지지 않도록 기본 후보 1개를 생성한다.
            beam_candidates.append({
                'id': 0,
                'pattern': 'cardioid',
                'azimuth_deg': 0.0,
                'a': 0.5,
                'b': 0.5,
                'ux': 1.0,
                'uy': 0.0,
                'uz': 0.0,
            })
        return beam_candidates

    def _get_default_beam_index(self):
        if not self._beam_candidates:
            self._beam_candidates = self._build_beam_candidates()
        for beam_idx, beam_info in enumerate(self._beam_candidates):
            if beam_info['pattern'] == 'cardioid' and abs(float(beam_info['azimuth_deg'])) < 1e-6:
                return int(beam_idx)
        return 0

    def _compute_beambank_oracle_label(self, file_id, nb_label_frames=None):
        cached = self._beam_oracle_label_cache.get(file_id)
        if cached is not None and (nb_label_frames is None or len(cached) == int(nb_label_frames)):
            return cached

        if not self._beam_candidates:
            self._beam_candidates = self._build_beam_candidates()

        desc_file = self._load_gt_desc_cartesian_for_file(file_id)
        if nb_label_frames is None:
            nb_label_frames = (max(desc_file.keys()) + 1) if len(desc_file) else 0
        nb_label_frames = max(0, int(nb_label_frames))

        default_beam_idx = self._get_default_beam_index()
        beam_label = np.full((nb_label_frames,), default_beam_idx, dtype=np.int64)
        if nb_label_frames == 0:
            self._beam_oracle_label_cache[file_id] = beam_label
            return beam_label

        current_beam_idx = default_beam_idx
        update_len = max(1, self._beam_update_frames)
        nb_candidates = len(self._beam_candidates)
        ux_arr = np.array([candidate['ux'] for candidate in self._beam_candidates], dtype=np.float32)
        uy_arr = np.array([candidate['uy'] for candidate in self._beam_candidates], dtype=np.float32)

        for seg_start in range(0, nb_label_frames, update_len):
            seg_end = min(seg_start + update_len, nb_label_frames)
            score_arr = np.zeros((nb_candidates,), dtype=np.float32)
            active_found = False

            for frame_idx in range(seg_start, seg_end):
                active_event_list = desc_file.get(frame_idx, [])
                for active_event in active_event_list:
                    if len(active_event) < 4:
                        continue
                    x_val = float(active_event[2])
                    y_val = float(active_event[3])
                    norm_xy = np.sqrt(x_val * x_val + y_val * y_val)
                    if norm_xy < self._eps:
                        continue

                    active_found = True
                    vx = x_val / (norm_xy + self._eps)
                    vy = y_val / (norm_xy + self._eps)
                    cos_sim = vx * ux_arr + vy * uy_arr
                    score_arr += np.maximum(0.0, cos_sim)

            if active_found:
                current_beam_idx = int(np.argmax(score_arr))
            beam_label[seg_start:seg_end] = current_beam_idx

        self._beam_oracle_label_cache[file_id] = beam_label

        if not self._beam_debug_printed:
            first_seg_beams = beam_label[::update_len][:10].astype(np.int64).tolist()
            beam_hist = np.bincount(beam_label, minlength=nb_candidates)
            beam_hist_info = {}
            for beam_idx, count_val in enumerate(beam_hist):
                if int(count_val) <= 0:
                    continue
                beam_info = self._beam_candidates[beam_idx]
                beam_key = '{}@{}deg'.format(beam_info['pattern'], int(round(beam_info['azimuth_deg'])))
                beam_hist_info[beam_key] = int(count_val)
            print('[Task62] {} beam(first10 segments): {}'.format(file_id, first_seg_beams))
            print('[Task62] beam usage histogram: {}'.format(beam_hist_info))
            self._beam_debug_printed = True

        return beam_label

    def _upsample_beam_label_to_feat(self, beam_label, nb_feat_frames):
        nb_feat_frames = max(0, int(nb_feat_frames))
        if nb_feat_frames == 0:
            return np.zeros((0,), dtype=np.int64)
        if beam_label is None or len(beam_label) == 0:
            return np.zeros((nb_feat_frames,), dtype=np.int64)

        feat_times = np.arange(nb_feat_frames, dtype=np.float64) * self._hop_len_s
        label_indices = np.floor(feat_times / self._label_hop_len_s).astype(np.int64)
        label_indices = np.clip(label_indices, 0, len(beam_label) - 1)
        return beam_label[label_indices].astype(np.int64, copy=False)

    def _compute_selected_beam_energy(self, linear_spectra, beam_feat_idx):
        if linear_spectra.shape[-1] < 4:
            return np.ones(linear_spectra.shape[:2], dtype=np.float32)

        if not self._beam_candidates:
            self._beam_candidates = self._build_beam_candidates()

        nb_frames = linear_spectra.shape[0]
        beam_feat_idx = np.asarray(beam_feat_idx, dtype=np.int64).reshape((-1,))
        if beam_feat_idx.shape[0] != nb_frames:
            raise ValueError('beam index 길이({})와 feature frame({})가 다릅니다.'.format(
                beam_feat_idx.shape[0], nb_frames
            ))

        max_beam_idx = len(self._beam_candidates) - 1
        beam_feat_idx = np.clip(beam_feat_idx, 0, max_beam_idx)

        a_arr = np.array([beam['a'] for beam in self._beam_candidates], dtype=np.float32)
        b_arr = np.array([beam['b'] for beam in self._beam_candidates], dtype=np.float32)
        ux_arr = np.array([beam['ux'] for beam in self._beam_candidates], dtype=np.float32)
        uy_arr = np.array([beam['uy'] for beam in self._beam_candidates], dtype=np.float32)
        uz_arr = np.array([beam['uz'] for beam in self._beam_candidates], dtype=np.float32)

        a_val = a_arr[beam_feat_idx][:, np.newaxis]
        b_val = b_arr[beam_feat_idx][:, np.newaxis]
        ux_val = ux_arr[beam_feat_idx][:, np.newaxis]
        uy_val = uy_arr[beam_feat_idx][:, np.newaxis]
        uz_val = uz_arr[beam_feat_idx][:, np.newaxis]

        w_ch = linear_spectra[:, :, 0]
        x_ch = linear_spectra[:, :, 1]
        y_ch = linear_spectra[:, :, 2]
        z_ch = linear_spectra[:, :, 3]

        beam_dir = ux_val * x_ch + uy_val * y_ch + uz_val * z_ch
        beam_signal = a_val * w_ch + b_val * beam_dir
        return np.abs(beam_signal) ** 2

    def _apply_foa_beambank_oracle_iv_residual(self, linear_spectra, file_id):
        if linear_spectra.shape[-1] < 4:
            return self._get_foa_intensity_vectors(linear_spectra)

        nb_feat_frames = linear_spectra.shape[0]
        if file_id in self._filewise_frames:
            nb_label_frames = int(self._filewise_frames[file_id][1])
        else:
            nb_label_frames = int(np.ceil(nb_feat_frames * self._hop_len_s / self._label_hop_len_s))

        beam_label = self._compute_beambank_oracle_label(file_id, nb_label_frames)
        beam_feat_idx = self._upsample_beam_label_to_feat(beam_label, nb_feat_frames)
        self._beam_oracle_feat_cache[file_id] = beam_feat_idx

        foa_iv_raw = self._get_foa_intensity_vectors(linear_spectra)
        beam_energy = self._compute_selected_beam_energy(linear_spectra, beam_feat_idx)
        beam_saliency = beam_energy / (np.max(beam_energy, axis=1, keepdims=True) + self._eps)
        beam_saliency = np.clip(beam_saliency, 0.0, 1.0)

        # beam 기반 강조는 XY/ Z 공간 채널에만 제한적으로 적용해 과증폭을 막는다.
        beam_gain = 0.5 + 0.5 * beam_saliency
        spect_beam = linear_spectra.copy()
        spect_beam[:, :, 1:4] = spect_beam[:, :, 1:4] * beam_gain[:, :, np.newaxis]
        foa_iv_beam = self._get_foa_intensity_vectors(spect_beam)

        alpha = np.clip(self._beam_alpha, 0.0, 1.0)
        foa_iv = foa_iv_raw + alpha * (foa_iv_beam - foa_iv_raw)
        return foa_iv

    @staticmethod
    def _beam_pattern_narrowness(pattern):
        pattern = str(pattern).strip().lower()
        if pattern == 'omni':
            return 0.0
        if pattern == 'cardioid':
            return 0.5
        if pattern == 'narrow':
            return 1.0
        return 0.5

    def _compute_beam_surrogate_stats(self, beam_idx, unit_xy_vectors):
        beam_info = self._beam_candidates[int(beam_idx)]
        u_vec = np.array([beam_info['ux'], beam_info['uy']], dtype=np.float32)
        cos_sim = np.matmul(unit_xy_vectors, u_vec)
        cos_pos = np.maximum(0.0, cos_sim)
        coverage_mean = float(np.mean(cos_pos)) if cos_pos.size else 0.0
        coverage_min = float(np.min(cos_pos)) if cos_pos.size else 0.0

        spread = 1.0 - float(np.linalg.norm(np.mean(unit_xy_vectors, axis=0)))
        spread = float(np.clip(spread, 0.0, 1.0))

        narrowness = self._beam_pattern_narrowness(beam_info['pattern'])
        narrow_penalty = float(narrowness * spread)
        alpha_target = float(np.clip(coverage_mean * (1.0 - 0.5 * spread), 0.0, 1.0))

        utility = (
            self._beam_oracle_cov_weight * coverage_mean
            + self._beam_oracle_multi_weight * coverage_min
            - self._beam_oracle_narrow_penalty_weight * narrow_penalty
        )
        return {
            'coverage_mean': coverage_mean,
            'coverage_min': coverage_min,
            'spread': spread,
            'narrow_penalty': narrow_penalty,
            'alpha_target': alpha_target,
            'utility': float(utility),
        }

    def _compute_surrogate_action_loss(self, beam_idx, alpha, beam_stats, prev_action):
        loss_val = (
            self._beam_oracle_cov_weight * (1.0 - beam_stats['coverage_mean'])
            + self._beam_oracle_multi_weight * (1.0 - beam_stats['coverage_min'])
            + self._beam_oracle_narrow_penalty_weight * beam_stats['narrow_penalty']
            + self._beam_oracle_alpha_target_weight * abs(float(alpha) - beam_stats['alpha_target'])
        )

        if prev_action is not None:
            prev_beam_idx, prev_alpha = prev_action
            beam_change = 1.0 if int(beam_idx) != int(prev_beam_idx) else 0.0
            alpha_change = abs(float(alpha) - float(prev_alpha))
            switch_cost = beam_change + alpha_change
            loss_val += self._beam_switch_penalty_weight * switch_cost
        return float(loss_val)

    def _select_top2_beams(self, beam_scores, best_beam_idx):
        beam_scores = np.asarray(beam_scores, dtype=np.float32).reshape((-1,))
        if beam_scores.size == 0:
            return int(best_beam_idx), int(best_beam_idx), 1.0, 0.0

        sorted_idx = np.argsort(beam_scores)[::-1]
        top1_idx = int(best_beam_idx)
        if top1_idx < 0 or top1_idx >= beam_scores.size:
            top1_idx = int(sorted_idx[0])
        top1_score = float(beam_scores[top1_idx])

        top2_idx = int(top1_idx)
        top2_score = float('-inf')
        for cand in sorted_idx:
            cand = int(cand)
            if cand == top1_idx:
                continue
            top2_idx = cand
            top2_score = float(beam_scores[cand])
            break

        use_top2 = (
            np.isfinite(top2_score)
            and (top2_score >= float(self._beam_oracle_top2_min_score))
            and ((top1_score - top2_score) <= float(self._beam_oracle_top2_max_gap))
        )
        if not use_top2:
            return top1_idx, top1_idx, 1.0, 0.0

        pair_scores = np.array([top1_score, top2_score], dtype=np.float32)
        pair_scores = pair_scores - np.max(pair_scores)
        pair_weights = np.exp(pair_scores)
        pair_weights = pair_weights / (np.sum(pair_weights) + self._eps)
        return top1_idx, top2_idx, float(pair_weights[0]), float(pair_weights[1])

    def _compute_beambank_model_oracle_label(self, file_id, nb_label_frames=None):
        cached = self._beam_model_oracle_label_cache.get(file_id)
        if cached is not None:
            if nb_label_frames is None:
                return cached
            if len(cached['beam1']) == int(nb_label_frames):
                return cached

        if not self._beam_candidates:
            self._beam_candidates = self._build_beam_candidates()

        desc_file = self._load_gt_desc_cartesian_for_file(file_id)
        if nb_label_frames is None:
            nb_label_frames = (max(desc_file.keys()) + 1) if len(desc_file) else 0
        nb_label_frames = max(0, int(nb_label_frames))

        default_beam_idx = self._get_default_beam_index()
        default_alpha = float(self._beam_alpha_set[min(len(self._beam_alpha_set) - 1, 1 if len(self._beam_alpha_set) > 1 else 0)])

        beam1_label = np.full((nb_label_frames,), default_beam_idx, dtype=np.int64)
        beam2_label = np.full((nb_label_frames,), default_beam_idx, dtype=np.int64)
        w1_label = np.ones((nb_label_frames,), dtype=np.float32)
        w2_label = np.zeros((nb_label_frames,), dtype=np.float32)
        alpha_label = np.full((nb_label_frames,), default_alpha, dtype=np.float32)

        if nb_label_frames == 0:
            action_dict = {
                'beam1': beam1_label,
                'beam2': beam2_label,
                'w1': w1_label,
                'w2': w2_label,
                'alpha': alpha_label,
            }
            self._beam_model_oracle_label_cache[file_id] = action_dict
            return action_dict

        prev_action = (default_beam_idx, default_alpha)
        update_len = max(1, self._beam_update_frames)
        nb_candidates = len(self._beam_candidates)

        for seg_start in range(0, nb_label_frames, update_len):
            seg_end = min(seg_start + update_len, nb_label_frames)
            unit_xy_vectors = []
            for frame_idx in range(seg_start, seg_end):
                active_event_list = desc_file.get(frame_idx, [])
                for active_event in active_event_list:
                    if len(active_event) < 4:
                        continue
                    x_val = float(active_event[2])
                    y_val = float(active_event[3])
                    norm_xy = np.sqrt(x_val * x_val + y_val * y_val)
                    if norm_xy < self._eps:
                        continue
                    unit_xy_vectors.append([x_val / (norm_xy + self._eps), y_val / (norm_xy + self._eps)])

            if len(unit_xy_vectors) == 0:
                best_beam_idx, best_alpha = prev_action
                beam1_idx, beam2_idx, beam1_w, beam2_w = best_beam_idx, best_beam_idx, 1.0, 0.0
            else:
                unit_xy_vectors = np.asarray(unit_xy_vectors, dtype=np.float32)
                beam_scores = np.zeros((nb_candidates,), dtype=np.float32)
                best_action = prev_action
                best_loss = float('inf')

                for beam_idx in range(nb_candidates):
                    beam_stats = self._compute_beam_surrogate_stats(beam_idx, unit_xy_vectors)
                    beam_scores[beam_idx] = beam_stats['utility']
                    for alpha in self._beam_alpha_set:
                        loss_val = self._compute_surrogate_action_loss(beam_idx, alpha, beam_stats, prev_action)
                        if loss_val < best_loss:
                            best_loss = loss_val
                            best_action = (int(beam_idx), float(alpha))

                best_beam_idx, best_alpha = best_action
                beam1_idx, beam2_idx, beam1_w, beam2_w = self._select_top2_beams(beam_scores, best_beam_idx)
                prev_action = best_action

            beam1_label[seg_start:seg_end] = int(beam1_idx)
            beam2_label[seg_start:seg_end] = int(beam2_idx)
            w1_label[seg_start:seg_end] = float(beam1_w)
            w2_label[seg_start:seg_end] = float(beam2_w)
            alpha_label[seg_start:seg_end] = float(best_alpha)

        action_dict = {
            'beam1': beam1_label,
            'beam2': beam2_label,
            'w1': w1_label,
            'w2': w2_label,
            'alpha': alpha_label,
        }
        self._beam_model_oracle_label_cache[file_id] = action_dict

        if not self._beam_debug_printed:
            seg_idx = np.arange(0, nb_label_frames, update_len, dtype=np.int64)[:10]
            preview = []
            for idx_val in seg_idx:
                preview.append((
                    int(beam1_label[idx_val]),
                    int(beam2_label[idx_val]),
                    round(float(alpha_label[idx_val]), 2),
                    round(float(w1_label[idx_val]), 2),
                    round(float(w2_label[idx_val]), 2),
                ))
            beam_hist = np.bincount(beam1_label, minlength=nb_candidates)
            beam_hist_info = {}
            for beam_idx, count_val in enumerate(beam_hist):
                if int(count_val) <= 0:
                    continue
                beam_info = self._beam_candidates[beam_idx]
                beam_key = '{}@{}deg'.format(beam_info['pattern'], int(round(beam_info['azimuth_deg'])))
                beam_hist_info[beam_key] = int(count_val)
            print('[Task62-v2] {} action(first10 segments): {}'.format(file_id, preview))
            print('[Task62-v2] top1 beam usage histogram: {}'.format(beam_hist_info))
            self._beam_debug_printed = True

        return action_dict

    def _upsample_float_label_to_feat(self, float_label, nb_feat_frames):
        nb_feat_frames = max(0, int(nb_feat_frames))
        if nb_feat_frames == 0:
            return np.zeros((0,), dtype=np.float32)
        if float_label is None or len(float_label) == 0:
            return np.zeros((nb_feat_frames,), dtype=np.float32)

        feat_times = np.arange(nb_feat_frames, dtype=np.float64) * self._hop_len_s
        label_indices = np.floor(feat_times / self._label_hop_len_s).astype(np.int64)
        label_indices = np.clip(label_indices, 0, len(float_label) - 1)
        return np.asarray(float_label, dtype=np.float32)[label_indices]

    def _apply_foa_beambank_model_oracle_iv_residual(self, linear_spectra, file_id):
        if linear_spectra.shape[-1] < 4:
            return self._get_foa_intensity_vectors(linear_spectra)

        nb_feat_frames = linear_spectra.shape[0]
        if file_id in self._filewise_frames:
            nb_label_frames = int(self._filewise_frames[file_id][1])
        else:
            nb_label_frames = int(np.ceil(nb_feat_frames * self._hop_len_s / self._label_hop_len_s))

        action_label = self._compute_beambank_model_oracle_label(file_id, nb_label_frames)
        beam1_feat_idx = self._upsample_beam_label_to_feat(action_label['beam1'], nb_feat_frames)
        beam2_feat_idx = self._upsample_beam_label_to_feat(action_label['beam2'], nb_feat_frames)
        w1_feat = self._upsample_float_label_to_feat(action_label['w1'], nb_feat_frames)
        w2_feat = self._upsample_float_label_to_feat(action_label['w2'], nb_feat_frames)
        alpha_feat = self._upsample_float_label_to_feat(action_label['alpha'], nb_feat_frames)
        self._beam_model_oracle_feat_cache[file_id] = {
            'beam1': beam1_feat_idx,
            'beam2': beam2_feat_idx,
            'w1': w1_feat,
            'w2': w2_feat,
            'alpha': alpha_feat,
        }

        foa_iv_raw = self._get_foa_intensity_vectors(linear_spectra)

        beam1_energy = self._compute_selected_beam_energy(linear_spectra, beam1_feat_idx)
        beam2_energy = self._compute_selected_beam_energy(linear_spectra, beam2_feat_idx)
        beam_energy = w1_feat[:, np.newaxis] * beam1_energy + w2_feat[:, np.newaxis] * beam2_energy
        beam_saliency = beam_energy / (np.max(beam_energy, axis=1, keepdims=True) + self._eps)
        beam_saliency = np.clip(beam_saliency, 0.0, 1.0)

        # 안전한 방향성 주입: mel은 유지하고 XYZ만 완만하게 조절한다.
        beam_gain = 0.5 + 0.5 * beam_saliency
        spect_beam = linear_spectra.copy()
        spect_beam[:, :, 1:4] = spect_beam[:, :, 1:4] * beam_gain[:, :, np.newaxis]
        foa_iv_beam = self._get_foa_intensity_vectors(spect_beam)

        alpha_feat = np.clip(alpha_feat, 0.0, 1.0)
        foa_iv = foa_iv_raw + alpha_feat[:, np.newaxis] * (foa_iv_beam - foa_iv_raw)
        return foa_iv

    def _get_mic_orientation_vectors(self):
        if self._mic_geometry_profile != 'starss23':
            print('[Task72-v1] 경고: mic_geometry_profile={}는 아직 미구현입니다. starss23 근사 기하를 사용합니다.'.format(
                self._mic_geometry_profile
            ))
        # STARSS23 4ch 마이크 배열에 대한 배포형 근사 기하(정규화된 tetrahedral 축)
        mic_dirs = np.array([
            [1.0, 1.0, 1.0],
            [1.0, -1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
        ], dtype=np.float32)
        mic_dirs = mic_dirs / (np.linalg.norm(mic_dirs, axis=1, keepdims=True) + self._eps)
        return mic_dirs

    def _get_mic_beam_channel_weights(self):
        if self._mic_beam_channel_weights is not None:
            return self._mic_beam_channel_weights
        if not self._beam_candidates:
            self._beam_candidates = self._build_beam_candidates()

        mic_dirs = self._get_mic_orientation_vectors()
        weight_bank = []
        for beam_info in self._beam_candidates:
            pattern = beam_info['pattern']
            if pattern == 'omni':
                weights = np.ones((mic_dirs.shape[0],), dtype=np.float32)
            else:
                steering = np.array([beam_info['ux'], beam_info['uy'], beam_info['uz']], dtype=np.float32)
                steering = steering / (np.linalg.norm(steering) + self._eps)
                cos_sim = np.clip(np.dot(mic_dirs, steering), -1.0, 1.0)
                weights = 0.5 * (1.0 + cos_sim)
                if pattern == 'narrow':
                    # v1에서는 단순화를 위해 좁은 빔만 제곱으로 sharpen한다.
                    weights = np.power(np.clip(weights, 0.0, 1.0), 2.0)
            weights = np.clip(weights, 0.0, None)
            if np.sum(weights) < self._eps:
                weights = np.ones((mic_dirs.shape[0],), dtype=np.float32)
            weights = weights / (np.sum(weights) + self._eps)
            weight_bank.append(weights.astype(np.float32))

        self._mic_beam_channel_weights = np.stack(weight_bank, axis=0)
        return self._mic_beam_channel_weights

    def _compute_selected_mic_beam_signal(self, linear_spectra, beam_feat_idx):
        if linear_spectra.shape[-1] < 4:
            return linear_spectra[:, :, 0]

        weight_bank = self._get_mic_beam_channel_weights()
        beam_feat_idx = np.asarray(beam_feat_idx, dtype=np.int64).reshape((-1,))
        nb_frames = linear_spectra.shape[0]
        if beam_feat_idx.shape[0] != nb_frames:
            raise ValueError('beam index 길이({})와 feature frame({})가 다릅니다.'.format(
                beam_feat_idx.shape[0], nb_frames
            ))
        beam_feat_idx = np.clip(beam_feat_idx, 0, weight_bank.shape[0] - 1)
        frame_weights = weight_bank[beam_feat_idx][:, np.newaxis, :]  # [T,1,C]
        return np.sum(linear_spectra[:, :, :4] * frame_weights, axis=-1)

    def _compute_mic_beam_candidate_frame_energy(self, linear_spectra):
        if linear_spectra.shape[-1] < 4:
            return np.zeros((1, linear_spectra.shape[0]), dtype=np.float32)

        weight_bank = self._get_mic_beam_channel_weights()
        nb_candidates = weight_bank.shape[0]
        nb_frames = linear_spectra.shape[0]
        frame_energy = np.zeros((nb_candidates, nb_frames), dtype=np.float32)
        for beam_idx in range(nb_candidates):
            beam_sig = np.sum(linear_spectra[:, :, :4] * weight_bank[beam_idx][np.newaxis, np.newaxis, :], axis=-1)
            frame_energy[beam_idx] = np.mean(np.abs(beam_sig) ** 2, axis=1)
        return frame_energy

    def _get_task72_selector_mode(self, file_id):
        if self._is_eval:
            return self._beam_selector_eval

        # split0 기준에서 fold3은 train, fold4는 val/test로 취급해 selector를 분기한다.
        fold_num = None
        if str(file_id).startswith('fold'):
            try:
                fold_token = str(file_id).split('_')[0]
                fold_num = int(fold_token.replace('fold', ''))
            except Exception:
                fold_num = None
        if fold_num is not None and fold_num >= 4:
            return self._beam_selector_eval
        return self._beam_selector_train

    def _pick_top2_beams_simple(self, score_arr, prev_top1, prev_top2, prev_w1, prev_w2):
        if score_arr is None or len(score_arr) == 0:
            return prev_top1, prev_top2, prev_w1, prev_w2

        score_arr = np.asarray(score_arr, dtype=np.float32).reshape((-1,))
        if np.max(score_arr) <= self._eps:
            return prev_top1, prev_top2, prev_w1, prev_w2

        sorted_idx = np.argsort(score_arr)[::-1]
        top1 = int(sorted_idx[0])
        top2 = int(sorted_idx[1]) if sorted_idx.shape[0] > 1 else int(top1)
        score1 = max(0.0, float(score_arr[top1]))
        score2 = max(0.0, float(score_arr[top2]))
        if score1 + score2 <= self._eps:
            return top1, top1, 1.0, 0.0
        w1 = score1 / (score1 + score2 + self._eps)
        w2 = score2 / (score1 + score2 + self._eps)
        return top1, top2, float(w1), float(w2)

    def _compute_mic_beambank_action_label(self, file_id, nb_label_frames, linear_spectra):
        selector_mode = self._get_task72_selector_mode(file_id)
        cache_key = '{}::{}'.format(selector_mode, file_id)
        cached = self._mic_beam_action_label_cache.get(cache_key)
        if cached is not None and len(cached['beam1']) == int(nb_label_frames):
            return cached

        if not self._beam_candidates:
            self._beam_candidates = self._build_beam_candidates()

        nb_label_frames = max(0, int(nb_label_frames))
        nb_candidates = len(self._beam_candidates)
        default_beam_idx = self._get_default_beam_index()

        beam1_label = np.full((nb_label_frames,), default_beam_idx, dtype=np.int64)
        beam2_label = np.full((nb_label_frames,), default_beam_idx, dtype=np.int64)
        w1_label = np.ones((nb_label_frames,), dtype=np.float32)
        w2_label = np.zeros((nb_label_frames,), dtype=np.float32)

        if nb_label_frames == 0:
            action_dict = {'beam1': beam1_label, 'beam2': beam2_label, 'w1': w1_label, 'w2': w2_label}
            self._mic_beam_action_label_cache[cache_key] = action_dict
            return action_dict

        prev_top1, prev_top2, prev_w1, prev_w2 = default_beam_idx, default_beam_idx, 1.0, 0.0
        update_len = max(1, self._beam_update_frames)
        use_gt_oracle = selector_mode == 'gt_oracle'
        desc_file = self._load_gt_desc_cartesian_for_file(file_id) if use_gt_oracle else {}

        candidate_frame_energy = None
        if not use_gt_oracle:
            candidate_frame_energy = self._compute_mic_beam_candidate_frame_energy(linear_spectra)
        feat_per_label = max(1, int(round(self._label_hop_len / float(self._hop_len))))

        for seg_start in range(0, nb_label_frames, update_len):
            seg_end = min(seg_start + update_len, nb_label_frames)
            score_arr = np.zeros((nb_candidates,), dtype=np.float32)

            if use_gt_oracle:
                active_count = 0
                for frame_idx in range(seg_start, seg_end):
                    for active_event in desc_file.get(frame_idx, []):
                        if len(active_event) < 4:
                            continue
                        x_val = float(active_event[2])
                        y_val = float(active_event[3])
                        norm_xy = np.sqrt(x_val * x_val + y_val * y_val)
                        if norm_xy < self._eps:
                            continue
                        active_count += 1
                        vx = x_val / (norm_xy + self._eps)
                        vy = y_val / (norm_xy + self._eps)
                        for beam_idx, beam_info in enumerate(self._beam_candidates):
                            score_arr[beam_idx] += max(0.0, vx * beam_info['ux'] + vy * beam_info['uy'])
                if active_count <= 0:
                    score_arr = None
            else:
                feat_start = min(seg_start * feat_per_label, linear_spectra.shape[0] - 1)
                feat_end = min(max(feat_start + 1, seg_end * feat_per_label), linear_spectra.shape[0])
                score_arr = np.mean(candidate_frame_energy[:, feat_start:feat_end], axis=1)

            if score_arr is not None and self._beam_switch_penalty_weight > 0.0:
                switch_penalty = np.ones_like(score_arr) * float(self._beam_switch_penalty_weight)
                switch_penalty[prev_top1] = 0.0
                score_arr = score_arr - switch_penalty

            top1, top2, w1, w2 = self._pick_top2_beams_simple(score_arr, prev_top1, prev_top2, prev_w1, prev_w2)
            beam1_label[seg_start:seg_end] = top1
            beam2_label[seg_start:seg_end] = top2
            w1_label[seg_start:seg_end] = w1
            w2_label[seg_start:seg_end] = w2
            prev_top1, prev_top2, prev_w1, prev_w2 = top1, top2, w1, w2

        action_dict = {'beam1': beam1_label, 'beam2': beam2_label, 'w1': w1_label, 'w2': w2_label}
        self._mic_beam_action_label_cache[cache_key] = action_dict

        if not self._mic_beam_debug_printed:
            seg_preview = np.arange(0, nb_label_frames, update_len, dtype=np.int64)[:10]
            preview = []
            for idx_val in seg_preview:
                preview.append((
                    int(beam1_label[idx_val]),
                    int(beam2_label[idx_val]),
                    round(float(w1_label[idx_val]), 2),
                    round(float(w2_label[idx_val]), 2),
                ))
            beam_hist = np.bincount(beam1_label, minlength=nb_candidates)
            beam_hist_info = {}
            for beam_idx, count_val in enumerate(beam_hist):
                if int(count_val) <= 0:
                    continue
                beam_info = self._beam_candidates[beam_idx]
                beam_key = '{}@{}deg'.format(beam_info['pattern'], int(round(beam_info['azimuth_deg'])))
                beam_hist_info[beam_key] = int(count_val)
            task_tag = self._get_mic_beam_task_tag()
            print('[{}] {} selector={} action(first10): {}'.format(task_tag, file_id, selector_mode, preview))
            print('[{}] top1 beam usage histogram: {}'.format(task_tag, beam_hist_info))
            self._mic_beam_debug_printed = True

        return action_dict

    def _beam_signal_to_salsa_spectral(self, beam_signal, nb_channels):
        beam_power = np.abs(beam_signal) ** 2
        beam_power = np.repeat(beam_power[:, :, np.newaxis], nb_channels, axis=2)
        for ch_cnt in range(beam_power.shape[-1]):
            beam_power[:, :, ch_cnt] = librosa.power_to_db(beam_power[:, :, ch_cnt], ref=1.0, amin=1e-10, top_db=None)
        beam_power = beam_power[:, self._lower_bin:self._cutoff_bin, :]
        return beam_power.transpose((0, 2, 1)).reshape((beam_power.shape[0], -1))

    def _get_salsalite_parts(self, linear_spectra):
        phase_vector = np.angle(linear_spectra[:, :, 1:] * np.conj(linear_spectra[:, :, 0, None]))
        phase_vector = phase_vector / (self._delta * self._freq_vector)
        phase_vector = phase_vector[:, self._lower_bin:self._cutoff_bin, :]
        phase_vector[:, self._upper_bin:, :] = 0
        phase_vector = phase_vector.transpose((0, 2, 1)).reshape((phase_vector.shape[0], -1))

        spectra_db = np.abs(linear_spectra) ** 2
        for ch_cnt in range(spectra_db.shape[-1]):
            spectra_db[:, :, ch_cnt] = librosa.power_to_db(spectra_db[:, :, ch_cnt], ref=1.0, amin=1e-10, top_db=None)
        spectra_db = spectra_db[:, self._lower_bin:self._cutoff_bin, :]
        spectral_feat = spectra_db.transpose((0, 2, 1)).reshape((spectra_db.shape[0], -1))
        return spectral_feat, phase_vector

    def _apply_mic_salsa_beambank_frontend(self, linear_spectra, file_id):
        spectral_raw, spatial_raw = self._get_salsalite_parts(linear_spectra)
        if linear_spectra.shape[-1] < 4:
            return np.concatenate((spectral_raw, spatial_raw), axis=-1)

        nb_feat_frames = linear_spectra.shape[0]
        if file_id in self._filewise_frames:
            nb_label_frames = int(self._filewise_frames[file_id][1])
        else:
            nb_label_frames = int(np.ceil(nb_feat_frames * self._hop_len_s / self._label_hop_len_s))

        action_label = self._compute_mic_beambank_action_label(file_id, nb_label_frames, linear_spectra)
        beam1_feat_idx = self._upsample_beam_label_to_feat(action_label['beam1'], nb_feat_frames)
        beam2_feat_idx = self._upsample_beam_label_to_feat(action_label['beam2'], nb_feat_frames)
        w1_feat = self._upsample_float_label_to_feat(action_label['w1'], nb_feat_frames)
        w2_feat = self._upsample_float_label_to_feat(action_label['w2'], nb_feat_frames)

        beam_signal_1 = self._compute_selected_mic_beam_signal(linear_spectra, beam1_feat_idx)
        beam_signal_2 = self._compute_selected_mic_beam_signal(linear_spectra, beam2_feat_idx)
        beam_signal = w1_feat[:, np.newaxis] * beam_signal_1 + w2_feat[:, np.newaxis] * beam_signal_2
        spectral_beam = self._beam_signal_to_salsa_spectral(beam_signal, linear_spectra.shape[-1])

        alpha = float(np.clip(self._beam_alpha, 0.0, 1.0))
        spectral_new = (1.0 - alpha) * spectral_raw + alpha * spectral_beam
        return np.concatenate((spectral_new, spatial_raw), axis=-1)

    def _find_l3_prior_dirs(self):
        dirs = []
        if self._l3_prior_dir:
            for path in str(self._l3_prior_dir).split(':'):
                path = path.strip()
                if not path:
                    continue
                abs_path = path if os.path.isabs(path) else os.path.abspath(os.path.join(os.getcwd(), path))
                if os.path.isdir(abs_path):
                    dirs.append(abs_path)
                else:
                    print('[Task36] 경고: l3_prior_dir를 찾을 수 없습니다: {}'.format(abs_path))
            return dirs

        result_root = os.path.join(os.getcwd(), 'results_audio')
        if not os.path.isdir(result_root):
            return dirs

        for entry in os.listdir(result_root):
            full = os.path.join(result_root, entry)
            if not os.path.isdir(full):
                continue
            if not entry.startswith('3_'):
                continue
            if ('_val' not in entry) and ('_test' not in entry):
                continue
            dirs.append(full)

        dirs.sort(key=lambda p: os.path.getmtime(p), reverse=True)
        return dirs

    def _index_l3_prior_csv_files(self):
        csv_by_file = {}
        l3_dirs = self._find_l3_prior_dirs()
        if not l3_dirs:
            print('[Task36] 경고: 사용할 task3 prior 디렉토리를 찾지 못했습니다. fallback saliency만 사용됩니다.')
            return csv_by_file

        for l3_dir in l3_dirs:
            for csv_path in glob.glob(os.path.join(l3_dir, '*.csv')):
                file_id = os.path.splitext(os.path.basename(csv_path))[0]
                if file_id not in csv_by_file:
                    csv_by_file[file_id] = csv_path
        return csv_by_file

    def _load_l3_preds_for_file(self, file_id):
        if file_id in self._l3_prior_cache:
            return self._l3_prior_cache[file_id]

        csv_path = self._l3_prior_csv_by_file.get(file_id)
        if csv_path is None:
            self._l3_prior_cache[file_id] = None
            return None

        frame_to_dirs = {}
        topk = max(1, self._l3_prior_topk)

        try:
            with open(csv_path, 'r') as fdesc:
                for line in fdesc:
                    words = line.strip().split(',')
                    if len(words) < 4:
                        continue

                    try:
                        frame_idx = int(words[0])
                    except Exception:
                        continue

                    unit_vec = None
                    conf = 1.0
                    try:
                        if len(words) >= 7:
                            # frame, class, track, x, y, z, dist
                            x, y, z = float(words[3]), float(words[4]), float(words[5])
                            mag = np.sqrt(x*x + y*y + z*z)
                            if mag < self._eps:
                                continue
                            unit_vec = np.array([x, y, z], dtype=np.float32) / (mag + self._eps)
                            conf = float(np.clip(mag, 0.0, 1.0))
                        else:
                            # polar format fallback
                            if len(words) == 6:
                                azi_deg, ele_deg = float(words[3]), float(words[4])
                            elif len(words) == 5:
                                azi_deg, ele_deg = float(words[3]), float(words[4])
                            elif len(words) == 4:
                                azi_deg, ele_deg = float(words[2]), float(words[3])
                            else:
                                continue
                            azi_rad = np.deg2rad(azi_deg)
                            ele_rad = np.deg2rad(ele_deg)
                            cos_ele = np.cos(ele_rad)
                            unit_vec = np.array(
                                [np.cos(azi_rad) * cos_ele, np.sin(azi_rad) * cos_ele, np.sin(ele_rad)],
                                dtype=np.float32
                            )
                            conf = 1.0
                    except Exception:
                        continue

                    frame_to_dirs.setdefault(frame_idx, []).append((unit_vec, conf))
        except Exception as err:
            print('[Task36] 경고: prior CSV 로딩 실패: {} ({})'.format(csv_path, err))
            self._l3_prior_cache[file_id] = None
            return None

        for frame_idx, items in list(frame_to_dirs.items()):
            items = sorted(items, key=lambda x: x[1], reverse=True)[:topk]
            frame_to_dirs[frame_idx] = items

        priors = frame_to_dirs if frame_to_dirs else None
        self._l3_prior_cache[file_id] = priors
        return priors

    def _build_l3_guided_saliency_map(self, linear_spectra, l3_preds):
        if linear_spectra.shape[-1] < 4:
            return np.ones(linear_spectra.shape[:2], dtype=np.float32) * np.clip(self._l3_saliency_default, 0.0, 1.0)

        W = linear_spectra[:, :, 0]
        xyz = linear_spectra[:, :, 1:4]
        intensity = np.real(np.conj(W)[:, :, np.newaxis] * xyz)
        norm_intensity = np.linalg.norm(intensity, axis=-1, keepdims=True)
        d_vec = intensity / (norm_intensity + self._eps)

        nb_frames, nb_bins = W.shape
        saliency = np.zeros((nb_frames, nb_bins), dtype=np.float32)
        beta = float(self._l3_saliency_beta)
        tau = float(self._l3_saliency_tau)
        default_sal = float(np.clip(self._l3_saliency_default, 0.0, 1.0))

        feat_to_label_ratio = max(1, int(round(self._label_hop_len / float(self._hop_len))))
        fallback_mask = None

        for frame_idx in range(nb_frames):
            frame_preds = None if l3_preds is None else l3_preds.get(frame_idx // feat_to_label_ratio)
            if frame_preds:
                dirs = np.stack([v for v, _ in frame_preds], axis=0)  # [K,3]
                conf = np.array([c for _, c in frame_preds], dtype=np.float32)  # [K]
                dot = np.clip(np.matmul(d_vec[frame_idx], dirs.T), -1.0, 1.0)  # [F,K]
                logits = np.clip(beta * (dot - tau), -30.0, 30.0)
                frame_score = 1.0 / (1.0 + np.exp(-logits))
                frame_score = frame_score * conf[np.newaxis, :]
                saliency[frame_idx] = frame_score.max(axis=1)
            else:
                if fallback_mask is None:
                    fallback_mask, _, _ = self._compute_foa_adaptive_mask(linear_spectra)
                    if fallback_mask is None:
                        fallback_mask = np.ones((nb_frames, nb_bins), dtype=np.float32) * default_sal
                saliency[frame_idx] = fallback_mask[frame_idx]

        if self._l3_saliency_use_energy_gate:
            energy = np.abs(W) ** 2 + (np.abs(xyz) ** 2).sum(axis=-1) / 3.0
            e_max = np.max(energy, axis=1, keepdims=True)
            gate = np.power(energy / (e_max + self._eps), max(self._l3_saliency_energy_gamma, 0.0))
            gate = np.clip(gate, 0.0, 1.0)
            saliency = saliency * gate

        alpha = np.clip(self._l3_saliency_temp_smooth, 0.0, 0.999)
        if alpha > 0.0:
            for frame_idx in range(1, nb_frames):
                saliency[frame_idx] = alpha * saliency[frame_idx - 1] + (1.0 - alpha) * saliency[frame_idx]

        return np.clip(saliency, 0.0, 1.0)

    def _apply_foa_l3_guided_reinforcement(self, linear_spectra, l3_preds):
        if linear_spectra.shape[-1] < 4:
            return linear_spectra

        saliency = self._build_l3_guided_saliency_map(linear_spectra, l3_preds)
        saliency_ch = saliency[:, :, np.newaxis].astype(linear_spectra.dtype, copy=False)
        return np.concatenate((linear_spectra, saliency_ch), axis=-1)

    def _apply_l3_saliency_xyz_boost(self, linear_spectra, saliency):
        if linear_spectra.shape[-1] < 4:
            return linear_spectra
        gain_max = max(self._l3_iv_gain_max, 0.0)
        if gain_max <= 0.0:
            return linear_spectra

        # saliency가 default보다 높은 영역만 능동 증폭해 정보 손실을 피한다.
        default_sal = np.clip(self._l3_saliency_default, 0.0, 1.0)
        active_sal = np.clip((saliency - default_sal) / (1.0 - default_sal + self._eps), 0.0, 1.0)
        xyz_gain = 1.0 + gain_max * active_sal[:, :, np.newaxis]

        boosted = linear_spectra.copy()
        boosted[:, :, 1:4] = boosted[:, :, 1:4] * xyz_gain
        return boosted

    def _compute_l3_frame_confidence(self, saliency, has_l3_prior):
        nb_frames, nb_bins = saliency.shape
        if not has_l3_prior:
            return np.zeros((nb_frames,), dtype=np.float32)

        topk = max(1, nb_bins // 8)
        part = np.partition(saliency, nb_bins - topk, axis=1)[:, -topk:]
        frame_conf = np.mean(part, axis=1)
        default_sal = np.clip(self._l3_saliency_default, 0.0, 1.0)
        frame_conf = np.clip((frame_conf - default_sal) / (1.0 - default_sal + self._eps), 0.0, 1.0)
        return frame_conf.astype(np.float32, copy=False)

    def _apply_foa_tf_softmask(self, linear_spectra):
        if linear_spectra.shape[-1] < 4:
            return linear_spectra

        W = linear_spectra[:, :, 0]
        xyz = linear_spectra[:, :, 1:4]

        # 의사 강도 벡터와 정규화 방향 벡터 d(t,f) 계산
        intensity = np.real(np.conj(W)[:, :, np.newaxis] * xyz)
        norm_intensity = np.linalg.norm(intensity, axis=-1, keepdims=True)
        d_vec = intensity / (norm_intensity + self._eps)

        energy = np.abs(W) ** 2 + (np.abs(xyz) ** 2).sum(axis=-1) / 3.0 + self._eps
        weighted_dir = (d_vec * energy[:, :, np.newaxis]).reshape(-1, 3).sum(axis=0)
        u_norm = np.linalg.norm(weighted_dir)
        if u_norm < self._eps:
            return linear_spectra

        u_vec = weighted_dir / (u_norm + self._eps)
        dot = np.sum(d_vec * u_vec[np.newaxis, np.newaxis, :], axis=-1)

        logits = self._l2_mask_k * (dot - self._l2_mask_tau)
        logits = np.clip(logits, -30.0, 30.0)
        mask = 1.0 / (1.0 + np.exp(-logits))

        return linear_spectra * mask[:, :, np.newaxis]

    def _compute_foa_adaptive_mask(self, linear_spectra):
        if linear_spectra.shape[-1] < 4:
            return None, None, None

        W = linear_spectra[:, :, 0]
        xyz = linear_spectra[:, :, 1:4]

        # 의사 강도 벡터, 방향 벡터, 에너지 계산
        intensity = np.real(np.conj(W)[:, :, np.newaxis] * xyz)
        norm_intensity = np.linalg.norm(intensity, axis=-1, keepdims=True)
        d_vec = intensity / (norm_intensity + self._eps)
        energy = np.abs(W) ** 2 + (np.abs(xyz) ** 2).sum(axis=-1) / 3.0 + self._eps

        # 프레임별 확산도 D(t) 계산
        mean_intensity_t = intensity.mean(axis=1)
        mean_energy_t = energy.mean(axis=1)
        diffuseness = 1.0 - (np.linalg.norm(mean_intensity_t, axis=-1) / (mean_energy_t + self._eps))
        diffuseness = np.clip(diffuseness, 0.0, 1.0)

        # 확산도 기반 동적 임계값 적용
        dynamic_tau = self._l2_mask_tau_base - (self._l2_diffuseness_alpha * diffuseness)
        dynamic_tau = np.clip(dynamic_tau, 0.0, 1.0)

        # 프레임별 지배적 방향 계산, 약한 프레임은 전역 방향으로 보정
        weighted_dir_t = (d_vec * energy[:, :, np.newaxis]).sum(axis=1)
        u_norm_t = np.linalg.norm(weighted_dir_t, axis=-1, keepdims=True)

        weighted_dir_global = weighted_dir_t.sum(axis=0)
        u_global_norm = np.linalg.norm(weighted_dir_global)
        if u_global_norm < self._eps:
            return None, diffuseness, W
        u_vec_global = weighted_dir_global / (u_global_norm + self._eps)

        u_vec_t = weighted_dir_t / (u_norm_t + self._eps)
        weak_frames = (u_norm_t[:, 0] < self._eps)
        if np.any(weak_frames):
            u_vec_t[weak_frames] = u_vec_global[np.newaxis, :]

        dot = np.sum(d_vec * u_vec_t[:, np.newaxis, :], axis=-1)
        logits = self._l2_mask_k * (dot - dynamic_tau[:, np.newaxis])
        logits = np.clip(logits, -30.0, 30.0)
        mask = 1.0 / (1.0 + np.exp(-logits))

        return mask, diffuseness, W

    def _apply_foa_tf_adaptive_softmask(self, linear_spectra):
        mask, _, _ = self._compute_foa_adaptive_mask(linear_spectra)
        if mask is None:
            return linear_spectra
        return linear_spectra * mask[:, :, np.newaxis]

    def _save_decoupled_l2_debug_plot(self, W, diffuseness, mask):
        try:
            fig, axes = plot.subplots(3, 1, figsize=(12, 10))

            # 1) 원본 W 채널 파워 스펙트로그램
            w_power_log = 10.0 * np.log10(np.abs(W) ** 2 + self._eps)
            im0 = axes[0].imshow(w_power_log.T, origin='lower', aspect='auto', cmap='magma')
            axes[0].set_title('원본 W 채널 Log-Power')
            axes[0].set_xlabel('Time Frame')
            axes[0].set_ylabel('Freq Bin')
            fig.colorbar(im0, ax=axes[0], fraction=0.025, pad=0.01)

            # 2) 프레임별 확산도
            axes[1].plot(diffuseness, color='tab:blue', linewidth=1.2)
            axes[1].set_title('프레임별 Diffuseness')
            axes[1].set_xlabel('Time Frame')
            axes[1].set_ylabel('Diffuseness')
            axes[1].set_ylim(0.0, 1.0)
            axes[1].grid(True, alpha=0.3)

            # 3) 적용된 마스크
            im2 = axes[2].imshow(mask.T, origin='lower', aspect='auto', cmap='viridis', vmin=0.0, vmax=1.0)
            axes[2].set_title('Adaptive Mask (T-F)')
            axes[2].set_xlabel('Time Frame')
            axes[2].set_ylabel('Freq Bin')
            fig.colorbar(im2, ax=axes[2], fraction=0.025, pad=0.01)

            fig.tight_layout()
            save_path = os.path.join(os.getcwd(), 'l2_adaptive_mask_debug.png')
            fig.savefig(save_path, dpi=150)
            plot.close(fig)
            self._debug_plot_saved = True
            print('[L2 Debug] 시각화 저장 완료: {}'.format(save_path))
        except Exception as e:
            print('[L2 Debug] 시각화 저장 실패: {}'.format(e))

    @staticmethod
    def _apply_xyz_mask_keep_w(linear_spectra, mask):
        W_keep = linear_spectra[:, :, 0:1]
        xyz_masked = linear_spectra[:, :, 1:4] * mask[:, :, np.newaxis]
        return np.concatenate((W_keep, xyz_masked), axis=-1)

    def _apply_foa_tf_decoupled_adaptive_softmask(self, linear_spectra):
        if linear_spectra.shape[-1] < 4:
            return linear_spectra

        mask, diffuseness, W = self._compute_foa_adaptive_mask(linear_spectra)
        if mask is None:
            return linear_spectra

        if not self._debug_plot_saved:
            self._save_decoupled_l2_debug_plot(W, diffuseness, mask)

        # W는 보존하고, XYZ에만 마스크 적용해 음향 정보 손실을 최소화
        return self._apply_xyz_mask_keep_w(linear_spectra, mask)

    def _get_mel_spectrogram(self, linear_spectra):
        mel_feat = np.zeros((linear_spectra.shape[0], self._nb_mel_bins, linear_spectra.shape[-1]))
        for ch_cnt in range(linear_spectra.shape[-1]):
            mag_spectra = np.abs(linear_spectra[:, :, ch_cnt])**2
            mel_spectra = np.dot(mag_spectra, self._mel_wts)
            log_mel_spectra = librosa.power_to_db(mel_spectra)
            mel_feat[:, :, ch_cnt] = log_mel_spectra
        mel_feat = mel_feat.transpose((0, 2, 1)).reshape((linear_spectra.shape[0], -1))
        return mel_feat
        #아무것도 몰라야 제대로된 경제학부야
        #분석 결과 삼전하닉은 계속 오르고
        #나는 영원히 배아플 예정임
        #그래도 20대는 미장이 맞아
    def _get_foa_intensity_vectors(self, linear_spectra):
        W = linear_spectra[:, :, 0]
        # FOA IV는 항상 XYZ(1:4)만 사용한다. (task36의 saliency 5번째 채널은 제외)
        xyz = linear_spectra[:, :, 1:4]
        I = np.real(np.conj(W)[:, :, np.newaxis] * xyz)
        E = self._eps + (np.abs(W)**2 + ((np.abs(xyz)**2).sum(-1)) / 3.0)

        I_norm = I / E[:, :, np.newaxis]
        I_norm_mel = np.transpose(np.dot(np.transpose(I_norm, (0, 2, 1)), self._mel_wts), (0, 2, 1))
        foa_iv = I_norm_mel.transpose((0, 2, 1)).reshape((linear_spectra.shape[0], self._nb_mel_bins * 3))
        if np.isnan(foa_iv).any():
            print('Feature extraction is generating nan outputs')
            exit()
        return foa_iv

    def _get_gcc(self, linear_spectra):
        gcc_channels = nCr(linear_spectra.shape[-1], 2)
        gcc_feat = np.zeros((linear_spectra.shape[0], self._nb_mel_bins, gcc_channels))
        cnt = 0
        for m in range(linear_spectra.shape[-1]):
            for n in range(m+1, linear_spectra.shape[-1]):
                R = np.conj(linear_spectra[:, :, m]) * linear_spectra[:, :, n]
                cc = np.fft.irfft(np.exp(1.j*np.angle(R)))
                cc = np.concatenate((cc[:, -self._nb_mel_bins//2:], cc[:, :self._nb_mel_bins//2]), axis=-1)
                gcc_feat[:, :, cnt] = cc
                cnt += 1
        return gcc_feat.transpose((0, 2, 1)).reshape((linear_spectra.shape[0], -1))

    def _get_salsalite(self, linear_spectra):
        # task71/711 baseline과 완전 동일한 SALSA-lite 출력 형태를 유지한다.
        spectral_feat, spatial_feat = self._get_salsalite_parts(linear_spectra)
        return np.concatenate((spectral_feat, spatial_feat), axis=-1)

    def _get_spectrogram_for_file(self, audio_filename):
        audio_in, fs = self._load_audio(audio_filename)

        nb_feat_frames = int(len(audio_in) / float(self._hop_len))
        nb_label_frames = int(len(audio_in) / float(self._label_hop_len))
        self._filewise_frames[os.path.basename(audio_filename).split('.')[0]] = [nb_feat_frames, nb_label_frames]

        audio_spec = self._spectrogram(audio_in, nb_feat_frames)
        if self._l2_enable and self._dataset == 'foa':
            if self._l2_mode == 'foa_tf_softmask':
                audio_spec = self._apply_foa_tf_softmask(audio_spec)
            elif self._l2_mode == 'foa_tf_adaptive_softmask':
                audio_spec = self._apply_foa_tf_adaptive_softmask(audio_spec)
            elif self._l2_mode == 'foa_tf_decoupled_adaptive_softmask':
                audio_spec = self._apply_foa_tf_decoupled_adaptive_softmask(audio_spec)
            elif self._l2_mode == 'foa_tf_iv_adaptive_residual':
                # task34는 멜 특징 보존을 위해 스펙트럼은 원본 유지하고, IV에서만 보강을 적용한다.
                pass
            elif self._l2_mode == 'foa_tf_iv_adaptive_residual_dynamic':
                # task35도 멜 특징 보존을 위해 스펙트럼은 원본 유지하고, IV에서만 보강을 적용한다.
                pass
            elif self._l2_mode == 'foa_l3_guided_reinforcement':
                file_id = os.path.basename(audio_filename).split('.')[0]
                l3_preds = self._load_l3_preds_for_file(file_id)
                audio_spec = self._apply_foa_l3_guided_reinforcement(audio_spec, l3_preds)
            elif self._l2_mode == 'foa_tf_iv_l3_aware_residual_dynamic':
                # task37은 mel/IV 계산 단계에서만 L3-guided IV 보강을 적용한다.
                pass
            elif self._l2_mode == 'foa_beambank_oracle':
                # task62-v1은 mel/IV 계산 단계에서만 beam-bank oracle 보강을 적용한다.
                pass
            elif self._l2_mode == 'foa_beambank_model_oracle':
                # task62-v2는 mel/IV 계산 단계에서 model-aware beam action 보강을 적용한다.
                pass
            elif self._l2_mode == 'foa_oracle_yaw':
                file_id = os.path.basename(audio_filename).split('.')[0]
                audio_spec = self._apply_foa_oracle_yaw(audio_spec, file_id, nb_feat_frames, nb_label_frames)
            elif self._l2_mode == 'foa_external_yaw':
                file_id = os.path.basename(audio_filename).split('.')[0]
                audio_spec = self._apply_foa_oracle_yaw(audio_spec, file_id, nb_feat_frames, nb_label_frames)
            elif self._l2_mode == 'foa_external_topk_yaw':
                file_id = os.path.basename(audio_filename).split('.')[0]
                audio_spec = self._apply_foa_external_topk_yaw(audio_spec, file_id, nb_feat_frames, nb_label_frames)
            else:
                raise ValueError('Unsupported L2 mode: {}'.format(self._l2_mode))
        return audio_spec

    # OUTPUT LABELS
    def get_labels_for_file(self, _desc_file, _nb_label_frames):
        """
        Reads description file and returns classification based SED labels and regression based DOA labels

        :param _desc_file: metadata description file
        :return: label_mat: of dimension [nb_frames, 3*max_classes], max_classes each for x, y, z axis,
        """

        # If using Hungarian net set default DOA value to a fixed value greater than 1 for all axis. We are choosing a fixed value of 10
        # If not using Hungarian net use a deafult DOA, which is a unit vector. We are choosing (x, y, z) = (0, 0, 1)
        se_label = np.zeros((_nb_label_frames, self._nb_unique_classes))
        x_label = np.zeros((_nb_label_frames, self._nb_unique_classes))
        y_label = np.zeros((_nb_label_frames, self._nb_unique_classes))
        z_label = np.zeros((_nb_label_frames, self._nb_unique_classes))
        dist_label = np.zeros((_nb_label_frames, self._nb_unique_classes))

        for frame_ind, active_event_list in _desc_file.items():
            if frame_ind < _nb_label_frames:
                for active_event in active_event_list:
                    #print(active_event)
                    se_label[frame_ind, active_event[0]] = 1
                    x_label[frame_ind, active_event[0]] = active_event[2]
                    y_label[frame_ind, active_event[0]] = active_event[3]
                    z_label[frame_ind, active_event[0]] = active_event[4]
                    dist_label[frame_ind, active_event[0]] = active_event[5]

        label_mat = np.concatenate((se_label, x_label, y_label, z_label, dist_label), axis=1)
        return label_mat

    # OUTPUT LABELS
    def get_adpit_labels_for_file(self, _desc_file, _nb_label_frames):
        """
        Reads description file and returns classification based SED labels and regression based DOA labels
        for multi-ACCDOA with Auxiliary Duplicating Permutation Invariant Training (ADPIT)

        :param _desc_file: metadata description file
        :return: label_mat: of dimension [nb_frames, 6, 4(=act+XYZ), max_classes]
        """

        se_label = np.zeros((_nb_label_frames, 6, self._nb_unique_classes))  # [nb_frames, 6, max_classes]
        x_label = np.zeros((_nb_label_frames, 6, self._nb_unique_classes))
        y_label = np.zeros((_nb_label_frames, 6, self._nb_unique_classes))
        z_label = np.zeros((_nb_label_frames, 6, self._nb_unique_classes))
        dist_label = np.zeros((_nb_label_frames, 6, self._nb_unique_classes))

        for frame_ind, active_event_list in _desc_file.items():
            if frame_ind < _nb_label_frames:
                active_event_list.sort(key=lambda x: x[0])  # sort for ov from the same class
                active_event_list_per_class = []
                for i, active_event in enumerate(active_event_list):
                    active_event_list_per_class.append(active_event)
                    if i == len(active_event_list) - 1:  # if the last
                        if len(active_event_list_per_class) == 1:  # if no ov from the same class
                            # a0----
                            active_event_a0 = active_event_list_per_class[0]
                            se_label[frame_ind, 0, active_event_a0[0]] = 1
                            x_label[frame_ind, 0, active_event_a0[0]] = active_event_a0[2]
                            y_label[frame_ind, 0, active_event_a0[0]] = active_event_a0[3]
                            z_label[frame_ind, 0, active_event_a0[0]] = active_event_a0[4]
                            dist_label[frame_ind, 0, active_event_a0[0]] = active_event_a0[5]/100.
                        elif len(active_event_list_per_class) == 2:  # if ov with 2 sources from the same class
                            # --b0--
                            active_event_b0 = active_event_list_per_class[0]
                            se_label[frame_ind, 1, active_event_b0[0]] = 1
                            x_label[frame_ind, 1, active_event_b0[0]] = active_event_b0[2]
                            y_label[frame_ind, 1, active_event_b0[0]] = active_event_b0[3]
                            z_label[frame_ind, 1, active_event_b0[0]] = active_event_b0[4]
                            dist_label[frame_ind, 1, active_event_b0[0]] = active_event_b0[5]/100.
                            # --b1--
                            active_event_b1 = active_event_list_per_class[1]
                            se_label[frame_ind, 2, active_event_b1[0]] = 1
                            x_label[frame_ind, 2, active_event_b1[0]] = active_event_b1[2]
                            y_label[frame_ind, 2, active_event_b1[0]] = active_event_b1[3]
                            z_label[frame_ind, 2, active_event_b1[0]] = active_event_b1[4]
                            dist_label[frame_ind, 2, active_event_b1[0]] = active_event_b1[5]/100.
                        else:  # if ov with more than 2 sources from the same class
                            # ----c0
                            active_event_c0 = active_event_list_per_class[0]
                            se_label[frame_ind, 3, active_event_c0[0]] = 1
                            x_label[frame_ind, 3, active_event_c0[0]] = active_event_c0[2]
                            y_label[frame_ind, 3, active_event_c0[0]] = active_event_c0[3]
                            z_label[frame_ind, 3, active_event_c0[0]] = active_event_c0[4]
                            dist_label[frame_ind, 3, active_event_c0[0]] = active_event_c0[5]/100.
                            # ----c1
                            active_event_c1 = active_event_list_per_class[1]
                            se_label[frame_ind, 4, active_event_c1[0]] = 1
                            x_label[frame_ind, 4, active_event_c1[0]] = active_event_c1[2]
                            y_label[frame_ind, 4, active_event_c1[0]] = active_event_c1[3]
                            z_label[frame_ind, 4, active_event_c1[0]] = active_event_c1[4]
                            dist_label[frame_ind, 4, active_event_c1[0]] = active_event_c1[5]/100.
                            # ----c2
                            active_event_c2 = active_event_list_per_class[2]
                            se_label[frame_ind, 5, active_event_c2[0]] = 1
                            x_label[frame_ind, 5, active_event_c2[0]] = active_event_c2[2]
                            y_label[frame_ind, 5, active_event_c2[0]] = active_event_c2[3]
                            z_label[frame_ind, 5, active_event_c2[0]] = active_event_c2[4]
                            dist_label[frame_ind, 5, active_event_c2[0]] = active_event_c2[5]/100.

                    elif active_event[0] != active_event_list[i + 1][0]:  # if the next is not the same class
                        if len(active_event_list_per_class) == 1:  # if no ov from the same class
                            # a0----
                            active_event_a0 = active_event_list_per_class[0]
                            se_label[frame_ind, 0, active_event_a0[0]] = 1
                            x_label[frame_ind, 0, active_event_a0[0]] = active_event_a0[2]
                            y_label[frame_ind, 0, active_event_a0[0]] = active_event_a0[3]
                            z_label[frame_ind, 0, active_event_a0[0]] = active_event_a0[4]
                            dist_label[frame_ind, 0, active_event_a0[0]] = active_event_a0[5]/100.
                        elif len(active_event_list_per_class) == 2:  # if ov with 2 sources from the same class
                            # --b0--
                            active_event_b0 = active_event_list_per_class[0]
                            se_label[frame_ind, 1, active_event_b0[0]] = 1
                            x_label[frame_ind, 1, active_event_b0[0]] = active_event_b0[2]
                            y_label[frame_ind, 1, active_event_b0[0]] = active_event_b0[3]
                            z_label[frame_ind, 1, active_event_b0[0]] = active_event_b0[4]
                            dist_label[frame_ind, 1, active_event_b0[0]] = active_event_b0[5]/100.
                            # --b1--
                            active_event_b1 = active_event_list_per_class[1]
                            se_label[frame_ind, 2, active_event_b1[0]] = 1
                            x_label[frame_ind, 2, active_event_b1[0]] = active_event_b1[2]
                            y_label[frame_ind, 2, active_event_b1[0]] = active_event_b1[3]
                            z_label[frame_ind, 2, active_event_b1[0]] = active_event_b1[4]
                            dist_label[frame_ind, 2, active_event_b1[0]] = active_event_b1[5]/100.
                        else:  # if ov with more than 2 sources from the same class
                            # ----c0
                            active_event_c0 = active_event_list_per_class[0]
                            se_label[frame_ind, 3, active_event_c0[0]] = 1
                            x_label[frame_ind, 3, active_event_c0[0]] = active_event_c0[2]
                            y_label[frame_ind, 3, active_event_c0[0]] = active_event_c0[3]
                            z_label[frame_ind, 3, active_event_c0[0]] = active_event_c0[4]
                            dist_label[frame_ind, 3, active_event_c0[0]] = active_event_c0[5]/100.
                            # ----c1
                            active_event_c1 = active_event_list_per_class[1]
                            se_label[frame_ind, 4, active_event_c1[0]] = 1
                            x_label[frame_ind, 4, active_event_c1[0]] = active_event_c1[2]
                            y_label[frame_ind, 4, active_event_c1[0]] = active_event_c1[3]
                            z_label[frame_ind, 4, active_event_c1[0]] = active_event_c1[4]
                            dist_label[frame_ind, 4, active_event_c1[0]] = active_event_c1[5]/100.
                            # ----c2
                            active_event_c2 = active_event_list_per_class[2]
                            se_label[frame_ind, 5, active_event_c2[0]] = 1
                            x_label[frame_ind, 5, active_event_c2[0]] = active_event_c2[2]
                            y_label[frame_ind, 5, active_event_c2[0]] = active_event_c2[3]
                            z_label[frame_ind, 5, active_event_c2[0]] = active_event_c2[4]
                            dist_label[frame_ind, 5, active_event_c2[0]] = active_event_c2[5]/100.
                        active_event_list_per_class = []

        label_mat = np.stack((se_label, x_label, y_label, z_label, dist_label), axis=2)  # [nb_frames, 6, 5(=act+XYZ+dist), max_classes]
        return label_mat

    # ------------------------------- EXTRACT FEATURE AND PREPROCESS IT -------------------------------

    def extract_file_feature(self, _arg_in):
        _file_cnt, _wav_path, _feat_path = _arg_in
        spect = self._get_spectrogram_for_file(_wav_path)

        # extract mel
        if not self._use_salsalite:
            mel_spect = self._get_mel_spectrogram(spect)

        feat = None
        if self._dataset == 'foa':
            if self._l2_enable and self._l2_mode == 'foa_beambank_model_oracle':
                # task62-v2: mel은 보존하고, model-aware beam action 기반 IV residual만 주입
                file_id = os.path.basename(_wav_path).split('.')[0]
                foa_iv = self._apply_foa_beambank_model_oracle_iv_residual(spect, file_id)
            elif self._l2_enable and self._l2_mode == 'foa_beambank_oracle':
                # task62-v1(legacy): mel은 보존하고, 기하 기반 beam-bank oracle IV residual만 주입
                file_id = os.path.basename(_wav_path).split('.')[0]
                foa_iv = self._apply_foa_beambank_oracle_iv_residual(spect, file_id)
            elif self._l2_enable and self._l2_mode in (
                'foa_tf_iv_adaptive_residual',
                'foa_tf_iv_adaptive_residual_dynamic',
                'foa_tf_iv_l3_aware_residual_dynamic',
            ):
                # task34/35/37: mel은 보존하고, IV 경로에서만 공간 정보를 능동 보강
                mask, diffuseness, W = self._compute_foa_adaptive_mask(spect)
                if mask is None:
                    foa_iv = self._get_foa_intensity_vectors(spect)
                else:
                    if not self._debug_plot_saved:
                        self._save_decoupled_l2_debug_plot(W, diffuseness, mask)

                    foa_iv_raw = self._get_foa_intensity_vectors(spect)
                    spect_masked = self._apply_xyz_mask_keep_w(spect, mask)
                    foa_iv_masked = self._get_foa_intensity_vectors(spect_masked)

                    if self._l2_mode == 'foa_tf_iv_adaptive_residual':
                        blend_lambda = np.clip(self._l2_iv_blend_lambda, 0.0, 1.0)
                        foa_iv = foa_iv_raw + blend_lambda * (foa_iv_masked - foa_iv_raw)
                    elif self._l2_mode == 'foa_tf_iv_adaptive_residual_dynamic':
                        # task35: 프레임 확산도 기반 동적 블렌딩(확산도가 높을수록 공간 보강을 더 적용)
                        lam_min = np.clip(self._l2_iv_blend_lambda_min, 0.0, 1.0)
                        lam_max = np.clip(self._l2_iv_blend_lambda_max, 0.0, 1.0)
                        if lam_max < lam_min:
                            lam_min, lam_max = lam_max, lam_min
                        gamma = max(self._l2_iv_blend_gamma, 0.0)
                        frame_lambda = lam_min + (lam_max - lam_min) * (diffuseness[:, np.newaxis] ** gamma)
                        foa_iv = foa_iv_raw + frame_lambda * (foa_iv_masked - foa_iv_raw)
                    else:
                        # task37: adaptive residual + L3 prior confidence 기반 능동 강화
                        file_id = os.path.basename(_wav_path).split('.')[0]
                        l3_preds = self._load_l3_preds_for_file(file_id)
                        has_l3_prior = l3_preds is not None and len(l3_preds) > 0
                        saliency = self._build_l3_guided_saliency_map(spect, l3_preds)

                        if has_l3_prior:
                            spect_guided = self._apply_l3_saliency_xyz_boost(spect_masked, saliency)
                        else:
                            spect_guided = spect_masked
                        foa_iv_guided = self._get_foa_intensity_vectors(spect_guided)

                        lam_min = np.clip(self._l2_iv_blend_lambda_min, 0.0, 1.0)
                        lam_max = np.clip(self._l2_iv_blend_lambda_max, 0.0, 1.0)
                        if lam_max < lam_min:
                            lam_min, lam_max = lam_max, lam_min
                        gamma = max(self._l2_iv_blend_gamma, 0.0)
                        frame_lambda = lam_min + (lam_max - lam_min) * (diffuseness[:, np.newaxis] ** gamma)

                        frame_conf = self._compute_l3_frame_confidence(saliency, has_l3_prior)
                        conf_gamma = max(self._l3_iv_conf_gamma, 0.0)
                        conf_floor = np.clip(self._l3_iv_conf_floor, 0.0, 1.0)
                        conf_scale = conf_floor + (1.0 - conf_floor) * (frame_conf[:, np.newaxis] ** conf_gamma)
                        frame_lambda = frame_lambda * conf_scale

                        delta = foa_iv_guided - foa_iv_raw
                        delta_clip = max(self._l3_iv_delta_clip, 0.0)
                        if delta_clip > 0.0:
                            delta = np.clip(delta, -delta_clip, delta_clip)
                        foa_iv = foa_iv_raw + frame_lambda * delta
            else:
                # extract intensity vectors
                foa_iv = self._get_foa_intensity_vectors(spect)
            feat = np.concatenate((mel_spect, foa_iv), axis=-1)
        elif self._dataset == 'mic':
            if self._use_salsalite:
                if self._l2_enable and self._l2_mode == 'mic_salsa_beambank_frontend':
                    file_id = os.path.basename(_wav_path).split('.')[0]
                    feat = self._apply_mic_salsa_beambank_frontend(spect, file_id)
                else:
                    feat = self._get_salsalite(spect)
            else:
                # extract gcc
                gcc = self._get_gcc(spect)
                feat = np.concatenate((mel_spect, gcc), axis=-1)
        else:
            print('ERROR: Unknown dataset format {}'.format(self._dataset))
            exit()

        if feat is not None:
            print('{}: {}, {}'.format(_file_cnt, os.path.basename(_wav_path), feat.shape))
            np.save(_feat_path, feat)

    def extract_all_feature(self):
        # setting up folders
        self._feat_dir = self.get_unnormalized_feat_dir()
        create_folder(self._feat_dir)
        from multiprocessing import Pool
        import time
        start_s = time.time()
        # extraction starts
        print('Extracting spectrogram:')
        print('\t\taud_dir {}\n\t\tdesc_dir {}\n\t\tfeat_dir {}'.format(
            self._aud_dir, self._desc_dir, self._feat_dir))
        arg_list = []
        for file_cnt, (file_id, wav_path) in enumerate(self._iter_audio_files()):
            feat_path = os.path.join(self._feat_dir, '{}.npy'.format(file_id))
            self.extract_file_feature((file_cnt, wav_path, feat_path))
            arg_list.append((file_cnt, wav_path, feat_path))
#        with Pool() as pool:
#            result = pool.map(self.extract_file_feature, iterable=arg_list)
#            pool.close()
#            pool.join()
        print(time.time()-start_s)

    def preprocess_features(self):
        # Setting up folders and filenames
        self._feat_dir = self.get_unnormalized_feat_dir()
        self._feat_dir_norm = self.get_normalized_feat_dir()
        create_folder(self._feat_dir_norm)
        normalized_features_wts_file = self.get_normalized_wts_file()
        spec_scaler = None

        # pre-processing starts
        if self._normalized_wts_file_override:
            spec_scaler = joblib.load(normalized_features_wts_file)
            print('Normalized_features_wts_file override: {}. Loaded.'.format(normalized_features_wts_file))
        elif self._is_eval:
            spec_scaler = joblib.load(normalized_features_wts_file)
            print('Normalized_features_wts_file: {}. Loaded.'.format(normalized_features_wts_file))

        else:
            print('Estimating weights for normalizing feature files:')
            print('\t\tfeat_dir: {}'.format(self._feat_dir))

            spec_scaler = preprocessing.StandardScaler()
            for file_cnt, file_name in enumerate(os.listdir(self._feat_dir)):
                print('{}: {}'.format(file_cnt, file_name))
                feat_file = np.load(os.path.join(self._feat_dir, file_name))
                spec_scaler.partial_fit(feat_file)
                del feat_file
            joblib.dump(
                spec_scaler,
                normalized_features_wts_file
            )
            print('Normalized_features_wts_file: {}. Saved.'.format(normalized_features_wts_file))

        print('Normalizing feature files:')
        print('\t\tfeat_dir_norm {}'.format(self._feat_dir_norm))
        for file_cnt, file_name in enumerate(os.listdir(self._feat_dir)):
            print('{}: {}'.format(file_cnt, file_name))
            feat_file = np.load(os.path.join(self._feat_dir, file_name))
            feat_file = spec_scaler.transform(feat_file)
            np.save(
                os.path.join(self._feat_dir_norm, file_name),
                feat_file
            )
            del feat_file

        print('normalized files written to {}'.format(self._feat_dir_norm))

    # ------------------------------- EXTRACT LABELS AND PREPROCESS IT -------------------------------
    def extract_all_labels(self):
        self.get_frame_stats()
        self._label_dir = self.get_label_dir()

        print('Extracting labels:')
        print('\t\taud_dir {}\n\t\tdesc_dir {}\n\t\tlabel_dir {}'.format(
            self._aud_dir, self._desc_dir, self._label_dir))
        create_folder(self._label_dir)
        for file_cnt, (file_id, desc_path) in enumerate(self._iter_desc_files()):
            wav_filename = '{}.wav'.format(file_id)
            nb_label_frames = self._filewise_frames[file_id][1]
            desc_file_polar = self.load_output_format_file(desc_path)
            desc_file = self.convert_output_format_polar_to_cartesian(desc_file_polar)
            if self._l2_enable and self._dataset == 'foa' and self._l2_mode in ('foa_oracle_yaw', 'foa_external_yaw'):
                yaw_label = self._get_active_yaw_label(file_id, nb_label_frames)
                desc_file = self._rotate_desc_cartesian_with_yaw(desc_file, yaw_label, nb_label_frames)
            if self._multi_accdoa:
                label_mat = self.get_adpit_labels_for_file(desc_file, nb_label_frames)
            else:
                label_mat = self.get_labels_for_file(desc_file, nb_label_frames)
            print('{}: {}, {}'.format(file_cnt, os.path.basename(desc_path), label_mat.shape))
            np.save(os.path.join(self._label_dir, '{}.npy'.format(wav_filename.split('.')[0])), label_mat)

    # ------------------------------- EXTRACT VISUAL FEATURES AND PREPROCESS IT -------------------------------
    @staticmethod
    def _read_vid_frames(vid_filename):
        if cv2 is None or Image is None:
            raise ImportError('opencv-python and Pillow are required for visual feature extraction.')

        cap = cv2.VideoCapture(vid_filename)
        pil_frames = []
        frame_cnt = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_cnt % 3 == 0:
                resized_frame = cv2.resize(frame, (360, 180))
                frame_rgb = cv2.cvtColor(resized_frame, cv2.COLOR_BGR2RGB)
                pil_frame = Image.fromarray(frame_rgb)
                pil_frames.append(pil_frame)
            frame_cnt += 1
        cap.release()
        cv2.destroyAllWindows()

        return pil_frames

    def extract_file_vid_feature(self, _arg_in):
        from cls_vid_features import VideoFeatures

        _file_cnt, _mp4_path, _vid_feat_path = _arg_in
        vid_feat = None

        vid_frames = self._read_vid_frames(_mp4_path)
        pretrained_vid_model = VideoFeatures()
        vid_feat = pretrained_vid_model(vid_frames)
        vid_feat = np.array(vid_feat)

        if vid_feat is not None:
            print('{}: {}, {}'.format(_file_cnt, os.path.basename(_mp4_path), vid_feat.shape))
            np.save(_vid_feat_path, vid_feat)

    def extract_visual_features(self):
        self._vid_feat_dir = self.get_vid_feat_dir()
        create_folder(self._vid_feat_dir)
        print('Extracting visual features:')
        print('\t\t vid_dir {} \n\t\t vid_feat_dir {}'.format(
            self._vid_dir, self._vid_feat_dir))
        for sub_folder in os.listdir(self._vid_dir):
            loc_vid_folder = os.path.join(self._vid_dir, sub_folder)
            for file_cnt, file_name in enumerate(os.listdir(loc_vid_folder)):
                print(file_name)
                mp4_filename = '{}.mp4'.format(file_name.split('.')[0])
                mp4_path = os.path.join(loc_vid_folder, mp4_filename)
                vid_feat_path = os.path.join(self._vid_feat_dir, '{}.npy'.format(mp4_filename.split('.')[0]))
                self.extract_file_vid_feature((file_cnt, mp4_path, vid_feat_path))

    # -------------------------------  DCASE OUTPUT  FORMAT FUNCTIONS -------------------------------
    def load_output_format_file(self, _output_format_file, cm2m=False):  # TODO: Reconsider cm2m conversion
        """
        Loads DCASE output format csv file and returns it in dictionary format

        :param _output_format_file: DCASE output format CSV
        :return: _output_dict: dictionary
        """
        _output_dict = {}
        _fid = open(_output_format_file, 'r')
        # next(_fid)
        _words = []     # For empty files
        for _line in _fid:
            _words = _line.strip().split(',')
            _frame_ind = int(_words[0])
            if _frame_ind not in _output_dict:
                _output_dict[_frame_ind] = []
            if len(_words) == 4:  # frame, class idx,  polar coordinates(2) # no distance data, for example in eval pred
                _output_dict[_frame_ind].append([int(_words[1]), 0, float(_words[2]), float(_words[3])])
            if len(_words) == 5:  # frame, class idx, source_id, polar coordinates(2) # no distance data, for example in synthetic data fold 1 and 2
                _output_dict[_frame_ind].append([int(_words[1]), int(_words[2]), float(_words[3]), float(_words[4])])
            if len(_words) == 6: # frame, class idx, source_id, polar coordinates(2), distance
                _output_dict[_frame_ind].append([int(_words[1]), int(_words[2]), float(_words[3]), float(_words[4]), float(_words[5])/100 if cm2m else float(_words[5])])
            elif len(_words) == 7: # frame, class idx, source_id, cartesian coordinates(3), distance
                _output_dict[_frame_ind].append([int(_words[1]), int(_words[2]), float(_words[3]), float(_words[4]), float(_words[5]), float(_words[6])/100 if cm2m else float(_words[6])])
        _fid.close()
        if len(_words) == 7:
            _output_dict = self.convert_output_format_cartesian_to_polar(_output_dict)
        return _output_dict

    def write_output_format_file(self, _output_format_file, _output_format_dict):
        """
        Writes DCASE output format csv file, given output format dictionary

        :param _output_format_file:
        :param _output_format_dict:
        :return:
        """
        if self._l2_enable and self._dataset == 'foa' and self._l2_mode in ('foa_oracle_yaw', 'foa_external_yaw'):
            file_id = os.path.splitext(os.path.basename(_output_format_file))[0]
            yaw_label = self._get_active_yaw_label(file_id, None)
            _output_format_dict = self._inverse_rotate_output_dict(_output_format_dict, yaw_label)

        _fid = open(_output_format_file, 'w')
        # _fid.write('{},{},{},{}\n'.format('frame number with 20ms hop (int)', 'class index (int)', 'azimuth angle (int)', 'elevation angle (int)'))
        for _frame_ind in _output_format_dict.keys():
            for _value in _output_format_dict[_frame_ind]:
                # Write Cartesian format output. Since baseline does not estimate track count and distance we use fixed values.
                dist = float(_value[4]) if len(_value) > 4 else 0.0
                _fid.write('{},{},{},{},{},{},{}\n'.format(int(_frame_ind), int(_value[0]), 0, float(_value[1]), float(_value[2]), float(_value[3]), dist))
                # TODO: What if our system estimates track cound and distence (or only one of them)
        _fid.close()

    def segment_labels(self, _pred_dict, _max_frames):
        '''
            Collects class-wise sound event location information in segments of length 1s from reference dataset
        :param _pred_dict: Dictionary containing frame-wise sound event time and location information. Output of SELD method
        :param _max_frames: Total number of frames in the recording
        :return: Dictionary containing class-wise sound event location information in each segment of audio
                dictionary_name[segment-index][class-index] = list(frame-cnt-within-segment, azimuth, elevation)
        '''
        nb_blocks = int(np.ceil(_max_frames / float(self._nb_label_frames_1s)))
        output_dict = {x: {} for x in range(nb_blocks)}
        for frame_cnt in range(0, _max_frames, self._nb_label_frames_1s):

            # Collect class-wise information for each block
            # [class][frame] = <list of doa values>
            # Data structure supports multi-instance occurence of same class
            block_cnt = frame_cnt // self._nb_label_frames_1s
            loc_dict = {}
            for audio_frame in range(frame_cnt, frame_cnt + self._nb_label_frames_1s):
                if audio_frame not in _pred_dict:
                    continue
                for value in _pred_dict[audio_frame]:
                    if value[0] not in loc_dict:
                        loc_dict[value[0]] = {}

                    block_frame = audio_frame - frame_cnt
                    if block_frame not in loc_dict[value[0]]:
                        loc_dict[value[0]][block_frame] = []
                    loc_dict[value[0]][block_frame].append(value[1:])

            # Update the block wise details collected above in a global structure
            for class_cnt in loc_dict:
                if class_cnt not in output_dict[block_cnt]:
                    output_dict[block_cnt][class_cnt] = []

                keys = [k for k in loc_dict[class_cnt]]
                values = [loc_dict[class_cnt][k] for k in loc_dict[class_cnt]]

                output_dict[block_cnt][class_cnt].append([keys, values])

        return output_dict

    def organize_labels(self, _pred_dict, _max_frames):
        '''
            Collects class-wise sound event location information in every frame, similar to segment_labels but at frame level
        :param _pred_dict: Dictionary containing frame-wise sound event time and location information. Output of SELD method
        :param _max_frames: Total number of frames in the recording
        :return: Dictionary containing class-wise sound event location information in each frame
                dictionary_name[frame-index][class-index][track-index] = [azimuth, elevation, (distance)] or
                                                                         [x, y, z, (distance)]
        '''
        nb_frames = _max_frames
        output_dict = {x: {} for x in range(nb_frames)}
        for frame_idx in range(0, _max_frames):
            if frame_idx not in _pred_dict:
                continue
            for [class_idx, track_idx, *localization] in _pred_dict[frame_idx]:
                if class_idx not in output_dict[frame_idx]:
                    output_dict[frame_idx][class_idx] = {}

                if track_idx not in output_dict[frame_idx][class_idx]:
                    output_dict[frame_idx][class_idx][track_idx] = localization
                else:
                    # Repeated track_idx for the same class_idx in the same frame_idx, the model is not estimating
                    # track IDs, so track_idx is set to a negative value to distinguish it from a proper track ID
                    min_track_idx = np.min(np.array(list(output_dict[frame_idx][class_idx].keys())))
                    new_track_idx = min_track_idx - 1 if min_track_idx < 0 else -1
                    output_dict[frame_idx][class_idx][new_track_idx] = localization

        return output_dict

    def regression_label_format_to_output_format(self, _sed_labels, _doa_labels):
        """
        Converts the sed (classification) and doa labels predicted in regression format to dcase output format.

        :param _sed_labels: SED labels matrix [nb_frames, nb_classes]
        :param _doa_labels: DOA labels matrix [nb_frames, 2*nb_classes] or [nb_frames, 3*nb_classes]
        :return: _output_dict: returns a dict containing dcase output format
        """

        _nb_classes = self._nb_unique_classes
        _is_polar = _doa_labels.shape[-1] == 2*_nb_classes
        _azi_labels, _ele_labels = None, None
        _x, _y, _z = None, None, None
        if _is_polar:
            _azi_labels = _doa_labels[:, :_nb_classes]
            _ele_labels = _doa_labels[:, _nb_classes:]
        else:
            _x = _doa_labels[:, :_nb_classes]
            _y = _doa_labels[:, _nb_classes:2*_nb_classes]
            _z = _doa_labels[:, 2*_nb_classes:]

        _output_dict = {}
        for _frame_ind in range(_sed_labels.shape[0]):
            _tmp_ind = np.where(_sed_labels[_frame_ind, :])
            if len(_tmp_ind[0]):
                _output_dict[_frame_ind] = []
                for _tmp_class in _tmp_ind[0]:
                    if _is_polar:
                        _output_dict[_frame_ind].append([_tmp_class, _azi_labels[_frame_ind, _tmp_class], _ele_labels[_frame_ind, _tmp_class]])
                    else:
                        _output_dict[_frame_ind].append([_tmp_class, _x[_frame_ind, _tmp_class], _y[_frame_ind, _tmp_class], _z[_frame_ind, _tmp_class]])
        return _output_dict

    def convert_output_format_polar_to_cartesian(self, in_dict):
        out_dict = {}
        for frame_cnt in in_dict.keys():
            if frame_cnt not in out_dict:
                out_dict[frame_cnt] = []
                for tmp_val in in_dict[frame_cnt]:
                    ele_rad = tmp_val[3]*np.pi/180.
                    azi_rad = tmp_val[2]*np.pi/180.

                    tmp_label = np.cos(ele_rad)
                    x = np.cos(azi_rad) * tmp_label
                    y = np.sin(azi_rad) * tmp_label
                    z = np.sin(ele_rad)
                    out_dict[frame_cnt].append(tmp_val[0:2] + [x, y, z] + tmp_val[4:])
        return out_dict

    def convert_output_format_cartesian_to_polar(self, in_dict):
        out_dict = {}
        for frame_cnt in in_dict.keys():
            if frame_cnt not in out_dict:
                out_dict[frame_cnt] = []
                for tmp_val in in_dict[frame_cnt]:
                    x, y, z = tmp_val[2], tmp_val[3], tmp_val[4]

                    # in degrees
                    azimuth = np.arctan2(y, x) * 180 / np.pi
                    elevation = np.arctan2(z, np.sqrt(x**2 + y**2)) * 180 / np.pi
                    r = np.sqrt(x**2 + y**2 + z**2)
                    out_dict[frame_cnt].append(tmp_val[0:2] + [azimuth, elevation] + tmp_val[5:])
        return out_dict

    # ------------------------------- Misc public functions -------------------------------

    def get_normalized_feat_dir(self):
        base_name = '{}_salsa'.format(self._dataset_combination) if (self._dataset == 'mic' and self._use_salsalite) else self._dataset_combination
        base_name = '{}{}'.format(base_name, self._get_feature_variant_suffix())
        return os.path.join(self._feat_label_dir, '{}_norm'.format(base_name))

    def get_unnormalized_feat_dir(self):
        base_name = '{}_salsa'.format(self._dataset_combination) if (self._dataset == 'mic' and self._use_salsalite) else self._dataset_combination
        base_name = '{}{}'.format(base_name, self._get_feature_variant_suffix())
        return os.path.join(self._feat_label_dir, '{}'.format(base_name))

    def get_label_dir(self):
        if self._is_eval:
            return None
        else:
            if self._l2_enable and self._dataset == 'foa' and self._l2_mode in ('foa_oracle_yaw', 'foa_external_yaw'):
                label_base = '{}_adpit'.format(self._dataset_combination) if self._multi_accdoa else self._dataset_combination
                return os.path.join(self._feat_label_dir, '{}_label_{}'.format(label_base, self._oracle_suffix))
            return os.path.join(
                self._feat_label_dir,
               '{}_label'.format('{}_adpit'.format(self._dataset_combination) if self._multi_accdoa else self._dataset_combination)
        )

    def get_normalized_wts_file(self):
        if self._normalized_wts_file_override:
            return self._normalized_wts_file_override
        return os.path.join(
            self._feat_label_dir,
            '{}{}_wts'.format(self._dataset, self._get_feature_variant_suffix())
        )

    def get_vid_feat_dir(self):
        return os.path.join(self._feat_label_dir, 'video_{}'.format('eval' if self._is_eval else 'dev'))

    def get_nb_channels(self):
        return self._nb_channels

    def get_nb_classes(self):
        return self._nb_unique_classes

    def nb_frames_1s(self):
        return self._nb_label_frames_1s

    def get_hop_len_sec(self):
        return self._hop_len_s

    def get_nb_mel_bins(self):
        return self._nb_mel_bins


def create_folder(folder_name):
    if not os.path.exists(folder_name):
        print('{} folder does not exist, creating it.'.format(folder_name))
        os.makedirs(folder_name)


def delete_and_create_folder(folder_name):
    if os.path.exists(folder_name) and os.path.isdir(folder_name):
        shutil.rmtree(folder_name)
    os.makedirs(folder_name, exist_ok=True)
