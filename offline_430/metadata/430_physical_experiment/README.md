# 4:30 physical FOA experiment metadata

이 폴더는 `today_offline_20260429/inputs/4:30` 녹음 파일을 학습/평가에 쓰기 위해 정리한 결과입니다.

- `recording_manifest.csv`: 전체 파일 목록과 파싱 결과입니다.
- `static_single_train_manifest.csv`: 단일 소스, 고정 각도 파일만 모은 DOA 학습용 manifest입니다.
- `eval_scene_manifest.csv`: 단일/동시/이동 scene을 모두 포함한 평가용 manifest입니다.
- `metadata_csv/`: DCASE 스타일 frame-level metadata입니다.

주의: 현재 task906 DOA calibration은 `static_single_train_manifest.csv`만 사용합니다. 동시 소리와 이동 소리는 입력 제어/eval 난이도 세트로 분리해 두었습니다.
