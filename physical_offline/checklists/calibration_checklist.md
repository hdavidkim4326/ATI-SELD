# Physical / Offline Calibration Checklist

이 문서는 실제 FOA 마이크 기반 offline/physical 실험에 들어가기 전에 반드시 확인해야 할 보정 절차를 정리한 문서입니다.
현재 프로젝트의 목적은 다음과 같습니다.

- 실제 마이크 입력에서도 orientation control이 SELD 성능에 영향을 주는지 확인합니다.
- frozen L3는 그대로 두고, L2 yaw control만 바꿔 공정하게 비교합니다.
- digital yaw replay 결과와 physical yaw 결과가 어느 정도 일치하는지 검증합니다.

이 체크리스트는 특히 `Sennheiser AMBEO VR Mic` 사용을 전제로 작성됐습니다.

## 0. 핵심 원칙

1. `A-format 원본`과 `실험용 B-format`을 분리해서 관리합니다.
   AMBEO VR Mic의 원본 4채널은 캡슐 신호인 A-format이므로, 보관용 원본으로만 유지합니다.
   ATI 파이프라인에는 반드시 후처리로 변환된 4채널 FOA B-format wav만 넣습니다.

2. 한 세션에서는 FOA convention을 절대 섞지 않습니다.
   한 번 `ACN/SN3D + WXYZ slot order`로 정했다면 전체 세션을 동일하게 유지합니다.

3. L3는 재학습하지 않습니다.
   physical/offline 실험은 입력과 L2 control의 영향을 보는 실험이므로, frozen L3를 그대로 유지합니다.

4. baseline과 learned policy는 동일한 입력 기준 위에서 비교합니다.
   즉, `fixed yaw0`, `heuristic`, `task640v2_both`, `task702 h128 selectorA`, `oracle`가 모두 같은 converted FOA wav를 사용해야 합니다.

## 1. AMBEO 하드웨어 설치 기준

1. 마이크 전면 기준을 먼저 고정합니다.
   AMBEO VR Mic 본체의 `FRONT UP` 표기가 가리키는 방향을 실험의 `0 deg` 정면으로 정의합니다.

2. 마이크 자세를 세션 단위로 고정합니다.
   가능하면 `upright` 자세를 기본으로 사용합니다.
   실험 중간에 `upright`, `upside down`, `endfire`를 섞지 않습니다.

3. 스탠드/바닥 기준 yaw 마킹을 만듭니다.
   바닥이나 회전판에 `-60, -30, 0, +30, +60` 기준선을 테이프로 표시합니다.
   이후 source 위치와 mic yaw는 반드시 이 기준선으로 기록합니다.

4. 녹음기 입력 gain을 네 채널 모두 동일하게 맞춥니다.
   네 채널 gain mismatch는 spatial image 자체를 왜곡하므로, 실험 전 tone이나 steady source로 채널 레벨을 맞춥니다.

## 2. A-format -> B-format 변환 기준

1. 실험 입력 파일은 `B-format 4채널 wav`로 통일합니다.
   manifest의 `raw_audio_path`는 raw A-format이 아니라, 실험에 실제로 넣을 converted FOA wav를 가리켜야 합니다.

2. 변환기 설정을 세션 단위로 고정합니다.
   다음 항목을 기록합니다.
   `converter version`, `Position`, `Microphone Rotation`, `Output Format`, correction filter 사용 여부

3. 초기 기준 설정은 아래처럼 잡습니다.
   `Position = upright`
   `Microphone Rotation = 0 deg`

4. output format은 반드시 명시적으로 확인합니다.
   Sennheiser 문서 기준으로:
   `CLASSIC FuMa`는 `W-X-Y-Z`
   `ambiX`는 `W-Y-Z-X`

5. 현재 ATI 파이프라인 입력 슬롯은 `W, X, Y, Z`를 전제로 합니다.
   따라서 변환기 output이 `ambiX`라면, 저장 전에 채널을 `W,Y,Z,X -> W,X,Y,Z`로 재정렬해야 합니다.

6. 실험 메모에는 최종 실험 wav 기준 convention을 남깁니다.
   권장 표기:
   `foa_convention = ACN_SN3D_WXYZ`

## 3. 채널 순서 / 부호 sanity check

목적:
채널 순서가 뒤바뀌었거나 left/right 부호가 반전된 상태로 전체 실험을 진행하는 일을 막습니다.

1. single-source 정면 테스트를 만듭니다.
   하나의 loudspeaker를 `0 deg` 정면에 두고 짧은 tone 또는 broadband signal을 재생합니다.

2. single-source 좌우 테스트를 추가합니다.
   동일 조건으로 `+30 deg`와 `-30 deg`에서도 녹음합니다.

3. 아래 질문에 답할 수 있어야 합니다.
   `0 deg` source가 실제로 정면으로 해석되는가
   `+30 deg`와 `-30 deg`가 서로 뒤집히지 않는가
   좌우 이동에 따라 Y/X 관련 spatial cue 변화가 일관적인가

4. 이상 징후가 보이면 먼저 이 세 가지를 의심합니다.
   channel order 오류
   left/right sign 반전
   converter의 rotation/position 설정 불일치

5. 통과 기준
   `0 deg`, `+30 deg`, `-30 deg`에서 방향성이 사람 눈으로도 납득 가능하게 일관되어야 합니다.
   세 반복 중 sign이 뒤집히거나 결과가 랜덤하게 바뀌면 본실험으로 넘어가지 않습니다.

## 4. yaw 기준 정의

목적:
physical yaw와 digital yaw가 같은 부호 체계를 쓰는지 정합니다.

1. 실험 기준 좌표계를 문서로 먼저 고정합니다.
   권장 기준:
   `0 deg = FRONT UP 정면`
   `+azimuth = 왼쪽(CCW)`
   `-azimuth = 오른쪽(CW)`

2. 마이크 yaw와 source azimuth를 혼동하지 않습니다.
   source azimuth는 `고정된 방 좌표계에서 source가 어디 있는가`를 뜻합니다.
   yaw는 `마이크 또는 digital replay가 정면을 얼마나 돌렸는가`를 뜻합니다.

3. calibration note에 아래를 반드시 적습니다.
   어떤 방향을 `+yaw`로 기록했는지
   물리적으로 clockwise 회전이 코드상 `+yaw`인지 `-yaw`인지
   digital replay에서 같은 부호가 유지되는지

## 5. digital yaw replay vs physical yaw 동치성 검증

목적:
Stage A digital replay 실험이 실제 physical yaw effect를 어느 정도 대변하는지 확인합니다.

권장 최소 세트:

- clip A: `mic yaw = 0 deg`, `source = 0 deg`
- clip B: `mic yaw = +30 deg`, `source = 0 deg`
- clip C: `mic yaw = -30 deg`, `source = 0 deg`

절차:

1. 먼저 `yaw0` 기준 녹음을 만듭니다.
2. 같은 source/playback 조건에서 mic만 `+30 deg`, `-30 deg`로 물리 회전시켜 각각 녹음합니다.
3. `yaw0` 녹음에 digital replay `+30`과 `-30`을 각각 적용합니다.
4. physical `+30`과 가장 비슷한 digital direction이 무엇인지 비교합니다.
5. physical `-30`도 같은 방식으로 비교합니다.

비교 지표:

- normalized feature cosine
- normalized feature MAE
- frozen L3 output MAE
- frozen L3 output MSE

실행 도구:

- `physical_calibration_tools.py compare-yaw-equivalence ...`

해석:

- physical `+30`이 digital `+30`보다 digital `-30`과 더 비슷하면 yaw 부호 정의가 뒤집힌 것입니다.
- feature는 비슷한데 L3 output이 크게 다르면 channel order 또는 convention mismatch 가능성이 높습니다.
- physical과 digital이 모두 크게 다르면 room repeatability, speaker placement, annotation frame, 변환기 설정을 다시 확인합니다.

## 6. room / playback stability 확인

목적:
orientation effect가 아니라 재생 조건 흔들림 때문에 성능 차이가 나는 상황을 막습니다.

1. 같은 조건을 최소 3회 반복합니다.
   같은 room, 같은 source 위치, 같은 gain, 같은 mic 위치에서 반복 녹음합니다.

2. 반복마다 아래를 확인합니다.
   길이(duration)가 거의 같은가
   네 채널 RMS가 비정상적으로 튀지 않는가
   clipping이 없는가
   source onset/offset이 반복마다 크게 흔들리지 않는가

3. 반복 간 차이가 너무 크면 먼저 세팅 문제를 해결합니다.
   speaker volume drift
   playback trigger timing drift
   recorder gain mismatch
   마이크 자세 또는 위치 변화

## 7. annotation sanity check

목적:
메타데이터 좌표계가 실제 recorded clip frame과 맞는지 확인합니다.

1. `metadata_dev/*.csv`의 azimuth/elevation은 반드시 `녹음된 clip의 좌표계` 기준이어야 합니다.
   Stage A digital replay에서는 raw recorded clip 자체는 고정이고, yaw replay가 후처리로 적용되므로 이 원칙이 중요합니다.

2. onset/offset은 실제 source activity와 맞아야 합니다.
   annotation이 수백 ms씩 밀려 있으면 policy/eval 비교가 모두 오염됩니다.

3. file naming과 manifest를 일치시킵니다.
   `clip_id`, wav filename, metadata filename, manifest row가 모두 같은 기준을 가져야 합니다.

## 8. 세션 로그에 반드시 남길 항목

각 recording session마다 아래를 기록합니다.

- 날짜 / 시간
- room_id
- mic_id
- recorder 모델
- sample rate / bit depth
- raw A-format 경로
- converted B-format 경로
- converter 이름과 버전
- `Position`
- `Microphone Rotation`
- output format
- `ambiX -> WXYZ reorder` 수행 여부
- source class
- source azimuth / distance / elevation
- repeat_id
- notes

권장 저장 위치:

- `calibration/notes.md`
- `manifests/clip_manifest.csv`
- `manifests/event_manifest.csv`

## 9. 본실험 시작 전 최종 통과 조건

아래 항목이 모두 만족될 때만 pilot/main evaluation으로 넘어갑니다.

1. AMBEO 원본 A-format과 실험용 B-format 파일이 분리 보관되어 있습니다.
2. 실험 입력 wav가 실제로 4채널 FOA이며 채널 슬롯이 `WXYZ`로 정리되어 있습니다.
3. `0 deg`, `+30 deg`, `-30 deg` sign check가 일관적입니다.
4. physical yaw와 digital yaw의 대응 관계가 정리되어 있습니다.
5. manifest와 metadata 좌표계가 recorded clip frame 기준으로 맞춰져 있습니다.
6. 반복 녹음 간 RMS/duration 차이가 허용 범위 안입니다.
7. frozen L3 기준으로 calibration pair 비교 시 명백한 convention mismatch가 보이지 않습니다.

## 10. 현재 ATI 파이프라인 기준 메모

- 현재 repo의 FOA rotation은 `W`를 고정하고 `XYZ`만 yaw로 회전시키는 방식입니다.
- external yaw 입력은 실시간 스트림이 아니라 `file_id별 yaw csv`를 읽는 offline 구조입니다.
- 따라서 지금 상태의 파이프라인은 `실시간 closed-loop control`보다는 `offline replay / paired evaluation`에 최적화되어 있습니다.
- real-time 실험을 하려면 streaming audio ingest, low-latency STFT, framewise yaw update, live output monitor를 별도로 붙여야 합니다.
