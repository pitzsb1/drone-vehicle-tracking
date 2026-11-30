# 인도적 위기 대응을 위한 드론 영상 기반 차량 추적 및 이동 궤적 분석 시스템

YOLO11s와 ByteTrack으로 드론 영상 속 차량을 검출·추적하고, 카메라 움직임을 보정해 차량 궤적과 통행 흐름을 분석하는 시스템

<img width="1620" height="1350" alt="image" src="https://github.com/user-attachments/assets/33bd1f8f-f786-4c33-a3e5-62601fe75c45" />
UAVDT 검증 영상 M0402의 차량 궤적, 관측 밀집도, 가상 기준선 통과를 한 화면에서 비교한 결과.

# 1. 프로젝트 개요

## 1.1. 기본 정보

- 프로젝트 제목 : 인도적 위기 대응을 위한 드론 영상 기반 차량 추적 및 이동 궤적 분석 시스템
- 작성일자 : 2026년 11월 30일
- 학번 / 이름 : 20252417 / 최은혜
- Task 종류 : 객체 검출, 다중 객체 추적, 차량 이동 궤적 및 통행 흐름 분석
- 키워드 : `UAVDT`, `YOLO11s`, `ByteTrack`, `Camera Motion Compensation`, `OpenCV`, `TrackEval`

## 1.2. 프로젝트 요약

- 문제 정의 : 드론 영상에서 승용차·트럭·버스의 위치와 이동 궤적을 파악하고자 했다. 항공 영상에서는 원거리 차량이 작게 보이고 가림이 자주 발생하며, 드론 자체의 움직임도 영상 속 차량 위치 변화에 영향을 준다.
- 핵심 방법 : UAVDT로 미세조정한 YOLO11s의 검출 결과를 ByteTrack으로 연결했다. 배경 특징점으로 추정한 카메라 움직임을 추적에 반영하고, 추적 결과에서 궤적과 프레임별 차량 점유율, 가상 기준선 통과 건수를 산출했다.
- 주요 결과 : UAVDT 공식 테스트 20개 시퀀스에서 미세조정 후 검출 mAP@0.50은 12.94%에서 25.37%로 향상됐다. 카메라 움직임 보정 적용 후 추적 HOTA는 46.70%에서 47.01%로 상승했고, ID 전환은 **1,387건에서 1,307건**으로 감소했다.

# 2. 서론 및 배경

## 2.1. 배경

- 문제 정의 : 영상에서 차량 위치를 프레임별로 검출하는 것만으로는 같은 차량이 어디로 이동했는지 알기 어렵다. 드론이 이동하거나 회전하면 정지한 차량도 영상 좌표상 움직이는 것처럼 보일 수 있어, 검출·추적과 함께 카메라 움직임을 고려해야 한다.
- 제안 배경 : 인도적 위기 상황에서 도로의 차량 이동 흐름을 파악하는 데 드론 영상을 활용할 수 있다는 점에서 출발했다. 구현과 정량 검증에는 주석이 제공되는 UAVDT의 일반 교통 영상을 사용했다. 

## 2.2. 기여점

- 기존 프로젝트와의 차별성 및 기여점 : 참고 프로젝트에서 조사한 야간 적외선 보행자 검출·추적 구조를 주간·야간 항공 교통 영상의 다중 차량 문제에 맞게 재설계했다. 동일한 테스트 데이터에서 사전학습 모델과 미세조정 모델을 비교하고, 동일한 검출 결과를 사용해 카메라 움직임 보정의 추적 효과를 따로 측정했다. 추적 결과를 차량별 궤적과 방향별 통과 건수로 변환해 영상 수준의 분석까지 연결했다. 

# 3. 방법론

## 3.1. 시스템 아키텍처

- 파이프라인 : UAVDT의 프레임과 주석을 정리하고 YOLO11s로 차량을 검출한다. 검출 박스는 시퀀스와 차량 클래스별로 ByteTrack에 입력한다. 보정 실험에서는 인접 프레임의 배경 움직임을 추정해 추적 상태에 반영한다. 추적 ID별 박스 중심을 시간순으로 연결해 궤적을 만들고, 차량 점유율과 기준선 통과 건수를 계산한다.

```mermaid
flowchart LR
    A["UAVDT 프레임과 주석"] --> B["시퀀스 분할과 YOLO 라벨 변환"]
    B --> C["YOLO11s 차량 검출"]
    C --> D["ByteTrack 기본 추적"]
    C --> E["ByteTrack과 카메라 움직임 보정"]
    D --> F["추적 지표 비교"]
    E --> F
    D --> G["궤적과 통행 흐름 분석"]
    E --> G
    C --> H["검출 성능 평가"]
```

<img width="1620" height="432" alt="image" src="https://github.com/user-attachments/assets/6ca06d2c-9dff-449d-a9be-994043eb7e1c" />

## 3.2. 모델 및 핵심 알고리즘

- 사용 모델명 : COCO 사전학습 YOLO11s, UAVDT 미세조정 YOLO11s, ByteTrack.
- 핵심 알고리즘 및 메커니즘 :
  - **차량 검출** — COCO 사전학습 가중치로 초기화한 YOLO11s를 UAVDT의 승용차·트럭·버스 3개 클래스로 미세조정했다. 추론 후 클래스별 비최대 억제(NMS)로 중복 검출을 정리했다.
  - **다중 객체 추적** — ByteTrack으로 높은 신뢰도의 검출을 먼저 연결하고, 연결되지 않은 트랙에는 낮은 신뢰도 검출도 활용했다. 시퀀스마다 추적기를 초기화하고 클래스별로 독립적으로 연결했다. 
  - **카메라 움직임 보정(CMC)** — 검출된 차량 영역을 마스킹하고 배경의 Shi–Tomasi 특징점을 Lucas–Kanade 광류로 추적했다. 전방·역방향 추적이 일치하는 점에서 RANSAC으로 부분 아핀 변환을 추정해 ByteTrack의 칼만 필터 상태에 반영했다. 변환 추정에 실패하면 단위 행렬을 사용했다.
  - **궤적 및 통행 분석** — 추적 ID별 박스 중심을 시간순으로 정렬했다. 기준 프레임에 정렬한 좌표를 사용해 가상 기준선의 방향별 통과를 집계하고, 프레임별 차량 수와 박스 합집합의 면적 비율로 관측 밀집도를 요약했다.
- 알고리즘 그림 파일 — 차량 마스킹과 배경 특징점 예시.
<img width="1560" height="520" alt="image" src="https://github.com/user-attachments/assets/cd48e867-6268-4da5-ac63-496d2c9d39ea" />

- 참고 프로젝트 대비 수정 사항 : Haar 특징과 AdaBoost 기반 보행자 검출을 YOLO11s 기반 차량 검출로, 색상 히스토그램 기반 파티클 필터를 ByteTrack 기반 다중 객체 추적으로 바꿨다. 항공 영상의 특성을 반영해 카메라 움직임 보정과 영상 좌표 기반 궤적 분석을 추가했다.

## 3.3. 입출력 인터페이스

- 입력 데이터 형태 : 시퀀스별로 정렬된 UAVDT 컬러 JPEG 프레임과 검출·추적 주석. YOLO11s의 입력 크기 설정은 `imgsz=640`이다.
- 최종 출력 형태 : 프레임별 바운딩 박스 좌표, 차량 클래스, 검출 신뢰도, 추적 ID를 CSV 또는 MOT 형식으로 저장한다. 차량 궤적, 관측 밀집도, 기준선 통과 건수는 CSV·그래프·시연 영상으로 출력한다.

# 4. 개발 환경

## 4.1. 데이터셋

- 데이터셋 이름 : UAVDT-Benchmark-M.
- 데이터셋 출처 : Du 외 연구진의 UAVDT 공식 배포 페이지. 
- 데이터 규모 : 50개 시퀀스, 이미지 40,735장, 검출 바운딩 박스 798,795개. 영상과 주석·평가 도구의 원본 ZIP 두 개는 합계 약 7.04GB다.
- 데이터 특징 : 승용차, 트럭, 버스의 바운딩 박스와 차량 추적 ID를 제공한다. 전체 검출 주석 중 승용차가 94.60%, 트럭이 3.14%, 버스가 2.26%를 차지한다.
- 데이터 분할 비율 (Train / Val / Test) : 시퀀스 기준 24 / 6 / 20개(48% / 12% / 40%). 이미지 기준 18,894 / 5,249 / 16,592장이다. 공식 테스트 시퀀스를 고정하고, 학습 분할에서 6,000장을 추출해 미세조정에 사용했다.
- 전처리 및 증강 : 바운딩 박스를 YOLO 정규화 좌표로 변환하고 이미지와 라벨의 대응 및 분할 간 시퀀스 중복 여부를 검증했다. 학습에 `imgsz=640`, HSV 색상 변환, 좌우 반전 설정을 적용했다. 최종 학습 로그에서 Mosaic은 학습 시작 시 비활성화됐다.

## 4.2. 실행 환경

- 개발 언어 및 프레임워크 : Python 3.13.13, PyTorch 2.15.0, Ultralytics 8.4.220, Jupyter Notebook.
- 라이브러리 : OpenCV 5.0.0, NumPy 2.3.5, pandas, Matplotlib, TrackEval 1.3.0, lap 0.5.14.
- 연산 환경 : Apple M5, 메모리 16GiB, macOS. 검출 모델의 학습 및 추론에는 Apple MPS를 사용했다.

# 5. 실험 및 결과

## 5.1. 실험 설정

- 평가 지표 : 검출은 Precision, Recall, mAP@0.50, mAP@0.50:0.95를 사용했다. 추적은 HOTA, IDF1, MOTA, ID 전환 건수를 사용했다. 처리 속도는 동일 영상 120프레임의 FPS로 측정했다.
- 평가 조건 : 검증 데이터에서 선택한 `best.pt`를 고정한 뒤 공식 테스트 20개 시퀀스에서 평가했다. 검출 지표는 Ultralytics로, 추적 지표는 TrackEval로 계산했다. 속도 측정에서는 워밍업을 거쳤으며 영상 저장과 그래프 생성을 제외했다.

| 항목 | 설정값 |
|---|---|
| Epoch | 10 |
| Batch Size | 4 |
| Optimizer / Learning Rate | AdamW / 초기 학습률 0.001429 (`optimizer=auto`에서 선택) |
| 입력 해상도 | `imgsz=640` |
| 학습 소요 시간 | 기록된 학습 경과 약 1시간 51분. 시스템 절전 시간을 포함한 시작~종료 간격은 약 4시간 18분 |
| 기타 | Seed 42, AMP 비활성화, NMS IoU 0.7, 검출 신뢰도 하한 0.001, 프레임당 최대 300개 검출 |

## 5.2. 성능 평가

- 결과 요약 : 공식 테스트 이미지 16,592장에서 미세조정 후 mAP@0.50은 **12.43%p**, mAP@0.50:0.95는 **7.46%p** 향상됐다. 추적에서는 CMC 적용 후 HOTA와 IDF1이 상승했으며 MOTA는 소폭 하락했다.

**차량 검출 — 공식 테스트 20개 시퀀스**

| 모델 | Precision | Recall | mAP@0.50 | mAP@0.50:0.95 | 비고 |
|---|---:|---:|---:|---:|---|
| 베이스라인 | 24.17% | 18.03% | 12.94% | 6.47% | COCO 사전학습 YOLO11s |
| 최종 검출 모델 | 37.32% | 32.37% | 25.37% | 13.93% | UAVDT 미세조정 YOLO11s |

**다중 객체 추적 — 동일 미세조정 검출 결과 사용**

| 모델 | HOTA | IDF1 | MOTA | ID 전환 |
|---|---:|---:|---:|---:|
| ByteTrack | 46.70% | 59.59% | 39.11% | 1,387건 |
| ByteTrack + CMC | 47.01% | 60.33% | 39.05% | 1,307건 |

- 처리 속도 : 테스트 M0203의 동일 120프레임에서 검출 단독 **39.10 FPS**, 검출과 ByteTrack **42.11 FPS**, 검출과 ByteTrack·CMC **34.37 FPS**를 기록했다. 각 값은 짧은 구간에서 별도로 측정했으며 실행별 검출 시간 차이가 포함된다.
- 학습 그래프 — Epoch별 손실 및 검증 지표.
<img width="2160" height="1141" alt="image" src="https://github.com/user-attachments/assets/5b2adb75-9671-4414-8456-b3bce758cdd2" />

- 최종 평가 그래프 — 테스트 데이터의 미세조정 전후 검출 성능과 CMC 적용 전후 추적 성능.
<img width="1485" height="945" alt="image" src="https://github.com/user-attachments/assets/6b981e9a-3c45-4108-bdd4-d6f99538c654" />
<img width="1755" height="1080" alt="image" src="https://github.com/user-attachments/assets/f15c8c7a-8ca6-4c29-ae17-5d19ae3f3815" />

## 5.3. 결과 예시

- **차량 검출** — 공식 테스트 프레임의 정답 박스와 모델 검출 결과를 비교했다.
<img width="1890" height="1215" alt="image" src="https://github.com/user-attachments/assets/e631b9e4-20e2-45e3-b6c0-ed903939bfd5" />

- **차량 추적** — 공식 테스트 영상에서 추적 ID를 표시해 기본 ByteTrack과 CMC 적용 결과를 비교했다.
<img width="1755" height="810" alt="image" src="https://github.com/user-attachments/assets/0ed93652-b2d6-41e2-b73e-d95c6a21634a" />

- **궤적 및 통행 분석** — 검증 시퀀스 M0402에서 기준선이 유효한 275프레임을 비교했다. 기본 추적과 CMC 추적 모두 11건의 통과를 집계했고, 동일 규칙을 MOT 주석에 적용한 참조값은 12건이었다. 
<img width="1620" height="1350" alt="image" src="https://github.com/user-attachments/assets/d32ec9a3-7e34-4300-a871-7eef58e17f53" />

# 6. 분석 및 고찰

## 6.1. 목표 달성도

제안 단계에서 확인한 기능 목표를 기준으로 비교했다. 프로젝트 구현과 공식 테스트 20개 시퀀스 평가를 완료했으며, 최종 평가 노트북의 검증 항목 27개를 모두 통과했다.

| 목표 | 제안 단계 목표 | 최종 결과 | 달성 여부 |
|---|---|---|---|
| 차량 검출 | 항공 영상에서 차량 3종 검출 및 성능 검증 | 미세조정 후 테스트 mAP@0.50 25.37%, 베이스라인 대비 +12.43%p | 달성 |
| 다중 차량 추적 | 차량별 ID 유지 및 보정 효과 검증 | CMC 적용 후 HOTA +0.31%p, ID 전환 80건 감소 | 달성 |
| 궤적 및 통행 분석 | 차량별 궤적과 통행 흐름 시각화 | 검증 영상 3개에서 궤적·점유 분석. M0402 유효 구간에서 통과 11건, 주석 참조 12건 | 달성 |

## 6.2. 이슈 사항 및 해결 과정

- **트럭 검출 누락** : 승용차에 주석이 집중되어 있고, 원거리나 가림이 있는 차량은 영상에서 식별하기 어렵다. UAVDT 미세조정으로 전체 검출 성능은 개선됐으나, 공식 테스트에서 트럭 재현율은 **12.63%**, AP@0.50:0.95는 **2.30%**에 그쳤다.
- **시퀀스별로 다른 카메라 보정 효과** : 배경 특징점의 분포, 가림, 원근 차이 등은 단일 아핀 변환의 정확도를 떨어뜨릴 수 있다. 차량 영역 마스킹과 RANSAC을 적용하고, 추정에 실패한 25개 프레임 쌍에는 단위 행렬을 사용했다. CMC 적용 후 HOTA는 20개 시퀀스 중 16개에서 상승하고 4개에서 하락했다. 전체 ID 전환은 줄었으나 오검출은 1,034건 늘어 MOTA가 0.06%p 하락했다.

## 6.3. 한계점 및 향후 개선 방향

- 한계점 : 미세조정에 전체 학습 분할 중 6,000장과 10 epoch를 사용했다. 테스트는 공식 분할에서 진행했고, 지표는 Ultralytics 및 TrackEval로 산출했다. UAVDT 공식 MATLAB 평가 점수는 산출 범위에서 제외했다. 차량 궤적과 점유율은 영상 좌표를 기준으로 하며, 현장 거리·속도나 실제 정체 검증에는 공간 보정과 별도의 참조 데이터가 필요하다. 실제 분쟁 환경과 대피 경로의 안전성도 추가 검증이 필요한 범위다.
- 향후 개선 방향 : 전체 학습 분할을 활용하고 소수 클래스 샘플링을 비교한다. 배경 특징점 품질이나 변환 신뢰도에 따라 CMC 적용 여부를 결정하고, 긴 영상에서는 기준 프레임을 갱신해 누적 오차를 줄인다. 여러 영상의 통과 건수를 별도 참조값과 비교해 집계의 정확도를 검증한다.

## 6.4. 느낀 점

- 프로젝트를 통해 배운 점 : 검출 성능이 개선돼도 차량 ID 유지나 통과 건수가 같은 폭으로 개선되지는 않았다. 특히 카메라 보정 후 ID 전환은 줄었지만 오검출이 늘어 지표별 변화 방향이 달랐다. 이 차이를 확인하면서 검출, 추적, 통행 분석을 각각의 목표에 맞는 지표와 사례로 검증하는 과정이 중요하다는 점을 배웠다.

# 7. 실행 방법

## 7.1. 설치

```bash
git clone https://github.com/pitzsb1/drone-vehicle-tracking.git
cd drone-vehicle-tracking
python -m pip install -r requirements.txt
python -m pip install trackeval==1.3.0 lap==0.5.14
```

- 실행 전 현재 작업본에 있는 `notebooks/`, `src/`, `data/splits/`가 준비되어 있는지 확인한다. 최종 실험은 로컬 작업본 기준이며, 해당 파일과 가중치가 필요한 경우 로컬 작업본에서 준비한다. [drone-vehicle-tracking 저장소](https://github.com/pitzsb1/drone-vehicle-tracking)

[README](../README.md)와 [재현 가이드](../docs/reproduction_guide.md)에서 디렉터리 구조와 실험 환경을 확인할 수 있다.

## 7.2. 데이터 준비

- UAVDT 공식 배포 페이지에서 `UAV-benchmark-M.zip`과 `UAV-benchmark-MOTD_v1.0.zip`을 내려받아 `data/uavdt/`에 둔다.
- 영상은 `data/uavdt/extracted/UAV-benchmark-M/<시퀀스 ID>/`, 주석과 동봉 평가 도구는 `data/uavdt/annotations/UAV-benchmark-MOTD_v1.0/`에 배치한다. [UAVDT 공식 다운로드](https://sites.google.com/view/daweidu/projects/uavdt)

## 7.3. 학습 및 추론

```bash
# 데이터 확인 및 전처리
jupyter notebook notebooks/00_data_overview.ipynb
jupyter notebook notebooks/01_data_preprocessing.ipynb

# 차량 검출 모델 학습 및 검증 추론
jupyter notebook notebooks/02_vehicle_detection.ipynb

# 추적, 카메라 움직임 보정, 궤적 분석
jupyter notebook notebooks/03_multi_object_tracking.ipynb
jupyter notebook notebooks/04_camera_motion_compensation.ipynb
jupyter notebook notebooks/05_trajectory_analysis.ipynb

# 공식 테스트 20개 시퀀스 최종 평가
jupyter notebook notebooks/06_performance_evaluation.ipynb
```

- 위 명령은 각 단계의 노트북을 연다. 프로젝트 루트에서 실행한 뒤, 각 노트북의 셀을 위에서부터 순서대로 실행한다. 최종 평가 노트북은 Apple Silicon MPS와 고정 가중치를 사용한다. 
- 학습된 가중치 : 최종 모델은 `02_vehicle_detection.ipynb`를 실행해 생성하거나 기존 로컬 가중치를 사용한다. 
- 사전학습 가중치 : [사전학습 가중치 디렉터리](../models/pretrained/)의 로컬 파일 `yolo11s.pt`

## 7.4. 프로젝트 구조

```text
drone-vehicle-tracking/
├── data/
│   ├── uavdt/           # UAVDT 원본 영상, 주석, 평가 도구
│   ├── splits/          # 시퀀스 단위 학습·검증·테스트 분할
│   └── processed/yolo/  # 변환된 YOLO 데이터
├── docs/                # 실험 설정, 재현 방법, 결과 요약
├── models/              # 사전학습 및 미세조정 가중치
├── notebooks/           # 00 데이터 확인부터 06 최종 평가까지
├── outputs/             # 단계별 지표, 그림, 영상
├── reports/             # 제안서, 중간·최종·참고 보고서
├── src/                 # ByteTrack 연동 및 카메라 움직임 보정 코드
├── requirements.txt
└── README.md
```

# 8. 수행 과정

## 8.1. 변경 사항

- 변경 전 : 초기 참고 프로젝트에서는 야간 적외선 영상의 보행자 검출·추적 방법을 조사했다. 적용 단계에서 YOLOv8과 Faster R-CNN, DeepSORT와 ByteTrack 등을 후보로 검토했다.
- 변경 후 : UAVDT를 실험 데이터로 확정하고, 승용차·트럭·버스를 대상으로 YOLO11s와 ByteTrack을 사용했다. 카메라 움직임 보정과 차량 궤적·통행 흐름 분석을 추가했다.
- 변경 사유 : UAVDT에서 차량 검출과 추적에 필요한 주석 및 테스트 분할을 확보할 수 있었다. 이동 카메라로 촬영한 영상의 특성을 고려해 카메라 움직임 보정의 효과도 평가 범위에 포함했다.

## 8.2. 실제 수행 일정

저장소 커밋, 데이터 파일 및 실험 산출물에서 확인되는 완료 시점을 기준으로 표시했다.

```mermaid
gantt
    title 프로젝트 실제 수행 일정
    dateFormat YYYY-MM-DD
    axisFormat %m/%d

    section 설계 및 데이터 준비
    참고 프로젝트 분석 보고서 기록 : milestone, done, ref, 2026-09-22, 0d
    UAVDT 영상과 주석 확보 : milestone, done, data, 2026-09-22, 0d

    section 개발 및 실험
    데이터 전처리와 YOLO11s 학습 및 검증 : done, det, 2026-11-29, 1d
    ByteTrack 추적과 카메라 움직임 보정 : done, mot, 2026-11-29, 1d
    궤적과 통행 분석 및 공식 테스트 평가 : done, eval, 2026-11-29, 1d

    section 최종 보고
    최종 결과 정리 및 보고서 작성 : done, report, 2026-11-30, 1d
```

# 9. 참고 문헌

- 논문 : Du 외, *The Unmanned Aerial Vehicle Benchmark: Object Detection and Tracking*, ECCV 2018. [논문 PDF](https://openaccess.thecvf.com/content_ECCV_2018/papers/Dawei_Du_The_Unmanned_Aerial_ECCV_2018_paper.pdf)
- 논문 : Zhang 외, *ByteTrack: Multi-Object Tracking by Associating Every Detection Box*, ECCV 2022. [논문 PDF](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136820001.pdf)
- 참고 프로젝트 : *야간 적외선 카메라를 이용한 객체 검출 및 추적*, 2015. [ScienceON 논문 정보](https://scienceon.kisti.re.kr/srch/selectPORSrchArticle.do?cn=JAKO201507158233947&SITE=CLICK)
- 오픈소스 저장소 : [Ultralytics](https://github.com/ultralytics/ultralytics) · [ByteTrack](https://github.com/FoundationVision/ByteTrack) · [TrackEval](https://github.com/JonathonLuiten/TrackEval)
- 데이터셋 출처 : [UAVDT 공식 배포 페이지](https://sites.google.com/view/daweidu/projects/uavdt)
