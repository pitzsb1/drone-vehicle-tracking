# 인도적 위기 대응을 위한 드론 영상 기반 차량 추적 및 이동 궤적 분석 시스템

프로젝트 기본 구현과 공식 Test 전체 20개 시퀀스 평가 상태는 **완료**입니다. 최종 노트북의 검증 27/27개가 통과했습니다.

## 공식 Test 검출

| 지표 | Pretrained | Fine-tuned | 변화 |
| --- | --- | --- | --- |
| precision | 24.17% | 37.32% | +13.16 pp |
| recall | 18.03% | 32.37% | +14.35 pp |
| map50 | 12.94% | 25.37% | +12.43 pp |
| map50_95 | 6.47% | 13.93% | +7.46 pp |

## 공식 Test 영상의 추적 평가

| 지표 | Baseline | CMC | 변화 |
| --- | --- | --- | --- |
| HOTA | 46.70% | 47.01% | +0.31 pp |
| DetA | 40.39% | 40.42% | +0.03 pp |
| AssA | 54.43% | 55.12% | +0.69 pp |
| IDF1 | 59.59% | 60.33% | +0.74 pp |
| MOTA | 39.11% | 39.05% | -0.06 pp |
| ID_switches | 1387 | 1307 | -80 |
| FP | 80365 | 81399 | +1034 |
| FN | 125835 | 125088 | -747 |

추적 수치는 Phase 3·4와 동일한 TrackEval 방식으로 산출했습니다. Validation의 검출·추적 수치와는 별도의 Test 측정값입니다.

## 연구 질문

RQ1. 고정 Test 16,592장에서 Fine-tuned mAP50–95는 13.93%이고 Pretrained 대비 +7.46%p였습니다. Truck AP50–95는 2.30%, Recall은 12.63%였습니다.

RQ2. CMC의 통합 HOTA 변화는 +0.31%p, ID Switches 변화는 -80건입니다. HOTA는 16개 시퀀스에서 상승하고 4개에서 하락했으며 0개에서 같았습니다. 최대 변화는 M0601 +3.91%p, 최소 변화는 M0203 -1.55%p였습니다. 추정된 카메라 움직임과 성능 변화의 관계는 탐색적입니다.

RQ3. Validation의 기존 추적 결과에서 궤적, 프레임별 점유, 가상 기준선 통과를 계산했습니다. M0402의 유효 275프레임에서 Baseline과 CMC는 각각 11건, 같은 규칙의 MOT 주석 참조는 12건이었습니다. 분석 단위는 영상 픽셀과 주석 기반 관측 사건입니다.

## 재현성과 범위

실행 경과 16.76분. CMC fallback 25/16,572쌍. 동일 120프레임 실측 FPS는 Detection 39.10, +ByteTrack 42.11, +CMC 34.37입니다.

공식 MATLAB DET 및 MOT 점수는 미산출입니다. 공식 Ignore 시퀀스 목록을 적용한 TrackEval 민감도만 별도로 산출했습니다. UAVDT 일반 교통에서의 평가이며 실제 분쟁 환경 및 대피 경로의 안전성은 이 연구의 측정 범위 밖입니다.

- [실험 설정](experiment_configuration.md)
- [재현 방법](reproduction_guide.md)
- [한계 및 후속 연구](limitations_and_future_work.md)
- [최종 보고서](../reports/cv-final-report.md)
- 로컬 최종 평가 결과 파일 `outputs/06_evaluation/final_evaluation_summary.md`
