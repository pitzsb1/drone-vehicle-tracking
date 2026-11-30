# 실험 설정

- 하드웨어 · Apple M5, 16 GiB, macOS-27.2.1-arm64-arm-64bit-Mach-O, Apple MPS와 CPU.
- 버전 · Python 3.13.13, PyTorch 2.15.0, Ultralytics 8.4.220, OpenCV 5.0.0, NumPy 2.3.5, TrackEval 1.3.0, lap 0.5.14.
- split · Train 24개, 프로젝트 Validation 6개, 공식 Test 20개. Test는 16,592장과 DET 박스 375,884개입니다.
- 학습 · 공식 COCO YOLO11s 초기화, 6,000장, 10 epoch, MPS, batch 4, 640px, workers 0, amp off, seed 42. Validation subset에서 선택한 best.pt를 고정했습니다.
- 검출 · imgsz 640, class-aware NMS IoU 0.7, confidence floor 0.001, max_det 300, batch 4, FP32. Pretrained COCO 2/7/5 → UAVDT Car/Truck/Bus 0/1/2.
- 추적 · Phase 3에서 사용한 ByteTrack 기본값과 시퀀스별 초기화, 클래스별 독립 연결.
- CMC · Phase 4 차량 마스크·Shi–Tomasi·전후 LK·RANSAC partial affine, XYAH 상태 훅, 원본 픽셀 좌표 유지. 실패 시 단위 행렬.
- 평가 · Ultralytics AP와 TrackEval HOTA/CLEAR/Identity. 추적 통합은 라이브러리 combine_sequences를 사용했습니다. Ignore 프로토콜 차이는 final_evaluation_summary.md에 있습니다.
- 벤치마크 · Test M0203 프레임 1–120, 동일 이미지·batch, 워밍업 한 배치, 영상 저장과 그림 제외. 병행 작업은 제공된 환경값만 기록했습니다.

파일별 SHA-256, 세부 설정은 outputs/06_evaluation/frozen_test_configuration.json에 기록했습니다.
