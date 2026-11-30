# 재현 방법

1. 프로젝트 루트에서 기존 Anaconda Python 환경과 requirements.txt의 고정 Ultralytics를 사용합니다. 이 실행에서 TrackEval 1.3.0과 lap 0.5.14는 별도 Python 패키지 경로에 설치했습니다. 환경과 기존 가중치를 유지하고 두 패키지가 커널에서 import되는지 확인합니다.
   기존 Anaconda 환경에 설치본을 덮어쓰지 않으려면 다음 경로를 커널 실행 환경에 추가할 수 있습니다.

   ```bash
   python -m pip install --no-deps --target .local-deps trackeval==1.3.0 lap==0.5.14
   PYTHONPATH="$PWD/.local-deps${PYTHONPATH:+:$PYTHONPATH}" jupyter notebook notebooks/06_performance_evaluation.ipynb
   ```

2. data/uavdt에 두 원본 ZIP, 추출 JPEG, 동봉 GT 및 평가 스크립트가 필요합니다. notebooks/00–05의 산출물이 이미 있으면 기존 파일을 그대로 사용합니다. 공식 COCO yolo11s.pt와 Validation에서 선택한 best.pt를 준비합니다.
3. notebooks/06_performance_evaluation.ipynb를 Jupyter에서 Cell 01부터 순서대로 실행합니다. Apple Silicon의 MPS 계산이 확인돼야 검출이 진행됩니다. 전체 추론 전후 GPU를 동기화하며 CPU로 자동 전환하지 않습니다.
4. 중단 시 같은 파일과 설정으로 Cell 01부터 실행합니다. outputs/06_evaluation/test_pretrained_cache 및 test_detection_cache의 시퀀스 파일 키가 일치할 때 재사용합니다. 각 NPZ의 boxes는 xyxy/confidence/class_id 순이며 offsets[i]:offsets[i+1]가 i번째 프레임의 행입니다. frame_ids, nms_count, seconds도 저장됩니다. 두 추적 폴더는 CSV/MOT·CMC 변환의 해시와 설정 stamp를 확인합니다.
5. test_evaluation_progress.log에 완료 시퀀스와 ETA가 기록됩니다. final_project_validation.csv 및 Test/Validation 구분 표로 결과를 확인합니다. 새로운 모델 선택은 Train 또는 Validation으로 한정합니다.

현재 준비된 캐시와 평가는 상대 경로로 탐색됩니다. 결과 검증용 SHA-256은 frozen_test_configuration.json 및 test_detection_cache_index.csv에 보관됩니다.

폴더명을 변경하기 전에 Jupyter 서버와 커널을 종료하고, 변경 후 새 프로젝트 루트에서 다시 시작합니다. 프로젝트 안에 별도 가상환경을 만든 경우 새 경로에서 재생성하고 커널을 선택합니다. 외부 Anaconda 커널은 해당 Python 실행 파일이 같은 위치에 있으면 계속 사용할 수 있습니다.

기존 학습을 재개할 때는 검출 노트북의 마지막 코드 셀에 있는 예시처럼 현재 프로젝트의 subset YAML과 학습 디렉터리를 `data`, `save_dir`로 지정합니다. 기존 `args.yaml`, 실행 로그 및 저장된 셀 출력에는 실행 당시 경로가 남아 있습니다.
