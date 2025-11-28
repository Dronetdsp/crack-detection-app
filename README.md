# 자율주행 배추 수확기 데이터 수집 및 분석 시스템
# Autonomous Cabbage Harvester Data Collection & Analysis System

## 프로젝트 개요 (Project Overview)

본 프로젝트는 자율주행 배추 수확기의 경로 추적 성능을 평가하고, 다양한 환경에서의 주행 데이터를 수집·분석하는 AI 기반 시스템입니다.

### 주요 기능 (Key Features)

- **다중 환경 테스트**: 배추밭, 일반 흙길, 포장도로
- **정밀 경로 추적**: 70mm 오차 범위 내 자율주행 제어
- **3D 환경 재현**: 3D Gaussian Splatting 기반 3D 모델링
- **AI 기반 분석**: 최신 딥러닝 기법을 활용한 주행 패턴 분석
- **시뮬레이션 우선**: 완벽한 시뮬레이션 검증 후 실제 환경 적용

## 시스템 요구사항 (System Requirements)

### 실험 조건 (Experimental Conditions)

#### 테스트 환경 (Test Environments)
1. **배추밭 환경** (Cabbage Field)
2. **일반 흙길** (Dirt Road)
3. **포장도로** (Paved Road)

#### 측정 파라미터 (Measurement Parameters)
- **구간 거리**: 20m
- **속도 구분**: 저속/중속/고속 (RPM 기준)
- **측정 포인트**: 1m, 3m, 5m, 7m, 10m
- **경로 오차 허용범위**: ±70mm
- **데이터 누적 오차**: 상위 5% 제외

## 설치 방법 (Installation)

### 1. Conda 환경 생성

```bash
# Conda 환경 생성
conda env create -f environment.yml

# 환경 활성화
conda activate autonomous-cabbage-harvester
```

### 2. 추가 의존성 설치

```bash
# 3D Gaussian Splatting 의존성
cd src/gaussian_splatting
git clone https://github.com/graphdeco-inria/gaussian-splatting --recursive
cd gaussian-splatting
pip install submodules/diff-gaussian-rasterization
pip install submodules/simple-knn
```

## 프로젝트 구조 (Project Structure)

```
crack-detection-app/
├── src/
│   ├── autonomous_control/      # 자율주행 제어 모듈
│   │   ├── path_tracker.py      # 경로 추적 알고리즘
│   │   ├── speed_controller.py  # RPM 기반 속도 제어
│   │   └── error_validator.py   # 70mm 오차 검증
│   ├── data_collection/         # 데이터 수집 시스템
│   │   ├── sensor_manager.py    # 센서 데이터 수집
│   │   ├── environment_config.py # 환경별 설정
│   │   └── measurement_points.py # 측정 포인트 관리
│   ├── visualization/           # 데이터 시각화
│   │   ├── realtime_display.py  # 실시간 모니터링
│   │   ├── analysis_plots.py    # 분석 차트 생성
│   │   └── dashboard.py         # 통합 대시보드
│   ├── simulation/              # 시뮬레이션 환경
│   │   ├── physics_engine.py    # 물리 엔진
│   │   ├── environment_sim.py   # 환경 시뮬레이션
│   │   └── ai_controller.py     # AI 기반 제어
│   ├── gaussian_splatting/      # 3D 재구성
│   │   ├── scene_capture.py     # 장면 캡처
│   │   ├── model_trainer.py     # 3DGS 학습
│   │   └── renderer.py          # 3D 렌더링
│   └── path_tracking/           # 경로 추적 AI
│       ├── neural_planner.py    # 신경망 기반 경로 계획
│       ├── lstm_tracker.py      # LSTM 경로 예측
│       └── transformer_model.py # Transformer 기반 제어
├── data/
│   ├── raw/                     # 원시 데이터
│   ├── processed/               # 전처리된 데이터
│   └── models/                  # 학습된 모델
├── configs/                     # 설정 파일
├── tests/                       # 테스트 코드
├── notebooks/                   # Jupyter 노트북
└── environment.yml              # Conda 환경 설정
```

## 사용 방법 (Usage)

### 1. 시뮬레이션 실행

```bash
python -m src.simulation.main --environment cabbage_field --speed low
```

### 2. 데이터 수집

```bash
python -m src.data_collection.main --config configs/experiment_config.yaml
```

### 3. 3D 모델링

```bash
python -m src.gaussian_splatting.main --input data/raw/images --output data/models/3dgs
```

### 4. 데이터 분석 및 시각화

```bash
python -m src.visualization.dashboard --data data/processed/
```

## 연구 팀 구성 (Research Team)

본 프로젝트는 세계적 수준의 연구진으로 구성되어 최신 AI 기술을 적용합니다:

- **자율주행 제어**: Model Predictive Control (MPC) + Deep Reinforcement Learning
- **경로 추적**: Vision Transformer + LSTM Hybrid Model
- **3D 재구성**: 3D Gaussian Splatting (SIGGRAPH 2023)
- **환경 인식**: YOLOv8 + Segment Anything Model (SAM)
- **데이터 분석**: Advanced Statistical Methods + ML Ensemble

## 기술 스택 (Technology Stack)

- **AI/ML**: PyTorch, Transformers, Ultralytics YOLO
- **3D Vision**: 3D Gaussian Splatting, Open3D, VTK
- **Control**: Robotics Toolbox, Control Systems Library
- **Simulation**: PyBullet, OpenAI Gym
- **Visualization**: Plotly, Matplotlib, WandB
- **Data Processing**: NumPy, Pandas, SciPy

## 라이센스 (License)

MIT License

## 문의 (Contact)

프로젝트 관련 문의사항은 이슈를 통해 남겨주세요.
