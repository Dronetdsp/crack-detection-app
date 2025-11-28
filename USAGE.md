# 사용 가이드 (Usage Guide)

## 빠른 시작 (Quick Start)

### 1. 환경 설정

```bash
# Conda 환경 생성 및 활성화
conda env create -f environment.yml
conda activate autonomous-cabbage-harvester

# 패키지 설치
pip install -e .
```

### 2. 기본 시뮬레이션 실행

```bash
# 배추밭 환경, 저속 주행
python main.py --environment cabbage_field --speed low --duration 100

# 포장도로 환경, 고속 주행
python main.py --environment paved_road --speed high --duration 100
```

## 상세 사용법

### 명령행 인자

```bash
python main.py [OPTIONS]

Options:
  --config PATH          설정 파일 경로 (default: configs/experiment_config.yaml)
  --environment ENV      테스트 환경 [cabbage_field|dirt_road|paved_road]
  --speed SPEED          속도 수준 [low|medium|high]
  --duration SECONDS     시뮬레이션 시간 (초)
  --output DIR          결과 저장 디렉토리
```

### 환경별 테스트

#### 배추밭 (Cabbage Field)
- 표면: 울퉁불퉁한 토양
- 마찰계수: 0.65
- 거칠기: 높음
- 장애물: 배추, 고랑

```bash
python main.py --environment cabbage_field --speed low
```

#### 일반 흙길 (Dirt Road)
- 표면: 다져진 토양
- 마찰계수: 0.75
- 거칠기: 중간
- 장애물: 돌, 움푹 패인 곳

```bash
python main.py --environment dirt_road --speed medium
```

#### 포장도로 (Paved Road)
- 표면: 아스팔트
- 마찰계수: 0.85
- 거칠기: 낮음
- 장애물: 없음

```bash
python main.py --environment paved_road --speed high
```

### 속도 프로파일

| 수준 | RPM | 목표 속도 | 설명 |
|------|-----|-----------|------|
| low | 800 | 0.5 m/s | 저속 정밀 주행 |
| medium | 1200 | 1.0 m/s | 중속 균형 주행 |
| high | 1800 | 1.5 m/s | 고속 효율 주행 |

## 결과 분석

### 출력 파일

시뮬레이션 후 다음 파일들이 생성됩니다:

```
data/results/
├── sensor_data.hdf5          # 원시 센서 데이터
├── sensor_data_stats.json    # 센서 데이터 통계
├── measurements_detailed.csv # 상세 측정 데이터
├── measurements_summary.csv  # 구간별 요약
├── measurements_points.csv   # 측정 포인트 통계
└── measurements_validation.json # 성능 검증 결과
```

### 성능 지표

#### 1. 경로 추적 정확도
- **목표**: 평균 횡방향 오차 < 70mm
- **측정**: 전체 주행 구간의 평균/최대 오차
- **합격 기준**: 95% 이상이 ±70mm 이내

#### 2. 속도 제어
- **목표**: 목표 RPM ±10% 유지
- **측정**: RPM 및 속도 변동성
- **합격 기준**: 안정적인 속도 유지

#### 3. 측정 포인트 데이터
- **포인트**: 1m, 3m, 5m, 7m, 10m
- **측정 항목**: 횡방향 오차, 속도, 조향각
- **통계**: 평균, 표준편차, 최대/최소값

## 고급 기능

### 1. 커스텀 설정

`configs/experiment_config.yaml` 파일을 수정하여 다양한 파라미터 조정:

```yaml
path_tracking:
  lookahead_distance: 2.0  # 전방 주시 거리
  max_lateral_error: 0.07  # 최대 허용 오차 (m)

measurement:
  section_length: 20  # 구간 길이 (m)
  measurement_points: [1, 3, 5, 7, 10]  # 측정 포인트
```

### 2. 3D 환경 재구성

```bash
# 3D Gaussian Splatting 데이터 수집
python -m src.gaussian_splatting.main \
    --input data/raw/images \
    --output data/models/3dgs

# 학습
python -m src.gaussian_splatting.model_trainer \
    --data data/models/3dgs \
    --output data/models/trained
```

### 3. AI 모델 학습

```bash
# Transformer 모델 학습
python -m src.path_tracking.transformer_model \
    --train-data data/processed/training.h5 \
    --epochs 100
```

## 데이터 분석 예제

### Python 스크립트

```python
import pandas as pd
import matplotlib.pyplot as plt

# 측정 데이터 로드
df = pd.read_csv('data/results/measurements_detailed.csv')

# 횡방향 오차 분석
errors = df['lateral_error_mm']
print(f"Mean error: {errors.mean():.2f}mm")
print(f"Max error: {errors.max():.2f}mm")
print(f"Within 70mm: {(abs(errors) <= 70).sum() / len(errors) * 100:.1f}%")

# 시각화
plt.figure(figsize=(12, 4))
plt.plot(df['distance'], df['lateral_error_mm'])
plt.axhline(y=70, color='r', linestyle='--', label='Tolerance')
plt.axhline(y=-70, color='r', linestyle='--')
plt.xlabel('Distance (m)')
plt.ylabel('Lateral Error (mm)')
plt.legend()
plt.grid(True)
plt.show()
```

## 문제 해결

### 일반적인 문제

#### 1. Conda 환경 오류
```bash
conda clean --all
conda env create -f environment.yml --force
```

#### 2. GPU 미지원
- CPU 모드로 자동 전환됩니다
- `torch.cuda.is_available()`로 확인

#### 3. 메모리 부족
- `--duration` 값을 줄이세요
- 버퍼 크기를 조정하세요

## 참고 자료

- [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting)
- [PyTorch Documentation](https://pytorch.org/docs/)
- [Pure Pursuit Algorithm](https://www.ri.cmu.edu/pub_files/pub3/coulter_r_craig_1992_1/coulter_r_craig_1992_1.pdf)

## 라이센스

MIT License - 연구 및 교육 목적으로 자유롭게 사용 가능합니다.
