"""
오차 검증 모듈
70mm 경로 오차 허용 범위 검증 및 분석
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class ValidationStatus(Enum):
    """검증 상태"""
    PASS = "pass"
    FAIL = "fail"
    WARNING = "warning"


@dataclass
class ErrorSample:
    """오차 샘플"""
    timestamp: float
    lateral_error: float  # meters
    longitudinal_error: float  # meters
    heading_error: float  # radians
    position: np.ndarray  # [x, y]
    metadata: Dict = field(default_factory=dict)


class ErrorValidator:
    """
    경로 오차 검증기
    70mm 허용 범위 내 주행 검증
    """

    def __init__(self, tolerance_mm: float = 70.0, exclusion_threshold: float = 0.05):
        """
        Args:
            tolerance_mm: 허용 오차 (mm)
            exclusion_threshold: 이상치 제외 비율 (상위 5%)
        """
        self.tolerance = tolerance_mm / 1000.0  # mm to meters
        self.exclusion_threshold = exclusion_threshold

        # 데이터 저장
        self.error_samples: List[ErrorSample] = []

        # 통계
        self.validation_results = {}

        logger.info(f"ErrorValidator initialized - tolerance: {tolerance_mm}mm")

    def add_sample(self, timestamp: float, lateral_error: float,
                   longitudinal_error: float = 0.0, heading_error: float = 0.0,
                   position: Optional[np.ndarray] = None,
                   metadata: Optional[Dict] = None):
        """
        오차 샘플 추가

        Args:
            timestamp: 타임스탬프
            lateral_error: 횡방향 오차 (m)
            longitudinal_error: 종방향 오차 (m)
            heading_error: 헤딩 오차 (rad)
            position: 위치 [x, y]
            metadata: 추가 메타데이터
        """
        sample = ErrorSample(
            timestamp=timestamp,
            lateral_error=lateral_error,
            longitudinal_error=longitudinal_error,
            heading_error=heading_error,
            position=position if position is not None else np.zeros(2),
            metadata=metadata or {}
        )

        self.error_samples.append(sample)

    def validate(self) -> Dict:
        """
        전체 오차 데이터 검증

        Returns:
            검증 결과 딕셔너리
        """
        if not self.error_samples:
            return {
                'status': ValidationStatus.FAIL.value,
                'message': 'No error samples available'
            }

        # 데이터 추출
        lateral_errors = np.array([s.lateral_error for s in self.error_samples])
        longitudinal_errors = np.array([s.longitudinal_error for s in self.error_samples])
        heading_errors = np.array([s.heading_error for s in self.error_samples])

        # 상위 5% 제외 (이상치 제거)
        filtered_lateral = self._exclude_outliers(np.abs(lateral_errors))

        # 통계 계산
        results = {
            'total_samples': len(self.error_samples),
            'excluded_samples': len(lateral_errors) - len(filtered_lateral),

            # 횡방향 오차
            'lateral_error': {
                'mean_mm': np.mean(filtered_lateral) * 1000,
                'std_mm': np.std(filtered_lateral) * 1000,
                'max_mm': np.max(filtered_lateral) * 1000,
                'min_mm': np.min(filtered_lateral) * 1000,
                'median_mm': np.median(filtered_lateral) * 1000,
                'percentiles': {
                    '50': np.percentile(filtered_lateral, 50) * 1000,
                    '75': np.percentile(filtered_lateral, 75) * 1000,
                    '90': np.percentile(filtered_lateral, 90) * 1000,
                    '95': np.percentile(filtered_lateral, 95) * 1000,
                    '99': np.percentile(filtered_lateral, 99) * 1000
                }
            },

            # 종방향 오차
            'longitudinal_error': {
                'mean_mm': np.mean(np.abs(longitudinal_errors)) * 1000,
                'std_mm': np.std(longitudinal_errors) * 1000,
                'max_mm': np.max(np.abs(longitudinal_errors)) * 1000
            },

            # 헤딩 오차
            'heading_error': {
                'mean_deg': np.degrees(np.mean(np.abs(heading_errors))),
                'std_deg': np.degrees(np.std(heading_errors)),
                'max_deg': np.degrees(np.max(np.abs(heading_errors)))
            },

            # 허용 범위 내 비율
            'within_tolerance_count': np.sum(filtered_lateral <= self.tolerance),
            'within_tolerance_ratio': np.sum(filtered_lateral <= self.tolerance) / len(filtered_lateral),
            'tolerance_mm': self.tolerance * 1000
        }

        # 검증 상태 판정
        within_ratio = results['within_tolerance_ratio']
        mean_error = results['lateral_error']['mean_mm']

        if within_ratio >= 0.95 and mean_error <= self.tolerance * 1000:
            status = ValidationStatus.PASS
        elif within_ratio >= 0.80:
            status = ValidationStatus.WARNING
        else:
            status = ValidationStatus.FAIL

        results['status'] = status.value
        results['message'] = self._generate_validation_message(results, status)

        self.validation_results = results

        logger.info(f"Validation complete - Status: {status.value}, "
                   f"Within tolerance: {within_ratio*100:.1f}%, "
                   f"Mean error: {mean_error:.2f}mm")

        return results

    def _exclude_outliers(self, data: np.ndarray) -> np.ndarray:
        """이상치 제외"""
        if len(data) == 0:
            return data

        percentile = (1.0 - self.exclusion_threshold) * 100
        cutoff = np.percentile(data, percentile)

        filtered = data[data <= cutoff]

        return filtered

    def _generate_validation_message(self, results: Dict,
                                     status: ValidationStatus) -> str:
        """검증 메시지 생성"""
        mean_error = results['lateral_error']['mean_mm']
        within_ratio = results['within_tolerance_ratio'] * 100

        if status == ValidationStatus.PASS:
            return (f"✓ PASS: Mean error {mean_error:.2f}mm, "
                   f"{within_ratio:.1f}% within {self.tolerance*1000:.0f}mm tolerance")
        elif status == ValidationStatus.WARNING:
            return (f"⚠ WARNING: Mean error {mean_error:.2f}mm, "
                   f"{within_ratio:.1f}% within tolerance (recommend improvement)")
        else:
            return (f"✗ FAIL: Mean error {mean_error:.2f}mm, "
                   f"{within_ratio:.1f}% within tolerance (does not meet specification)")

    def get_error_distribution(self, bins: int = 50) -> Tuple[np.ndarray, np.ndarray]:
        """
        오차 분포 계산

        Args:
            bins: 히스토그램 빈 개수

        Returns:
            (bin_edges, histogram)
        """
        if not self.error_samples:
            return np.array([]), np.array([])

        lateral_errors = np.array([s.lateral_error for s in self.error_samples])
        filtered_errors = self._exclude_outliers(np.abs(lateral_errors))

        hist, bin_edges = np.histogram(filtered_errors * 1000, bins=bins)

        return bin_edges, hist

    def get_temporal_analysis(self, window_size: int = 100) -> pd.DataFrame:
        """
        시간대별 오차 분석

        Args:
            window_size: 윈도우 크기 (샘플 수)

        Returns:
            시간대별 통계 DataFrame
        """
        if not self.error_samples:
            return pd.DataFrame()

        data = []

        for i in range(0, len(self.error_samples), window_size):
            window = self.error_samples[i:i+window_size]

            if not window:
                continue

            lateral_errors = np.abs([s.lateral_error for s in window])
            timestamps = [s.timestamp for s in window]

            row = {
                'start_time': timestamps[0],
                'end_time': timestamps[-1],
                'mean_error_mm': np.mean(lateral_errors) * 1000,
                'std_error_mm': np.std(lateral_errors) * 1000,
                'max_error_mm': np.max(lateral_errors) * 1000,
                'within_tolerance_ratio': np.sum(lateral_errors <= self.tolerance) / len(lateral_errors),
                'sample_count': len(window)
            }

            data.append(row)

        df = pd.DataFrame(data)

        return df

    def find_critical_regions(self, threshold_mm: float = 50.0) -> List[Dict]:
        """
        오차가 큰 구간 찾기

        Args:
            threshold_mm: 임계값 (mm)

        Returns:
            위험 구간 리스트
        """
        threshold = threshold_mm / 1000.0
        critical_regions = []

        current_region = None

        for i, sample in enumerate(self.error_samples):
            if abs(sample.lateral_error) > threshold:
                if current_region is None:
                    # 새로운 위험 구간 시작
                    current_region = {
                        'start_idx': i,
                        'start_time': sample.timestamp,
                        'start_position': sample.position.copy(),
                        'max_error': abs(sample.lateral_error),
                        'errors': [sample.lateral_error]
                    }
                else:
                    # 기존 구간 확장
                    current_region['errors'].append(sample.lateral_error)
                    current_region['max_error'] = max(
                        current_region['max_error'],
                        abs(sample.lateral_error)
                    )
            else:
                if current_region is not None:
                    # 구간 종료
                    current_region['end_idx'] = i - 1
                    current_region['end_time'] = self.error_samples[i-1].timestamp
                    current_region['end_position'] = self.error_samples[i-1].position.copy()
                    current_region['mean_error'] = np.mean(np.abs(current_region['errors']))
                    current_region['duration'] = (current_region['end_time'] -
                                                  current_region['start_time'])

                    critical_regions.append(current_region)
                    current_region = None

        # 마지막 구간 처리
        if current_region is not None:
            current_region['end_idx'] = len(self.error_samples) - 1
            current_region['end_time'] = self.error_samples[-1].timestamp
            current_region['end_position'] = self.error_samples[-1].position.copy()
            current_region['mean_error'] = np.mean(np.abs(current_region['errors']))
            current_region['duration'] = (current_region['end_time'] -
                                          current_region['start_time'])

            critical_regions.append(current_region)

        logger.info(f"Found {len(critical_regions)} critical regions "
                   f"(threshold: {threshold_mm}mm)")

        return critical_regions

    def reset(self):
        """데이터 초기화"""
        self.error_samples.clear()
        self.validation_results.clear()
        logger.info("ErrorValidator reset")


class PathErrorAnalyzer:
    """
    경로 오차 종합 분석기
    다양한 조건에서의 오차 패턴 분석
    """

    def __init__(self):
        """초기화"""
        self.validators: Dict[str, ErrorValidator] = {}
        self.analysis_results = {}

        logger.info("PathErrorAnalyzer initialized")

    def create_validator(self, name: str, tolerance_mm: float = 70.0) -> ErrorValidator:
        """
        검증기 생성

        Args:
            name: 검증기 이름
            tolerance_mm: 허용 오차 (mm)

        Returns:
            ErrorValidator 인스턴스
        """
        validator = ErrorValidator(tolerance_mm=tolerance_mm)
        self.validators[name] = validator

        logger.info(f"Created validator: {name}")

        return validator

    def get_validator(self, name: str) -> Optional[ErrorValidator]:
        """검증기 가져오기"""
        return self.validators.get(name)

    def compare_conditions(self) -> pd.DataFrame:
        """
        조건별 비교 분석

        Returns:
            비교 DataFrame
        """
        if not self.validators:
            return pd.DataFrame()

        comparison_data = []

        for name, validator in self.validators.items():
            if not validator.error_samples:
                continue

            results = validator.validate()

            row = {
                'condition': name,
                'samples': results['total_samples'],
                'mean_error_mm': results['lateral_error']['mean_mm'],
                'std_error_mm': results['lateral_error']['std_mm'],
                'max_error_mm': results['lateral_error']['max_mm'],
                'within_tolerance_%': results['within_tolerance_ratio'] * 100,
                'status': results['status']
            }

            comparison_data.append(row)

        df = pd.DataFrame(comparison_data)

        return df

    def generate_report(self) -> str:
        """
        종합 분석 리포트 생성

        Returns:
            마크다운 형식 리포트
        """
        report = "# 경로 추적 오차 분석 리포트\n\n"
        report += "## 조건별 성능 비교\n\n"

        comparison_df = self.compare_conditions()

        if not comparison_df.empty:
            report += comparison_df.to_markdown(index=False) + "\n\n"

        report += "## 상세 분석\n\n"

        for name, validator in self.validators.items():
            if not validator.error_samples:
                continue

            results = validator.validation_results

            report += f"### {name}\n\n"
            report += f"- **상태**: {results['status']}\n"
            report += f"- **평균 오차**: {results['lateral_error']['mean_mm']:.2f}mm\n"
            report += f"- **표준편차**: {results['lateral_error']['std_mm']:.2f}mm\n"
            report += f"- **최대 오차**: {results['lateral_error']['max_mm']:.2f}mm\n"
            report += f"- **허용 범위 내**: {results['within_tolerance_ratio']*100:.1f}%\n"
            report += f"- **메시지**: {results['message']}\n\n"

        return report

    def export_all_data(self) -> Dict[str, pd.DataFrame]:
        """
        모든 검증기의 데이터 내보내기

        Returns:
            {validator_name: DataFrame} 딕셔너리
        """
        all_data = {}

        for name, validator in self.validators.items():
            if not validator.error_samples:
                continue

            data = []
            for sample in validator.error_samples:
                row = {
                    'timestamp': sample.timestamp,
                    'lateral_error_mm': sample.lateral_error * 1000,
                    'longitudinal_error_mm': sample.longitudinal_error * 1000,
                    'heading_error_deg': np.degrees(sample.heading_error),
                    'position_x': sample.position[0],
                    'position_y': sample.position[1]
                }
                row.update(sample.metadata)
                data.append(row)

            all_data[name] = pd.DataFrame(data)

        return all_data


# 테스트 코드
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("\n=== Error Validator Test ===\n")

    # 검증기 생성
    validator = ErrorValidator(tolerance_mm=70.0)

    # 테스트 데이터 생성 (시뮬레이션 오차)
    np.random.seed(42)

    for i in range(1000):
        # 랜덤 횡방향 오차 (평균 30mm, 표준편차 20mm)
        lateral_error = np.abs(np.random.normal(0.03, 0.02))

        validator.add_sample(
            timestamp=i * 0.1,
            lateral_error=lateral_error,
            position=np.array([i * 0.1, lateral_error])
        )

    # 검증 실행
    results = validator.validate()

    print("Validation Results:")
    print(f"  Status: {results['status']}")
    print(f"  Mean error: {results['lateral_error']['mean_mm']:.2f}mm")
    print(f"  Max error: {results['lateral_error']['max_mm']:.2f}mm")
    print(f"  Within tolerance: {results['within_tolerance_ratio']*100:.1f}%")
    print(f"  Message: {results['message']}")

    # 위험 구간 찾기
    critical = validator.find_critical_regions(threshold_mm=50.0)
    print(f"\nCritical regions (>50mm): {len(critical)}")

    for i, region in enumerate(critical[:3]):
        print(f"  Region {i+1}: max error = {region['max_error']*1000:.2f}mm, "
              f"duration = {region['duration']:.2f}s")
