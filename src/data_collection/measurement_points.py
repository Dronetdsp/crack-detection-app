"""
측정 포인트 추적 모듈
1m, 3m, 5m, 7m, 10m 구간별 데이터 수집 및 분석
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import logging
from datetime import datetime

logger = logging.getLogger(__name__)


@dataclass
class MeasurementPoint:
    """측정 포인트 데이터 클래스"""
    distance: float  # meters
    timestamp: float
    position: np.ndarray  # [x, y, z]
    velocity: float  # m/s
    rpm: float
    steering_angle: float
    lateral_error: float  # meters
    heading_error: float  # radians
    sensor_data: Dict = field(default_factory=dict)


@dataclass
class SectionData:
    """구간 데이터 클래스"""
    start_distance: float
    end_distance: float
    measurements: List[MeasurementPoint] = field(default_factory=list)
    statistics: Dict = field(default_factory=dict)


class MeasurementPointTracker:
    """
    측정 포인트 추적 시스템
    지정된 거리 구간에서 데이터 수집 및 분석
    """

    def __init__(self, config: Dict):
        """
        Args:
            config: 측정 설정 딕셔너리
        """
        self.config = config
        self.section_length = config.get('section_length', 20.0)  # meters
        self.measurement_points = config.get('measurement_points', [1, 3, 5, 7, 10])
        self.error_tolerance = config.get('path_error_tolerance', 70) / 1000.0  # mm to m
        self.exclusion_threshold = config.get('data_exclusion_threshold', 0.05)

        # 데이터 저장소
        self.sections: List[SectionData] = []
        self.current_section: Optional[SectionData] = None
        self.total_distance = 0.0
        self.section_count = 0

        # 측정 포인트별 데이터
        self.point_measurements: Dict[float, List[MeasurementPoint]] = {
            point: [] for point in self.measurement_points
        }

        logger.info(f"MeasurementPointTracker initialized - "
                   f"Section: {self.section_length}m, "
                   f"Points: {self.measurement_points}")

    def start_new_section(self):
        """새로운 측정 구간 시작"""
        if self.current_section is not None:
            # 현재 구간 통계 계산 및 저장
            self._calculate_section_statistics()
            self.sections.append(self.current_section)

        self.current_section = SectionData(
            start_distance=self.total_distance,
            end_distance=self.total_distance + self.section_length
        )

        self.section_count += 1
        logger.info(f"Started section #{self.section_count}: "
                   f"{self.current_section.start_distance:.2f}m - "
                   f"{self.current_section.end_distance:.2f}m")

    def add_measurement(self, distance: float, position: np.ndarray,
                       velocity: float, rpm: float, steering_angle: float,
                       lateral_error: float, heading_error: float = 0.0,
                       sensor_data: Optional[Dict] = None) -> bool:
        """
        측정 데이터 추가

        Args:
            distance: 누적 이동 거리 (m)
            position: 위치 [x, y, z]
            velocity: 속도 (m/s)
            rpm: 엔진 RPM
            steering_angle: 조향 각도 (degrees)
            lateral_error: 횡방향 오차 (m)
            heading_error: 방위각 오차 (rad)
            sensor_data: 추가 센서 데이터

        Returns:
            측정 포인트에 도달했는지 여부
        """
        if self.current_section is None:
            self.start_new_section()

        measurement = MeasurementPoint(
            distance=distance,
            timestamp=datetime.now().timestamp(),
            position=position,
            velocity=velocity,
            rpm=rpm,
            steering_angle=steering_angle,
            lateral_error=lateral_error,
            heading_error=heading_error,
            sensor_data=sensor_data or {}
        )

        self.current_section.measurements.append(measurement)
        self.total_distance = distance

        # 측정 포인트 도달 확인
        section_distance = distance - self.current_section.start_distance
        reached_point = self._check_measurement_point(section_distance, measurement)

        # 구간 완료 확인
        if distance >= self.current_section.end_distance:
            self.start_new_section()

        return reached_point

    def _check_measurement_point(self, section_distance: float,
                                 measurement: MeasurementPoint) -> bool:
        """
        측정 포인트 도달 확인

        Args:
            section_distance: 구간 내 거리
            measurement: 측정 데이터

        Returns:
            측정 포인트 도달 여부
        """
        tolerance = 0.1  # 10cm 허용 범위

        for point in self.measurement_points:
            if abs(section_distance - point) < tolerance:
                self.point_measurements[point].append(measurement)
                logger.debug(f"Reached measurement point {point}m - "
                           f"Lateral error: {measurement.lateral_error*1000:.2f}mm")
                return True

        return False

    def _calculate_section_statistics(self):
        """현재 구간의 통계 계산"""
        if not self.current_section or not self.current_section.measurements:
            return

        measurements = self.current_section.measurements

        # 데이터 추출
        lateral_errors = np.array([m.lateral_error for m in measurements])
        velocities = np.array([m.velocity for m in measurements])
        rpms = np.array([m.rpm for m in measurements])
        steering_angles = np.array([m.steering_angle for m in measurements])

        # 상위 5% 제외 (이상치 제거)
        filtered_errors = self._exclude_outliers(lateral_errors, self.exclusion_threshold)

        # 통계 계산
        stats = {
            'mean_lateral_error': np.mean(filtered_errors),
            'std_lateral_error': np.std(filtered_errors),
            'max_lateral_error': np.max(filtered_errors),
            'min_lateral_error': np.min(filtered_errors),
            'mean_velocity': np.mean(velocities),
            'std_velocity': np.std(velocities),
            'mean_rpm': np.mean(rpms),
            'std_rpm': np.std(rpms),
            'mean_steering_angle': np.mean(steering_angles),
            'std_steering_angle': np.std(steering_angles),
            'within_tolerance_count': np.sum(filtered_errors <= self.error_tolerance),
            'total_measurements': len(measurements),
            'excluded_count': len(lateral_errors) - len(filtered_errors),
            'within_tolerance_ratio': np.sum(filtered_errors <= self.error_tolerance) / len(filtered_errors),
            'section_number': self.section_count
        }

        self.current_section.statistics = stats

        logger.info(f"Section #{self.section_count} statistics - "
                   f"Mean error: {stats['mean_lateral_error']*1000:.2f}mm, "
                   f"Within tolerance: {stats['within_tolerance_ratio']*100:.1f}%")

    def _exclude_outliers(self, data: np.ndarray, threshold: float) -> np.ndarray:
        """
        이상치 제외 (상위 threshold% 제거)

        Args:
            data: 데이터 배열
            threshold: 제외 비율 (0.0 ~ 1.0)

        Returns:
            필터링된 데이터
        """
        if len(data) == 0:
            return data

        percentile = (1.0 - threshold) * 100
        cutoff = np.percentile(data, percentile)

        filtered = data[data <= cutoff]

        logger.debug(f"Excluded {len(data) - len(filtered)} outliers "
                    f"(>{cutoff*1000:.2f}mm)")

        return filtered

    def get_point_statistics(self, point: float) -> Dict:
        """
        특정 측정 포인트의 통계 계산

        Args:
            point: 측정 포인트 거리 (m)

        Returns:
            통계 딕셔너리
        """
        if point not in self.point_measurements:
            raise ValueError(f"Invalid measurement point: {point}m")

        measurements = self.point_measurements[point]

        if not measurements:
            return {
                'point': point,
                'count': 0,
                'message': 'No data available'
            }

        # 데이터 추출
        lateral_errors = np.array([m.lateral_error for m in measurements])
        velocities = np.array([m.velocity for m in measurements])
        rpms = np.array([m.rpm for m in measurements])

        # 이상치 제거
        filtered_errors = self._exclude_outliers(lateral_errors, self.exclusion_threshold)

        stats = {
            'point': point,
            'count': len(measurements),
            'mean_lateral_error': np.mean(filtered_errors),
            'std_lateral_error': np.std(filtered_errors),
            'max_lateral_error': np.max(filtered_errors),
            'min_lateral_error': np.min(filtered_errors),
            'mean_velocity': np.mean(velocities),
            'mean_rpm': np.mean(rpms),
            'within_tolerance_ratio': np.sum(filtered_errors <= self.error_tolerance) / len(filtered_errors),
            'percentiles': {
                '25': np.percentile(filtered_errors, 25),
                '50': np.percentile(filtered_errors, 50),
                '75': np.percentile(filtered_errors, 75),
                '95': np.percentile(filtered_errors, 95)
            }
        }

        return stats

    def get_all_point_statistics(self) -> Dict[float, Dict]:
        """모든 측정 포인트의 통계 반환"""
        all_stats = {}

        for point in self.measurement_points:
            all_stats[point] = self.get_point_statistics(point)

        return all_stats

    def get_section_summary(self) -> pd.DataFrame:
        """
        모든 구간의 요약 통계 DataFrame 반환

        Returns:
            구간별 통계 DataFrame
        """
        if not self.sections:
            return pd.DataFrame()

        summary_data = []

        for section in self.sections:
            if section.statistics:
                row = {
                    'section': section.statistics.get('section_number'),
                    'start_distance': section.start_distance,
                    'end_distance': section.end_distance,
                    'mean_error_mm': section.statistics.get('mean_lateral_error', 0) * 1000,
                    'std_error_mm': section.statistics.get('std_lateral_error', 0) * 1000,
                    'max_error_mm': section.statistics.get('max_lateral_error', 0) * 1000,
                    'within_tolerance_%': section.statistics.get('within_tolerance_ratio', 0) * 100,
                    'mean_velocity_ms': section.statistics.get('mean_velocity', 0),
                    'mean_rpm': section.statistics.get('mean_rpm', 0),
                    'total_measurements': section.statistics.get('total_measurements', 0),
                    'excluded_count': section.statistics.get('excluded_count', 0)
                }
                summary_data.append(row)

        df = pd.DataFrame(summary_data)

        return df

    def export_detailed_data(self) -> pd.DataFrame:
        """
        모든 측정 데이터를 상세 DataFrame으로 내보내기

        Returns:
            상세 측정 DataFrame
        """
        all_data = []

        for section in self.sections:
            section_num = section.statistics.get('section_number', 0)

            for measurement in section.measurements:
                row = {
                    'section': section_num,
                    'distance': measurement.distance,
                    'timestamp': measurement.timestamp,
                    'position_x': measurement.position[0],
                    'position_y': measurement.position[1],
                    'position_z': measurement.position[2] if len(measurement.position) > 2 else 0,
                    'velocity': measurement.velocity,
                    'rpm': measurement.rpm,
                    'steering_angle': measurement.steering_angle,
                    'lateral_error': measurement.lateral_error,
                    'lateral_error_mm': measurement.lateral_error * 1000,
                    'heading_error': measurement.heading_error,
                    'within_tolerance': measurement.lateral_error <= self.error_tolerance
                }

                # 추가 센서 데이터
                row.update(measurement.sensor_data)

                all_data.append(row)

        df = pd.DataFrame(all_data)

        return df

    def validate_performance(self) -> Dict:
        """
        전체 성능 검증

        Returns:
            성능 검증 결과
        """
        if not self.sections:
            return {
                'status': 'no_data',
                'message': 'No section data available'
            }

        all_errors = []
        for section in self.sections:
            for measurement in section.measurements:
                all_errors.append(measurement.lateral_error)

        all_errors = np.array(all_errors)
        filtered_errors = self._exclude_outliers(all_errors, self.exclusion_threshold)

        validation = {
            'total_sections': len(self.sections),
            'total_measurements': len(all_errors),
            'excluded_measurements': len(all_errors) - len(filtered_errors),
            'mean_error_mm': np.mean(filtered_errors) * 1000,
            'std_error_mm': np.std(filtered_errors) * 1000,
            'max_error_mm': np.max(filtered_errors) * 1000,
            'within_70mm_ratio': np.sum(filtered_errors <= 0.07) / len(filtered_errors),
            'tolerance_threshold_mm': self.error_tolerance * 1000,
            'performance_status': 'PASS' if np.sum(filtered_errors <= 0.07) / len(filtered_errors) >= 0.95 else 'FAIL',
            'meets_specification': np.mean(filtered_errors) <= self.error_tolerance
        }

        logger.info(f"Performance validation - Status: {validation['performance_status']}, "
                   f"Mean error: {validation['mean_error_mm']:.2f}mm, "
                   f"Within tolerance: {validation['within_70mm_ratio']*100:.1f}%")

        return validation

    def reset(self):
        """추적 데이터 초기화"""
        self.sections.clear()
        self.current_section = None
        self.total_distance = 0.0
        self.section_count = 0

        for point in self.measurement_points:
            self.point_measurements[point].clear()

        logger.info("MeasurementPointTracker reset")

    def save_to_file(self, filepath: str):
        """
        데이터를 파일로 저장

        Args:
            filepath: 저장 경로
        """
        # 상세 데이터 저장
        detailed_df = self.export_detailed_data()
        detailed_df.to_csv(filepath.replace('.csv', '_detailed.csv'), index=False)

        # 구간 요약 저장
        summary_df = self.get_section_summary()
        summary_df.to_csv(filepath.replace('.csv', '_summary.csv'), index=False)

        # 측정 포인트 통계 저장
        point_stats = self.get_all_point_statistics()
        point_df = pd.DataFrame(point_stats).T
        point_df.to_csv(filepath.replace('.csv', '_points.csv'))

        # 성능 검증 결과 저장
        validation = self.validate_performance()
        import json
        with open(filepath.replace('.csv', '_validation.json'), 'w') as f:
            json.dump(validation, f, indent=2)

        logger.info(f"Data saved to {filepath}")
