"""
센서 관리자 모듈
통합 센서 데이터 수집 및 동기화
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import time
from datetime import datetime
import json
import logging

logger = logging.getLogger(__name__)


@dataclass
class SensorReading:
    """개별 센서 데이터 클래스"""
    timestamp: float
    sensor_type: str
    data: Dict
    metadata: Dict = field(default_factory=dict)


@dataclass
class GPSData:
    """GPS 센서 데이터"""
    latitude: float
    longitude: float
    altitude: float
    accuracy: float  # mm
    timestamp: float


@dataclass
class IMUData:
    """IMU 센서 데이터"""
    acceleration: np.ndarray  # [ax, ay, az]
    gyroscope: np.ndarray  # [gx, gy, gz]
    orientation: np.ndarray  # [roll, pitch, yaw]
    timestamp: float


@dataclass
class LiDARData:
    """LiDAR 센서 데이터"""
    point_cloud: np.ndarray  # Nx3 array
    intensities: np.ndarray
    timestamp: float


@dataclass
class CameraData:
    """카메라 센서 데이터"""
    image: np.ndarray
    frame_number: int
    timestamp: float
    exposure: float
    gain: float


@dataclass
class WheelEncoderData:
    """휠 엔코더 데이터"""
    left_wheel_distance: float  # meters
    right_wheel_distance: float  # meters
    left_wheel_velocity: float  # m/s
    right_wheel_velocity: float  # m/s
    timestamp: float


@dataclass
class SteeringData:
    """조향 각도 데이터"""
    angle: float  # degrees
    angular_velocity: float  # deg/s
    timestamp: float


@dataclass
class RPMData:
    """엔진 RPM 데이터"""
    rpm: float
    target_rpm: float
    timestamp: float


class SensorManager:
    """
    통합 센서 관리 시스템
    모든 센서 데이터를 수집, 동기화, 저장하는 클래스
    """

    def __init__(self, config: Dict):
        """
        Args:
            config: 센서 설정 딕셔너리
        """
        self.config = config
        self.sensors_enabled = self._parse_config()
        self.data_buffer: List[SensorReading] = []
        self.synchronized_data: List[Dict] = []

        # 데이터 수집 통계
        self.stats = {
            'total_readings': 0,
            'readings_per_sensor': {},
            'errors': 0,
            'start_time': None,
            'end_time': None
        }

        logger.info(f"SensorManager initialized with {len(self.sensors_enabled)} sensors")

    def _parse_config(self) -> Dict[str, Dict]:
        """설정 파일 파싱"""
        enabled_sensors = {}

        for sensor_name, sensor_config in self.config.items():
            if sensor_config.get('enabled', False):
                enabled_sensors[sensor_name] = sensor_config
                logger.info(f"Sensor enabled: {sensor_name} @ {sensor_config.get('frequency', 'N/A')} Hz")

        return enabled_sensors

    def start_collection(self):
        """데이터 수집 시작"""
        self.stats['start_time'] = time.time()
        logger.info("Data collection started")

    def stop_collection(self):
        """데이터 수집 종료"""
        self.stats['end_time'] = time.time()
        duration = self.stats['end_time'] - self.stats['start_time']
        logger.info(f"Data collection stopped. Duration: {duration:.2f}s")
        logger.info(f"Total readings: {self.stats['total_readings']}")

    def collect_gps_data(self, lat: float, lon: float, alt: float, accuracy: float) -> GPSData:
        """
        GPS 데이터 수집

        Args:
            lat: 위도
            lon: 경도
            alt: 고도
            accuracy: 정확도 (mm)
        """
        data = GPSData(
            latitude=lat,
            longitude=lon,
            altitude=alt,
            accuracy=accuracy,
            timestamp=time.time()
        )

        self._add_reading('gps', data.__dict__)
        return data

    def collect_imu_data(self, accel: np.ndarray, gyro: np.ndarray,
                         orientation: np.ndarray) -> IMUData:
        """
        IMU 데이터 수집

        Args:
            accel: 가속도 [ax, ay, az]
            gyro: 각속도 [gx, gy, gz]
            orientation: 자세 [roll, pitch, yaw]
        """
        data = IMUData(
            acceleration=accel,
            gyroscope=gyro,
            orientation=orientation,
            timestamp=time.time()
        )

        self._add_reading('imu', {
            'acceleration': accel.tolist(),
            'gyroscope': gyro.tolist(),
            'orientation': orientation.tolist(),
            'timestamp': data.timestamp
        })
        return data

    def collect_lidar_data(self, point_cloud: np.ndarray,
                          intensities: np.ndarray) -> LiDARData:
        """
        LiDAR 데이터 수집

        Args:
            point_cloud: 점군 데이터 Nx3
            intensities: 반사 강도
        """
        data = LiDARData(
            point_cloud=point_cloud,
            intensities=intensities,
            timestamp=time.time()
        )

        self._add_reading('lidar', {
            'num_points': len(point_cloud),
            'timestamp': data.timestamp
        })
        return data

    def collect_camera_data(self, image: np.ndarray, frame_num: int,
                           exposure: float = 0.0, gain: float = 0.0) -> CameraData:
        """
        카메라 데이터 수집

        Args:
            image: 이미지 배열
            frame_num: 프레임 번호
            exposure: 노출 시간
            gain: 게인 값
        """
        data = CameraData(
            image=image,
            frame_number=frame_num,
            timestamp=time.time(),
            exposure=exposure,
            gain=gain
        )

        self._add_reading('camera', {
            'frame_number': frame_num,
            'shape': image.shape,
            'timestamp': data.timestamp
        })
        return data

    def collect_wheel_encoder_data(self, left_dist: float, right_dist: float,
                                   left_vel: float, right_vel: float) -> WheelEncoderData:
        """
        휠 엔코더 데이터 수집

        Args:
            left_dist: 좌측 바퀴 이동 거리 (m)
            right_dist: 우측 바퀴 이동 거리 (m)
            left_vel: 좌측 바퀴 속도 (m/s)
            right_vel: 우측 바퀴 속도 (m/s)
        """
        data = WheelEncoderData(
            left_wheel_distance=left_dist,
            right_wheel_distance=right_dist,
            left_wheel_velocity=left_vel,
            right_wheel_velocity=right_vel,
            timestamp=time.time()
        )

        self._add_reading('wheel_encoder', data.__dict__)
        return data

    def collect_steering_data(self, angle: float, angular_vel: float = 0.0) -> SteeringData:
        """
        조향 각도 데이터 수집

        Args:
            angle: 조향 각도 (degrees)
            angular_vel: 각속도 (deg/s)
        """
        data = SteeringData(
            angle=angle,
            angular_velocity=angular_vel,
            timestamp=time.time()
        )

        self._add_reading('steering_angle', data.__dict__)
        return data

    def collect_rpm_data(self, rpm: float, target_rpm: float) -> RPMData:
        """
        엔진 RPM 데이터 수집

        Args:
            rpm: 현재 RPM
            target_rpm: 목표 RPM
        """
        data = RPMData(
            rpm=rpm,
            target_rpm=target_rpm,
            timestamp=time.time()
        )

        self._add_reading('rpm_sensor', data.__dict__)
        return data

    def _add_reading(self, sensor_type: str, data: Dict):
        """버퍼에 센서 데이터 추가"""
        reading = SensorReading(
            timestamp=time.time(),
            sensor_type=sensor_type,
            data=data
        )

        self.data_buffer.append(reading)
        self.stats['total_readings'] += 1

        if sensor_type not in self.stats['readings_per_sensor']:
            self.stats['readings_per_sensor'][sensor_type] = 0
        self.stats['readings_per_sensor'][sensor_type] += 1

    def synchronize_data(self, time_window: float = 0.05) -> pd.DataFrame:
        """
        시간 기반 센서 데이터 동기화

        Args:
            time_window: 동기화 시간 윈도우 (초)

        Returns:
            동기화된 데이터프레임
        """
        if not self.data_buffer:
            return pd.DataFrame()

        # 타임스탬프 기준 정렬
        sorted_data = sorted(self.data_buffer, key=lambda x: x.timestamp)

        # 시간 윈도우 기반 그룹화
        synchronized = []
        current_window = []
        window_start = sorted_data[0].timestamp

        for reading in sorted_data:
            if reading.timestamp - window_start <= time_window:
                current_window.append(reading)
            else:
                # 윈도우 데이터 병합
                if current_window:
                    merged = self._merge_window_data(current_window)
                    synchronized.append(merged)

                # 새 윈도우 시작
                current_window = [reading]
                window_start = reading.timestamp

        # 마지막 윈도우 처리
        if current_window:
            merged = self._merge_window_data(current_window)
            synchronized.append(merged)

        self.synchronized_data = synchronized

        # DataFrame 변환
        df = pd.DataFrame(synchronized)
        logger.info(f"Synchronized {len(df)} data windows")

        return df

    def _merge_window_data(self, window_data: List[SensorReading]) -> Dict:
        """윈도우 내 데이터 병합"""
        merged = {
            'timestamp': np.mean([r.timestamp for r in window_data])
        }

        for reading in window_data:
            sensor_prefix = reading.sensor_type
            for key, value in reading.data.items():
                merged[f"{sensor_prefix}_{key}"] = value

        return merged

    def save_to_file(self, filepath: str, format: str = 'hdf5'):
        """
        데이터를 파일로 저장

        Args:
            filepath: 저장 경로
            format: 파일 포맷 ('hdf5', 'csv', 'json')
        """
        df = self.synchronize_data()

        if format == 'hdf5':
            df.to_hdf(filepath, key='sensor_data', mode='w', complevel=9)
        elif format == 'csv':
            df.to_csv(filepath, index=False)
        elif format == 'json':
            df.to_json(filepath, orient='records', indent=2)
        else:
            raise ValueError(f"Unsupported format: {format}")

        logger.info(f"Data saved to {filepath} (format: {format})")

        # 통계 저장
        stats_file = filepath.replace(f'.{format}', '_stats.json')
        with open(stats_file, 'w') as f:
            json.dump(self.stats, f, indent=2)

    def get_statistics(self) -> Dict:
        """데이터 수집 통계 반환"""
        return self.stats.copy()

    def clear_buffer(self):
        """데이터 버퍼 초기화"""
        self.data_buffer.clear()
        self.synchronized_data.clear()
        logger.info("Data buffer cleared")


class SimulatedSensorManager(SensorManager):
    """
    시뮬레이션용 센서 관리자
    실제 센서 대신 시뮬레이션 데이터 생성
    """

    def __init__(self, config: Dict):
        super().__init__(config)
        self.simulation_time = 0.0
        logger.info("SimulatedSensorManager initialized")

    def generate_simulated_data(self, dt: float = 0.01) -> Dict:
        """
        시뮬레이션 센서 데이터 생성

        Args:
            dt: 시간 간격

        Returns:
            시뮬레이션 센서 데이터
        """
        self.simulation_time += dt

        # GPS 시뮬레이션 (원형 경로)
        radius = 10.0
        angular_vel = 0.1
        gps = self.collect_gps_data(
            lat=37.5 + radius * np.cos(angular_vel * self.simulation_time) / 111000,
            lon=127.0 + radius * np.sin(angular_vel * self.simulation_time) / 111000,
            alt=100.0,
            accuracy=10.0
        )

        # IMU 시뮬레이션
        imu = self.collect_imu_data(
            accel=np.array([0.1, 0.0, 9.81]) + np.random.randn(3) * 0.01,
            gyro=np.array([0.0, 0.0, angular_vel]) + np.random.randn(3) * 0.001,
            orientation=np.array([0.0, 0.0, angular_vel * self.simulation_time])
        )

        # 휠 엔코더 시뮬레이션
        velocity = 1.0  # m/s
        wheel_encoder = self.collect_wheel_encoder_data(
            left_dist=velocity * self.simulation_time,
            right_dist=velocity * self.simulation_time,
            left_vel=velocity,
            right_vel=velocity
        )

        # RPM 시뮬레이션
        rpm = self.collect_rpm_data(
            rpm=1200 + np.random.randn() * 10,
            target_rpm=1200
        )

        # 조향 각도 시뮬레이션
        steering = self.collect_steering_data(
            angle=5.0 * np.sin(angular_vel * self.simulation_time),
            angular_vel=5.0 * angular_vel * np.cos(angular_vel * self.simulation_time)
        )

        return {
            'gps': gps,
            'imu': imu,
            'wheel_encoder': wheel_encoder,
            'rpm': rpm,
            'steering': steering,
            'simulation_time': self.simulation_time
        }
