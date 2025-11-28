"""
속도 제어 모듈
RPM 기반 속도 제어 시스템 (저속/중속/고속)
"""

import numpy as np
from enum import Enum
from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import logging
import time

logger = logging.getLogger(__name__)


class SpeedLevel(Enum):
    """속도 수준"""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


@dataclass
class SpeedProfile:
    """속도 프로파일"""
    level: SpeedLevel
    target_rpm: float
    target_speed_ms: float
    description: str

    # PID 제어 파라미터
    kp: float = 1.0
    ki: float = 0.1
    kd: float = 0.05


class PIDController:
    """PID 제어기"""

    def __init__(self, kp: float, ki: float, kd: float,
                 output_limits: Tuple[float, float] = (-1.0, 1.0)):
        """
        Args:
            kp: 비례 게인
            ki: 적분 게인
            kd: 미분 게인
            output_limits: 출력 제한 (min, max)
        """
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.output_limits = output_limits

        # 상태 변수
        self.integral = 0.0
        self.prev_error = 0.0
        self.prev_time = None

    def compute(self, error: float, dt: Optional[float] = None) -> float:
        """
        PID 제어 계산

        Args:
            error: 오차 (목표 - 현재)
            dt: 시간 간격 (None이면 자동 계산)

        Returns:
            제어 출력
        """
        current_time = time.time()

        if dt is None:
            if self.prev_time is not None:
                dt = current_time - self.prev_time
            else:
                dt = 0.01  # 기본값

        self.prev_time = current_time

        # P항
        p_term = self.kp * error

        # I항
        self.integral += error * dt
        i_term = self.ki * self.integral

        # D항
        derivative = (error - self.prev_error) / dt if dt > 0 else 0.0
        d_term = self.kd * derivative

        # 제어 출력
        output = p_term + i_term + d_term

        # 출력 제한
        output = np.clip(output, self.output_limits[0], self.output_limits[1])

        # 상태 업데이트
        self.prev_error = error

        return output

    def reset(self):
        """제어기 상태 초기화"""
        self.integral = 0.0
        self.prev_error = 0.0
        self.prev_time = None


class RPMController:
    """
    RPM 기반 속도 제어기
    목표 RPM을 유지하는 제어 시스템
    """

    def __init__(self, speed_profiles: Dict[str, Dict]):
        """
        Args:
            speed_profiles: 속도 프로파일 설정
        """
        self.profiles = self._parse_profiles(speed_profiles)
        self.current_profile: Optional[SpeedProfile] = None
        self.pid_controller: Optional[PIDController] = None

        # 상태 변수
        self.current_rpm = 0.0
        self.current_speed = 0.0
        self.throttle_position = 0.0

        logger.info(f"RPMController initialized with {len(self.profiles)} profiles")

    def _parse_profiles(self, config: Dict) -> Dict[SpeedLevel, SpeedProfile]:
        """속도 프로파일 파싱"""
        profiles = {}

        for level_str, profile_config in config.items():
            try:
                level = SpeedLevel(level_str)

                profile = SpeedProfile(
                    level=level,
                    target_rpm=profile_config.get('rpm', 1000),
                    target_speed_ms=profile_config.get('target_speed_ms', 1.0),
                    description=profile_config.get('description', ''),
                    kp=profile_config.get('kp', 1.0),
                    ki=profile_config.get('ki', 0.1),
                    kd=profile_config.get('kd', 0.05)
                )

                profiles[level] = profile
                logger.info(f"Loaded profile: {level.value} - "
                          f"{profile.target_rpm} RPM, "
                          f"{profile.target_speed_ms} m/s")

            except ValueError as e:
                logger.error(f"Invalid speed level: {level_str}")

        return profiles

    def set_speed_level(self, level: SpeedLevel):
        """
        속도 수준 설정

        Args:
            level: 속도 수준 (LOW, MEDIUM, HIGH)
        """
        if level not in self.profiles:
            raise ValueError(f"Unknown speed level: {level}")

        self.current_profile = self.profiles[level]

        # PID 제어기 초기화
        self.pid_controller = PIDController(
            kp=self.current_profile.kp,
            ki=self.current_profile.ki,
            kd=self.current_profile.kd,
            output_limits=(-1.0, 1.0)
        )

        logger.info(f"Speed level set to: {level.value} - "
                   f"Target RPM: {self.current_profile.target_rpm}")

    def update(self, measured_rpm: float, dt: float = 0.01) -> float:
        """
        제어 업데이트

        Args:
            measured_rpm: 측정된 RPM
            dt: 시간 간격

        Returns:
            스로틀 제어 신호 (0.0 ~ 1.0)
        """
        if self.current_profile is None or self.pid_controller is None:
            logger.warning("Speed profile not set")
            return 0.0

        self.current_rpm = measured_rpm

        # RPM 오차 계산
        error = self.current_profile.target_rpm - measured_rpm

        # PID 제어
        control_signal = self.pid_controller.compute(error, dt)

        # 스로틀 위치 업데이트 (0.0 ~ 1.0)
        self.throttle_position = np.clip(self.throttle_position + control_signal * dt, 0.0, 1.0)

        return self.throttle_position

    def rpm_to_speed(self, rpm: float, wheel_radius: float = 0.3,
                     gear_ratio: float = 10.0) -> float:
        """
        RPM을 선속도로 변환

        Args:
            rpm: 엔진 RPM
            wheel_radius: 바퀴 반지름 (m)
            gear_ratio: 기어비

        Returns:
            속도 (m/s)
        """
        # 바퀴 RPM = 엔진 RPM / 기어비
        wheel_rpm = rpm / gear_ratio

        # 선속도 = 2π * 반지름 * (RPM / 60)
        speed = 2 * np.pi * wheel_radius * (wheel_rpm / 60.0)

        return speed

    def speed_to_rpm(self, speed: float, wheel_radius: float = 0.3,
                     gear_ratio: float = 10.0) -> float:
        """
        선속도를 RPM으로 변환

        Args:
            speed: 속도 (m/s)
            wheel_radius: 바퀴 반지름 (m)
            gear_ratio: 기어비

        Returns:
            엔진 RPM
        """
        # 바퀴 RPM = 속도 * 60 / (2π * 반지름)
        wheel_rpm = speed * 60.0 / (2 * np.pi * wheel_radius)

        # 엔진 RPM = 바퀴 RPM * 기어비
        engine_rpm = wheel_rpm * gear_ratio

        return engine_rpm

    def get_current_speed(self, wheel_radius: float = 0.3,
                         gear_ratio: float = 10.0) -> float:
        """현재 속도 계산"""
        self.current_speed = self.rpm_to_speed(self.current_rpm, wheel_radius, gear_ratio)
        return self.current_speed

    def get_status(self) -> Dict:
        """현재 상태 반환"""
        if self.current_profile is None:
            return {'status': 'not_initialized'}

        return {
            'speed_level': self.current_profile.level.value,
            'target_rpm': self.current_profile.target_rpm,
            'current_rpm': self.current_rpm,
            'rpm_error': self.current_profile.target_rpm - self.current_rpm,
            'target_speed_ms': self.current_profile.target_speed_ms,
            'current_speed_ms': self.current_speed,
            'throttle_position': self.throttle_position,
            'description': self.current_profile.description
        }


class SpeedController:
    """
    고수준 속도 제어기
    RPM 제어와 속도 추종을 통합 관리
    """

    def __init__(self, config: Dict, vehicle_params: Dict):
        """
        Args:
            config: 속도 프로파일 설정
            vehicle_params: 차량 파라미터
        """
        self.rpm_controller = RPMController(config)
        self.vehicle_params = vehicle_params

        # 차량 파라미터
        self.wheel_radius = vehicle_params.get('wheel_radius', 0.3)
        self.gear_ratio = vehicle_params.get('gear_ratio', 10.0)
        self.max_acceleration = vehicle_params.get('max_acceleration', 2.0)  # m/s²
        self.max_deceleration = vehicle_params.get('max_deceleration', 3.0)  # m/s²

        # 상태
        self.target_speed = 0.0
        self.current_speed = 0.0
        self.acceleration = 0.0

        logger.info("SpeedController initialized")

    def set_target_speed(self, speed_level: SpeedLevel):
        """
        목표 속도 설정

        Args:
            speed_level: 속도 수준
        """
        self.rpm_controller.set_speed_level(speed_level)

        if self.rpm_controller.current_profile:
            self.target_speed = self.rpm_controller.current_profile.target_speed_ms

        logger.info(f"Target speed set: {self.target_speed:.2f} m/s ({speed_level.value})")

    def update(self, measured_rpm: float, measured_speed: float,
               dt: float = 0.01) -> Dict:
        """
        제어 업데이트

        Args:
            measured_rpm: 측정 RPM
            measured_speed: 측정 속도
            dt: 시간 간격

        Returns:
            제어 명령 딕셔너리
        """
        # RPM 제어
        throttle = self.rpm_controller.update(measured_rpm, dt)

        # 속도 업데이트
        prev_speed = self.current_speed
        self.current_speed = measured_speed

        # 가속도 계산
        self.acceleration = (self.current_speed - prev_speed) / dt if dt > 0 else 0.0

        # 제어 명령
        commands = {
            'throttle': throttle,
            'brake': 0.0,
            'target_speed': self.target_speed,
            'current_speed': self.current_speed,
            'speed_error': self.target_speed - self.current_speed,
            'acceleration': self.acceleration,
            'rpm': measured_rpm,
            'timestamp': time.time()
        }

        # 안전 제약 확인
        if self.acceleration > self.max_acceleration:
            commands['throttle'] *= 0.8
            logger.warning(f"Excessive acceleration: {self.acceleration:.2f} m/s²")

        if self.current_speed > self.target_speed * 1.1:
            commands['brake'] = 0.3
            commands['throttle'] = 0.0
            logger.warning(f"Speed overshoot: {self.current_speed:.2f} m/s")

        return commands

    def emergency_stop(self) -> Dict:
        """비상 정지"""
        logger.warning("Emergency stop activated")

        return {
            'throttle': 0.0,
            'brake': 1.0,
            'emergency': True,
            'timestamp': time.time()
        }

    def gradual_stop(self, deceleration: float = 1.0) -> Dict:
        """
        점진적 정지

        Args:
            deceleration: 감속도 (m/s²)

        Returns:
            제어 명령
        """
        brake_force = min(deceleration / self.max_deceleration, 1.0)

        return {
            'throttle': 0.0,
            'brake': brake_force,
            'target_speed': 0.0,
            'timestamp': time.time()
        }

    def get_status(self) -> Dict:
        """현재 상태 반환"""
        rpm_status = self.rpm_controller.get_status()

        status = {
            'target_speed': self.target_speed,
            'current_speed': self.current_speed,
            'acceleration': self.acceleration,
            'speed_error': self.target_speed - self.current_speed,
            'rpm_status': rpm_status
        }

        return status


# 속도 프로파일 테스트
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # 테스트 설정
    speed_profiles = {
        'low': {'rpm': 800, 'target_speed_ms': 0.5},
        'medium': {'rpm': 1200, 'target_speed_ms': 1.0},
        'high': {'rpm': 1800, 'target_speed_ms': 1.5}
    }

    vehicle_params = {
        'wheel_radius': 0.3,
        'gear_ratio': 10.0
    }

    # 제어기 생성
    controller = SpeedController(speed_profiles, vehicle_params)

    # 저속 주행 시뮬레이션
    controller.set_target_speed(SpeedLevel.LOW)

    current_rpm = 0.0
    current_speed = 0.0

    print("\n=== Low Speed Test ===")
    for i in range(100):
        # 제어 업데이트
        commands = controller.update(current_rpm, current_speed, dt=0.1)

        # 간단한 차량 모델 (1차 시스템)
        current_rpm += (commands['throttle'] * 800 - current_rpm) * 0.1
        current_speed = controller.rpm_controller.rpm_to_speed(current_rpm, 0.3, 10.0)

        if i % 20 == 0:
            print(f"Step {i}: RPM={current_rpm:.1f}, "
                  f"Speed={current_speed:.2f} m/s, "
                  f"Throttle={commands['throttle']:.2f}")

    print("\nFinal status:", controller.get_status())
