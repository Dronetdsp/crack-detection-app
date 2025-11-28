"""
환경 설정 모듈
다중 환경 (배추밭, 흙길, 포장도로) 설정 및 관리
"""

import numpy as np
from enum import Enum
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import logging

logger = logging.getLogger(__name__)


class EnvironmentType(Enum):
    """환경 타입 열거형"""
    CABBAGE_FIELD = "cabbage_field"
    DIRT_ROAD = "dirt_road"
    PAVED_ROAD = "paved_road"


class SurfaceType(Enum):
    """노면 타입"""
    UNEVEN_SOIL = "uneven_soil"
    PACKED_SOIL = "packed_soil"
    ASPHALT = "asphalt"


class Roughness(Enum):
    """거칠기 수준"""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


@dataclass
class Obstacle:
    """장애물 정의"""
    type: str
    density: str
    depth: Optional[float] = None
    height: Optional[float] = None
    width: Optional[float] = None


@dataclass
class EnvironmentParameters:
    """환경 파라미터"""
    name: str
    surface_type: SurfaceType
    friction_coefficient: float
    roughness: Roughness
    obstacles: List[Obstacle] = field(default_factory=list)

    # 물리적 특성
    rolling_resistance: float = 0.01
    slip_angle: float = 0.0
    grade: float = 0.0  # 경사도 (degrees)

    # 날씨 조건
    weather: str = "clear"
    temperature: float = 20.0  # Celsius
    humidity: float = 50.0  # %
    wind_speed: float = 0.0  # m/s

    def get_effective_friction(self, speed: float) -> float:
        """
        속도에 따른 유효 마찰 계수 계산

        Args:
            speed: 속도 (m/s)

        Returns:
            유효 마찰 계수
        """
        # 속도가 높을수록 마찰 계수 감소
        speed_factor = 1.0 - 0.05 * min(speed / 2.0, 1.0)
        return self.friction_coefficient * speed_factor

    def get_surface_roughness_value(self) -> float:
        """
        거칠기 수치 값 반환

        Returns:
            거칠기 값 (0.0 ~ 1.0)
        """
        roughness_map = {
            Roughness.LOW: 0.1,
            Roughness.MEDIUM: 0.5,
            Roughness.HIGH: 0.9
        }
        return roughness_map.get(self.roughness, 0.5)


class EnvironmentConfig:
    """
    환경 설정 관리 클래스
    다양한 테스트 환경의 물리적 특성 관리
    """

    def __init__(self, config: Dict):
        """
        Args:
            config: 환경 설정 딕셔너리
        """
        self.config = config
        self.environments = self._parse_environments()
        self.current_environment: Optional[EnvironmentParameters] = None

        logger.info(f"EnvironmentConfig initialized with {len(self.environments)} environments")

    def _parse_environments(self) -> Dict[EnvironmentType, EnvironmentParameters]:
        """설정에서 환경 파라미터 파싱"""
        environments = {}

        for env_key, env_config in self.config.items():
            try:
                env_type = EnvironmentType(env_key)

                # 장애물 파싱
                obstacles = []
                if 'obstacles' in env_config:
                    for obs_config in env_config['obstacles']:
                        obstacle = Obstacle(
                            type=obs_config.get('type', 'unknown'),
                            density=obs_config.get('density', 'none'),
                            depth=self._parse_dimension(obs_config.get('depth')),
                            height=self._parse_dimension(obs_config.get('height')),
                            width=self._parse_dimension(obs_config.get('width'))
                        )
                        obstacles.append(obstacle)

                # 환경 파라미터 생성
                params = EnvironmentParameters(
                    name=env_config.get('name', env_key),
                    surface_type=SurfaceType(env_config.get('surface_type', 'unknown')),
                    friction_coefficient=env_config.get('friction_coefficient', 0.7),
                    roughness=Roughness(env_config.get('roughness', 'medium')),
                    obstacles=obstacles
                )

                environments[env_type] = params
                logger.info(f"Parsed environment: {env_type.value} - {params.name}")

            except (ValueError, KeyError) as e:
                logger.error(f"Failed to parse environment {env_key}: {e}")

        return environments

    def _parse_dimension(self, dim_str: Optional[str]) -> Optional[float]:
        """
        치수 문자열 파싱 (예: "15cm" -> 0.15)

        Args:
            dim_str: 치수 문자열

        Returns:
            미터 단위 치수
        """
        if dim_str is None or dim_str == 'none':
            return None

        try:
            # 숫자와 단위 분리
            import re
            match = re.match(r'([\d.]+)\s*(\w+)', str(dim_str))
            if match:
                value = float(match.group(1))
                unit = match.group(2).lower()

                # 단위 변환
                conversions = {
                    'mm': 0.001,
                    'cm': 0.01,
                    'm': 1.0,
                    'km': 1000.0
                }

                return value * conversions.get(unit, 1.0)

        except Exception as e:
            logger.warning(f"Failed to parse dimension '{dim_str}': {e}")

        return None

    def set_environment(self, env_type: EnvironmentType) -> EnvironmentParameters:
        """
        현재 환경 설정

        Args:
            env_type: 환경 타입

        Returns:
            환경 파라미터
        """
        if env_type not in self.environments:
            raise ValueError(f"Environment {env_type} not found")

        self.current_environment = self.environments[env_type]
        logger.info(f"Environment set to: {self.current_environment.name}")

        return self.current_environment

    def get_environment(self, env_type: EnvironmentType) -> EnvironmentParameters:
        """특정 환경 파라미터 가져오기"""
        return self.environments.get(env_type)

    def get_current_environment(self) -> Optional[EnvironmentParameters]:
        """현재 환경 파라미터 반환"""
        return self.current_environment

    def calculate_path_deviation(self, actual_path: np.ndarray,
                                 target_path: np.ndarray) -> Dict:
        """
        경로 이탈 계산 (환경 특성 고려)

        Args:
            actual_path: 실제 경로 좌표 (Nx2)
            target_path: 목표 경로 좌표 (Nx2)

        Returns:
            경로 이탈 통계
        """
        if self.current_environment is None:
            raise ValueError("Environment not set")

        # 횡방향 오차 계산
        lateral_errors = []

        for i in range(len(actual_path)):
            # 가장 가까운 목표 경로 점 찾기
            distances = np.linalg.norm(target_path - actual_path[i], axis=1)
            min_dist = np.min(distances)
            lateral_errors.append(min_dist)

        lateral_errors = np.array(lateral_errors)

        # 환경에 따른 오차 조정
        roughness_factor = self.current_environment.get_surface_roughness_value()
        adjusted_errors = lateral_errors * (1.0 + roughness_factor * 0.2)

        # 통계 계산
        stats = {
            'mean_error': np.mean(lateral_errors),
            'std_error': np.std(lateral_errors),
            'max_error': np.max(lateral_errors),
            'min_error': np.min(lateral_errors),
            'adjusted_mean_error': np.mean(adjusted_errors),
            'adjusted_std_error': np.std(adjusted_errors),
            '95_percentile': np.percentile(lateral_errors, 95),
            'within_tolerance_ratio': np.sum(lateral_errors <= 0.07) / len(lateral_errors),
            'environment': self.current_environment.name,
            'roughness_factor': roughness_factor
        }

        logger.info(f"Path deviation - Mean: {stats['mean_error']*1000:.2f}mm, "
                   f"Max: {stats['max_error']*1000:.2f}mm, "
                   f"Within 70mm: {stats['within_tolerance_ratio']*100:.1f}%")

        return stats

    def estimate_required_power(self, speed: float, mass: float) -> float:
        """
        필요 동력 추정 (환경 특성 고려)

        Args:
            speed: 속도 (m/s)
            mass: 차량 질량 (kg)

        Returns:
            필요 동력 (W)
        """
        if self.current_environment is None:
            raise ValueError("Environment not set")

        g = 9.81  # 중력 가속도

        # 구름 저항
        rolling_resistance = (self.current_environment.rolling_resistance *
                            mass * g * speed)

        # 공기 저항
        air_resistance = 0.5 * 1.225 * 0.5 * speed**3  # 간단한 추정

        # 경사 저항
        grade_rad = np.radians(self.current_environment.grade)
        grade_resistance = mass * g * np.sin(grade_rad) * speed

        # 표면 거칠기에 따른 추가 저항
        roughness_resistance = (self.current_environment.get_surface_roughness_value() *
                               mass * g * 0.02 * speed)

        total_power = (rolling_resistance + air_resistance +
                      grade_resistance + roughness_resistance)

        logger.debug(f"Estimated power: {total_power:.2f}W at {speed:.2f}m/s "
                    f"in {self.current_environment.name}")

        return total_power

    def get_all_environments(self) -> Dict[EnvironmentType, EnvironmentParameters]:
        """모든 환경 파라미터 반환"""
        return self.environments.copy()

    def export_environment_config(self) -> Dict:
        """환경 설정을 딕셔너리로 내보내기"""
        export_data = {}

        for env_type, params in self.environments.items():
            export_data[env_type.value] = {
                'name': params.name,
                'surface_type': params.surface_type.value,
                'friction_coefficient': params.friction_coefficient,
                'roughness': params.roughness.value,
                'obstacles': [
                    {
                        'type': obs.type,
                        'density': obs.density,
                        'depth': obs.depth,
                        'height': obs.height,
                        'width': obs.width
                    }
                    for obs in params.obstacles
                ]
            }

        return export_data


class EnvironmentSimulator:
    """
    환경 시뮬레이터
    실제 환경의 물리적 특성 시뮬레이션
    """

    def __init__(self, environment: EnvironmentParameters):
        """
        Args:
            environment: 환경 파라미터
        """
        self.environment = environment
        self.time = 0.0

    def simulate_surface_disturbance(self, position: np.ndarray,
                                    speed: float) -> np.ndarray:
        """
        노면 교란 시뮬레이션

        Args:
            position: 현재 위치 [x, y]
            speed: 속도 (m/s)

        Returns:
            교란 벡터 [dx, dy]
        """
        roughness = self.environment.get_surface_roughness_value()

        # 위치 기반 노이즈
        np.random.seed(int(position[0] * 1000 + position[1] * 1000))
        position_noise = np.random.randn(2) * roughness * 0.01

        # 속도 기반 노이즈 (속도가 높을수록 큰 교란)
        speed_noise = np.random.randn(2) * roughness * 0.005 * speed

        total_disturbance = position_noise + speed_noise

        return total_disturbance

    def apply_friction_model(self, velocity: np.ndarray,
                            applied_force: np.ndarray,
                            mass: float, dt: float) -> np.ndarray:
        """
        마찰 모델 적용

        Args:
            velocity: 현재 속도 벡터
            applied_force: 적용된 힘
            mass: 질량
            dt: 시간 간격

        Returns:
            새로운 속도 벡터
        """
        # 마찰력
        friction_coef = self.environment.get_effective_friction(np.linalg.norm(velocity))
        friction_force = -friction_coef * mass * 9.81 * velocity / (np.linalg.norm(velocity) + 1e-6)

        # 총 힘
        total_force = applied_force + friction_force

        # 가속도 및 속도 업데이트
        acceleration = total_force / mass
        new_velocity = velocity + acceleration * dt

        self.time += dt

        return new_velocity
