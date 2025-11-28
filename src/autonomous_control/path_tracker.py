"""
경로 추적 모듈
70mm 오차 허용범위 내 정밀 경로 추종
"""

import numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict
import logging

logger = logging.getLogger(__name__)


@dataclass
class Waypoint:
    """경로점"""
    x: float
    y: float
    heading: float = 0.0  # radians
    speed: float = 1.0  # m/s


@dataclass
class VehicleState:
    """차량 상태"""
    x: float
    y: float
    heading: float  # radians
    speed: float  # m/s
    steering_angle: float = 0.0  # radians


class PurePursuitController:
    """
    Pure Pursuit 경로 추종 제어기
    차량이 목표 경로를 추종하도록 조향각 계산
    """

    def __init__(self, wheelbase: float, lookahead_distance: float = 2.0,
                 lookahead_gain: float = 0.5, max_steering_angle: float = 35.0):
        """
        Args:
            wheelbase: 축간 거리 (m)
            lookahead_distance: 전방 주시 거리 (m)
            lookahead_gain: 속도 기반 전방 주시 거리 게인
            max_steering_angle: 최대 조향각 (degrees)
        """
        self.wheelbase = wheelbase
        self.base_lookahead = lookahead_distance
        self.lookahead_gain = lookahead_gain
        self.max_steering_angle = np.radians(max_steering_angle)

        logger.info(f"PurePursuit initialized - "
                   f"wheelbase: {wheelbase}m, "
                   f"lookahead: {lookahead_distance}m")

    def compute_steering_angle(self, vehicle_state: VehicleState,
                               path: List[Waypoint]) -> Tuple[float, float, int]:
        """
        조향각 계산

        Args:
            vehicle_state: 현재 차량 상태
            path: 목표 경로 (waypoint 리스트)

        Returns:
            (조향각 (rad), 횡방향 오차 (m), 목표 waypoint 인덱스)
        """
        if not path:
            return 0.0, 0.0, -1

        # 동적 전방 주시 거리 계산
        lookahead = self.base_lookahead + self.lookahead_gain * vehicle_state.speed

        # 전방 주시 점 찾기
        target_idx, target_point = self._find_lookahead_point(
            vehicle_state, path, lookahead
        )

        if target_point is None:
            return 0.0, 0.0, -1

        # 차량 좌표계로 변환
        local_x, local_y = self._global_to_local(
            vehicle_state, target_point
        )

        # Pure Pursuit 공식: R = L² / (2 * local_y)
        # 조향각 δ = arctan(2 * wheelbase * local_y / L²)
        lookahead_actual = np.sqrt(local_x**2 + local_y**2)

        if lookahead_actual < 0.1:
            steering_angle = 0.0
        else:
            steering_angle = np.arctan2(2.0 * self.wheelbase * local_y,
                                       lookahead_actual**2)

        # 조향각 제한
        steering_angle = np.clip(steering_angle,
                                -self.max_steering_angle,
                                self.max_steering_angle)

        # 횡방향 오차 계산 (현재 위치에서 가장 가까운 경로점까지의 거리)
        lateral_error = self._calculate_lateral_error(vehicle_state, path)

        return steering_angle, lateral_error, target_idx

    def _find_lookahead_point(self, vehicle_state: VehicleState,
                             path: List[Waypoint],
                             lookahead: float) -> Tuple[int, Optional[Waypoint]]:
        """
        전방 주시 점 찾기

        Returns:
            (waypoint 인덱스, waypoint)
        """
        vehicle_pos = np.array([vehicle_state.x, vehicle_state.y])

        # 모든 경로점과의 거리 계산
        distances = []
        for wp in path:
            wp_pos = np.array([wp.x, wp.y])
            dist = np.linalg.norm(wp_pos - vehicle_pos)
            distances.append(dist)

        distances = np.array(distances)

        # 전방 주시 거리보다 먼 점들 중 가장 가까운 점
        valid_indices = np.where(distances >= lookahead)[0]

        if len(valid_indices) == 0:
            # 전방 주시 거리보다 먼 점이 없으면 마지막 점
            target_idx = len(path) - 1
        else:
            target_idx = valid_indices[0]

        return target_idx, path[target_idx]

    def _global_to_local(self, vehicle_state: VehicleState,
                        waypoint: Waypoint) -> Tuple[float, float]:
        """
        전역 좌표를 차량 로컬 좌표로 변환

        Returns:
            (local_x, local_y)
        """
        # 상대 위치
        dx = waypoint.x - vehicle_state.x
        dy = waypoint.y - vehicle_state.y

        # 회전 변환
        cos_heading = np.cos(-vehicle_state.heading)
        sin_heading = np.sin(-vehicle_state.heading)

        local_x = dx * cos_heading - dy * sin_heading
        local_y = dx * sin_heading + dy * cos_heading

        return local_x, local_y

    def _calculate_lateral_error(self, vehicle_state: VehicleState,
                                 path: List[Waypoint]) -> float:
        """
        횡방향 오차 계산 (차량과 가장 가까운 경로점까지의 수직 거리)

        Returns:
            횡방향 오차 (m)
        """
        vehicle_pos = np.array([vehicle_state.x, vehicle_state.y])
        min_distance = float('inf')

        for i in range(len(path) - 1):
            # 경로 세그먼트
            p1 = np.array([path[i].x, path[i].y])
            p2 = np.array([path[i+1].x, path[i+1].y])

            # 점-선분 거리 계산
            distance = self._point_to_segment_distance(vehicle_pos, p1, p2)
            min_distance = min(min_distance, distance)

        return min_distance

    def _point_to_segment_distance(self, point: np.ndarray,
                                   seg_start: np.ndarray,
                                   seg_end: np.ndarray) -> float:
        """
        점과 선분 사이의 최단 거리

        Returns:
            거리 (m)
        """
        seg_vec = seg_end - seg_start
        point_vec = point - seg_start

        seg_length_sq = np.dot(seg_vec, seg_vec)

        if seg_length_sq < 1e-6:
            return np.linalg.norm(point_vec)

        # 투영 파라미터 (0 ~ 1)
        t = max(0, min(1, np.dot(point_vec, seg_vec) / seg_length_sq))

        # 선분 상의 가장 가까운 점
        closest_point = seg_start + t * seg_vec

        # 거리 계산
        distance = np.linalg.norm(point - closest_point)

        return distance


class PathTracker:
    """
    경로 추적 시스템
    Pure Pursuit 제어와 성능 모니터링 통합
    """

    def __init__(self, config: Dict, vehicle_config: Dict):
        """
        Args:
            config: 경로 추적 설정
            vehicle_config: 차량 설정
        """
        self.config = config
        self.vehicle_config = vehicle_config

        # Pure Pursuit 제어기 초기화
        wheelbase = vehicle_config.get('wheelbase', 1.5)
        lookahead = config.get('lookahead_distance', 2.0)
        max_steering = config.get('max_steering_angle', 35.0)

        self.controller = PurePursuitController(
            wheelbase=wheelbase,
            lookahead_distance=lookahead,
            max_steering_angle=max_steering
        )

        # 경로 추적 성능 메트릭
        self.max_lateral_error = config.get('max_lateral_error', 0.07)  # 70mm
        self.performance_history = []

        # 현재 경로
        self.current_path: List[Waypoint] = []
        self.path_completed = False

        logger.info("PathTracker initialized")

    def set_path(self, waypoints: List[Tuple[float, float, float]]):
        """
        목표 경로 설정

        Args:
            waypoints: [(x, y, speed), ...] 리스트
        """
        self.current_path = []

        for i, (x, y, speed) in enumerate(waypoints):
            # 헤딩 계산 (다음 waypoint 방향)
            if i < len(waypoints) - 1:
                dx = waypoints[i+1][0] - x
                dy = waypoints[i+1][1] - y
                heading = np.arctan2(dy, dx)
            else:
                # 마지막 점은 이전 점과 동일한 헤딩
                if i > 0:
                    dx = x - waypoints[i-1][0]
                    dy = y - waypoints[i-1][1]
                    heading = np.arctan2(dy, dx)
                else:
                    heading = 0.0

            wp = Waypoint(x=x, y=y, heading=heading, speed=speed)
            self.current_path.append(wp)

        self.path_completed = False
        logger.info(f"Path set with {len(self.current_path)} waypoints")

    def update(self, vehicle_state: VehicleState) -> Dict:
        """
        경로 추적 업데이트

        Args:
            vehicle_state: 현재 차량 상태

        Returns:
            제어 명령 및 성능 메트릭
        """
        if not self.current_path:
            logger.warning("No path set")
            return {
                'steering_angle': 0.0,
                'lateral_error': 0.0,
                'status': 'no_path'
            }

        # 조향각 계산
        steering_angle, lateral_error, target_idx = \
            self.controller.compute_steering_angle(vehicle_state, self.current_path)

        # 성능 메트릭
        within_tolerance = abs(lateral_error) <= self.max_lateral_error

        performance = {
            'steering_angle': steering_angle,
            'steering_angle_deg': np.degrees(steering_angle),
            'lateral_error': lateral_error,
            'lateral_error_mm': lateral_error * 1000,
            'within_tolerance': within_tolerance,
            'target_waypoint_idx': target_idx,
            'path_progress': target_idx / len(self.current_path) if self.current_path else 0.0,
            'status': 'tracking'
        }

        # 경로 완료 확인
        if target_idx >= len(self.current_path) - 1:
            vehicle_pos = np.array([vehicle_state.x, vehicle_state.y])
            last_wp_pos = np.array([self.current_path[-1].x, self.current_path[-1].y])
            distance_to_end = np.linalg.norm(vehicle_pos - last_wp_pos)

            if distance_to_end < 0.5:  # 50cm 이내
                self.path_completed = True
                performance['status'] = 'completed'

        # 성능 이력 저장
        self.performance_history.append(performance)

        # 경고 로그
        if not within_tolerance:
            logger.warning(f"Path error exceeds tolerance: "
                          f"{lateral_error*1000:.2f}mm > {self.max_lateral_error*1000:.0f}mm")

        return performance

    def get_performance_statistics(self) -> Dict:
        """
        경로 추적 성능 통계

        Returns:
            통계 딕셔너리
        """
        if not self.performance_history:
            return {'status': 'no_data'}

        lateral_errors = [p['lateral_error'] for p in self.performance_history]
        steering_angles = [p['steering_angle'] for p in self.performance_history]

        stats = {
            'mean_lateral_error': np.mean(np.abs(lateral_errors)),
            'std_lateral_error': np.std(lateral_errors),
            'max_lateral_error': np.max(np.abs(lateral_errors)),
            'mean_lateral_error_mm': np.mean(np.abs(lateral_errors)) * 1000,
            'max_lateral_error_mm': np.max(np.abs(lateral_errors)) * 1000,
            'within_tolerance_ratio': sum(
                abs(e) <= self.max_lateral_error for e in lateral_errors
            ) / len(lateral_errors),
            'mean_steering_angle_deg': np.degrees(np.mean(np.abs(steering_angles))),
            'max_steering_angle_deg': np.degrees(np.max(np.abs(steering_angles))),
            'total_updates': len(self.performance_history),
            'path_completed': self.path_completed
        }

        return stats

    def reset(self):
        """추적 데이터 초기화"""
        self.performance_history.clear()
        self.current_path.clear()
        self.path_completed = False
        logger.info("PathTracker reset")


def generate_test_path(path_type: str = 'straight', length: float = 20.0,
                      num_points: int = 100) -> List[Tuple[float, float, float]]:
    """
    테스트 경로 생성

    Args:
        path_type: 경로 유형 ('straight', 'curve', 'circle')
        length: 경로 길이 (m)
        num_points: 경로점 개수

    Returns:
        [(x, y, speed), ...] 리스트
    """
    waypoints = []

    if path_type == 'straight':
        # 직선 경로
        for i in range(num_points):
            x = (i / num_points) * length
            y = 0.0
            speed = 1.0
            waypoints.append((x, y, speed))

    elif path_type == 'curve':
        # S자 곡선
        for i in range(num_points):
            x = (i / num_points) * length
            y = 2.0 * np.sin(2 * np.pi * x / length)
            speed = 1.0
            waypoints.append((x, y, speed))

    elif path_type == 'circle':
        # 원형 경로
        radius = length / (2 * np.pi)
        for i in range(num_points):
            theta = (i / num_points) * 2 * np.pi
            x = radius * np.cos(theta)
            y = radius * np.sin(theta)
            speed = 1.0
            waypoints.append((x, y, speed))

    return waypoints


# 테스트 코드
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # 설정
    path_config = {
        'lookahead_distance': 2.0,
        'max_lateral_error': 0.07,
        'max_steering_angle': 35.0
    }

    vehicle_config = {
        'wheelbase': 1.5,
        'track_width': 1.2
    }

    # PathTracker 생성
    tracker = PathTracker(path_config, vehicle_config)

    # 테스트 경로 생성 (직선)
    test_path = generate_test_path('straight', length=20.0, num_points=100)
    tracker.set_path(test_path)

    # 시뮬레이션
    print("\n=== Path Tracking Simulation ===")

    vehicle_state = VehicleState(x=0.0, y=0.05, heading=0.0, speed=1.0)  # 5cm 오프셋

    for i in range(200):
        # 경로 추적 업데이트
        result = tracker.update(vehicle_state)

        # 차량 모델 (간단한 kinematic model)
        dt = 0.1
        vehicle_state.x += vehicle_state.speed * np.cos(vehicle_state.heading) * dt
        vehicle_state.y += vehicle_state.speed * np.sin(vehicle_state.heading) * dt
        vehicle_state.heading += (vehicle_state.speed / vehicle_config['wheelbase']) * \
                                 np.tan(result['steering_angle']) * dt

        if i % 20 == 0:
            print(f"Step {i}: x={vehicle_state.x:.2f}, y={vehicle_state.y:.4f}, "
                  f"error={result['lateral_error_mm']:.2f}mm, "
                  f"steering={result['steering_angle_deg']:.2f}°")

        if result['status'] == 'completed':
            break

    # 성능 통계
    stats = tracker.get_performance_statistics()
    print("\n=== Performance Statistics ===")
    for key, value in stats.items():
        print(f"{key}: {value}")
