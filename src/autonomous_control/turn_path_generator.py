"""
선회 경로 생성기
Turn Path Generator for Autonomous Navigation Testing
- 3회 이상 선회 포함
- 선회폭 설정폭의 ±70mm 이내
"""

import numpy as np
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class TurnType(Enum):
    """선회 타입"""
    U_TURN = "u_turn"  # U자 턴
    RIGHT_ANGLE = "right_angle"  # 직각 턴
    SMOOTH_CURVE = "smooth_curve"  # 부드러운 곡선
    LANE_CHANGE = "lane_change"  # 레인 변경


@dataclass
class TurnSegment:
    """선회 구간"""
    start_idx: int
    end_idx: int
    turn_type: TurnType
    turn_radius: float
    turn_width: float  # 실제 선회폭
    target_width: float  # 목표 선회폭
    width_error: float  # 선회폭 오차


class TurnPathGenerator:
    """
    선회 경로 생성기
    자율주행 시험을 위한 선회 경로 생성
    """

    def __init__(self, turn_width_tolerance_mm: float = 70.0):
        """
        Args:
            turn_width_tolerance_mm: 선회폭 허용 오차 (mm)
        """
        self.turn_width_tolerance = turn_width_tolerance_mm / 1000.0  # mm to meters

        logger.info(f"TurnPathGenerator initialized - tolerance: {turn_width_tolerance_mm}mm")

    def generate_test_path(self, num_turns: int = 3,
                          lane_width: float = 1.5,
                          straight_length: float = 10.0,
                          turn_radius: float = 2.0,
                          num_points_per_segment: int = 50,
                          speed: float = 1.0) -> Tuple[List[Tuple[float, float, float]], List[TurnSegment]]:
        """
        시험용 선회 경로 생성

        Args:
            num_turns: 선회 횟수 (최소 3회)
            lane_width: 레인 폭 (m)
            straight_length: 직선 구간 길이 (m)
            turn_radius: 선회 반경 (m)
            num_points_per_segment: 구간당 포인트 수
            speed: 주행 속도 (m/s)

        Returns:
            (waypoints, turn_segments) 튜플
        """
        if num_turns < 3:
            logger.warning(f"num_turns={num_turns} < 3, setting to 3")
            num_turns = 3

        waypoints = []
        turn_segments = []

        current_x = 0.0
        current_y = 0.0
        current_heading = 0.0  # radians

        for turn_idx in range(num_turns + 1):
            # 직선 구간
            straight_waypoints = self._generate_straight_segment(
                start_x=current_x,
                start_y=current_y,
                heading=current_heading,
                length=straight_length,
                num_points=num_points_per_segment,
                speed=speed
            )

            start_idx = len(waypoints)
            waypoints.extend(straight_waypoints)

            # 마지막 점 위치 업데이트
            current_x = straight_waypoints[-1][0]
            current_y = straight_waypoints[-1][1]

            # 마지막 직선이 아니면 선회 추가
            if turn_idx < num_turns:
                # 선회 방향 결정 (지그재그 패턴)
                turn_direction = 1 if turn_idx % 2 == 0 else -1

                # U턴 생성
                turn_waypoints, actual_width = self._generate_u_turn(
                    start_x=current_x,
                    start_y=current_y,
                    heading=current_heading,
                    turn_radius=turn_radius,
                    lane_width=lane_width,
                    direction=turn_direction,
                    num_points=num_points_per_segment,
                    speed=speed
                )

                turn_start_idx = len(waypoints)
                waypoints.extend(turn_waypoints)
                turn_end_idx = len(waypoints) - 1

                # 선회 구간 정보 저장
                width_error = abs(actual_width - lane_width)
                turn_segment = TurnSegment(
                    start_idx=turn_start_idx,
                    end_idx=turn_end_idx,
                    turn_type=TurnType.U_TURN,
                    turn_radius=turn_radius,
                    turn_width=actual_width,
                    target_width=lane_width,
                    width_error=width_error
                )
                turn_segments.append(turn_segment)

                # 위치 및 헤딩 업데이트
                current_x = turn_waypoints[-1][0]
                current_y = turn_waypoints[-1][1]
                current_heading += np.pi  # 180도 회전

        logger.info(f"Generated test path: {len(waypoints)} waypoints, {len(turn_segments)} turns")

        # 선회폭 검증
        self._validate_turn_widths(turn_segments)

        return waypoints, turn_segments

    def _generate_straight_segment(self, start_x: float, start_y: float,
                                   heading: float, length: float,
                                   num_points: int, speed: float) -> List[Tuple[float, float, float]]:
        """직선 구간 생성"""
        waypoints = []

        for i in range(num_points):
            t = i / (num_points - 1) if num_points > 1 else 0
            distance = t * length

            x = start_x + distance * np.cos(heading)
            y = start_y + distance * np.sin(heading)

            waypoints.append((x, y, speed))

        return waypoints

    def _generate_u_turn(self, start_x: float, start_y: float,
                        heading: float, turn_radius: float,
                        lane_width: float, direction: int,
                        num_points: int, speed: float) -> Tuple[List[Tuple[float, float, float]], float]:
        """
        U턴 생성

        Args:
            direction: 1 (왼쪽) 또는 -1 (오른쪽)

        Returns:
            (waypoints, actual_lane_width)
        """
        waypoints = []

        # U턴 중심점 계산
        center_offset = turn_radius * direction
        center_x = start_x + center_offset * np.cos(heading + np.pi/2)
        center_y = start_y + center_offset * np.sin(heading + np.pi/2)

        # U턴 경로 생성 (180도 회전)
        start_angle = heading - direction * np.pi/2
        end_angle = start_angle + direction * np.pi

        for i in range(num_points):
            t = i / (num_points - 1) if num_points > 1 else 0
            angle = start_angle + (end_angle - start_angle) * t

            x = center_x + turn_radius * np.cos(angle)
            y = center_y + turn_radius * np.sin(angle)

            waypoints.append((x, y, speed))

        # 실제 선회폭 계산
        actual_width = 2 * turn_radius

        return waypoints, actual_width

    def _validate_turn_widths(self, turn_segments: List[TurnSegment]):
        """선회폭 검증"""
        logger.info("\n=== Turn Width Validation ===")

        for i, segment in enumerate(turn_segments):
            width_error_mm = segment.width_error * 1000
            is_valid = width_error_mm <= self.turn_width_tolerance * 1000

            status = "✓ PASS" if is_valid else "✗ FAIL"

            logger.info(
                f"Turn {i+1}: {status} - "
                f"Target: {segment.target_width*1000:.0f}mm, "
                f"Actual: {segment.turn_width*1000:.0f}mm, "
                f"Error: {width_error_mm:.2f}mm"
            )

            if not is_valid:
                logger.warning(
                    f"Turn {i+1} width error ({width_error_mm:.2f}mm) "
                    f"exceeds tolerance ({self.turn_width_tolerance*1000:.0f}mm)"
                )

    def generate_lane_change_path(self, num_changes: int = 3,
                                  lane_width: float = 1.5,
                                  transition_length: float = 5.0,
                                  straight_length: float = 10.0,
                                  num_points_per_segment: int = 50,
                                  speed: float = 1.0) -> Tuple[List[Tuple[float, float, float]], List[TurnSegment]]:
        """
        레인 변경 경로 생성

        Args:
            num_changes: 레인 변경 횟수
            lane_width: 레인 폭 (m)
            transition_length: 레인 변경 전환 길이 (m)
            straight_length: 직선 구간 길이 (m)
            num_points_per_segment: 구간당 포인트 수
            speed: 주행 속도 (m/s)

        Returns:
            (waypoints, turn_segments) 튜플
        """
        if num_changes < 3:
            logger.warning(f"num_changes={num_changes} < 3, setting to 3")
            num_changes = 3

        waypoints = []
        turn_segments = []

        current_x = 0.0
        current_y = 0.0
        current_lane = 0  # 0: 중앙, 1: 오른쪽, -1: 왼쪽

        for change_idx in range(num_changes + 1):
            # 직선 구간
            straight_waypoints = self._generate_straight_segment(
                start_x=current_x,
                start_y=current_y,
                heading=0.0,
                length=straight_length,
                num_points=num_points_per_segment,
                speed=speed
            )

            waypoints.extend(straight_waypoints)
            current_x = straight_waypoints[-1][0]

            # 마지막이 아니면 레인 변경 추가
            if change_idx < num_changes:
                # 다음 레인 결정
                next_lane = 1 if current_lane <= 0 else -1
                lane_offset = (next_lane - current_lane) * lane_width

                # 레인 변경 경로 생성 (sigmoid 곡선)
                lane_change_waypoints = self._generate_smooth_transition(
                    start_x=current_x,
                    start_y=current_y,
                    length=transition_length,
                    lateral_offset=lane_offset,
                    num_points=num_points_per_segment,
                    speed=speed
                )

                turn_start_idx = len(waypoints)
                waypoints.extend(lane_change_waypoints)
                turn_end_idx = len(waypoints) - 1

                # 선회 구간 정보 저장
                actual_width = abs(lane_offset)
                width_error = abs(actual_width - lane_width)

                turn_segment = TurnSegment(
                    start_idx=turn_start_idx,
                    end_idx=turn_end_idx,
                    turn_type=TurnType.LANE_CHANGE,
                    turn_radius=transition_length / 2,
                    turn_width=actual_width,
                    target_width=lane_width,
                    width_error=width_error
                )
                turn_segments.append(turn_segment)

                # 위치 업데이트
                current_x = lane_change_waypoints[-1][0]
                current_y = lane_change_waypoints[-1][1]
                current_lane = next_lane

        logger.info(f"Generated lane change path: {len(waypoints)} waypoints, {len(turn_segments)} changes")

        # 선회폭 검증
        self._validate_turn_widths(turn_segments)

        return waypoints, turn_segments

    def _generate_smooth_transition(self, start_x: float, start_y: float,
                                   length: float, lateral_offset: float,
                                   num_points: int, speed: float) -> List[Tuple[float, float, float]]:
        """부드러운 전환 경로 생성 (sigmoid 함수 사용)"""
        waypoints = []

        for i in range(num_points):
            t = i / (num_points - 1) if num_points > 1 else 0

            # Sigmoid 함수로 부드러운 전환
            # s(t) = 1 / (1 + e^(-k*(t-0.5)))
            # k=6으로 설정하여 부드러운 S자 곡선
            k = 6
            sigmoid_t = 1 / (1 + np.exp(-k * (t - 0.5)))

            x = start_x + t * length
            y = start_y + sigmoid_t * lateral_offset

            waypoints.append((x, y, speed))

        return waypoints

    def analyze_path_turns(self, waypoints: List[Tuple[float, float, float]],
                          curvature_threshold: float = 0.1) -> List[TurnSegment]:
        """
        경로에서 선회 구간 분석

        Args:
            waypoints: 경로점 리스트
            curvature_threshold: 선회 판단 곡률 임계값

        Returns:
            선회 구간 리스트
        """
        if len(waypoints) < 3:
            return []

        # 곡률 계산
        curvatures = []
        for i in range(1, len(waypoints) - 1):
            p1 = np.array(waypoints[i-1][:2])
            p2 = np.array(waypoints[i][:2])
            p3 = np.array(waypoints[i+1][:2])

            # Menger curvature
            area = 0.5 * abs(
                (p2[0] - p1[0]) * (p3[1] - p1[1]) -
                (p3[0] - p1[0]) * (p2[1] - p1[1])
            )

            d12 = np.linalg.norm(p2 - p1)
            d23 = np.linalg.norm(p3 - p2)
            d31 = np.linalg.norm(p1 - p3)

            if d12 * d23 * d31 > 0:
                curvature = 4 * area / (d12 * d23 * d31)
            else:
                curvature = 0

            curvatures.append(curvature)

        # 선회 구간 찾기
        turn_segments = []
        in_turn = False
        turn_start = 0

        for i, curv in enumerate(curvatures):
            if curv > curvature_threshold and not in_turn:
                # 선회 시작
                in_turn = True
                turn_start = i

            elif curv <= curvature_threshold and in_turn:
                # 선회 종료
                in_turn = False

                # 선회 구간 정보 계산
                turn_points = waypoints[turn_start:i+2]
                turn_radius = self._estimate_turn_radius(turn_points)

                segment = TurnSegment(
                    start_idx=turn_start,
                    end_idx=i+1,
                    turn_type=TurnType.SMOOTH_CURVE,
                    turn_radius=turn_radius,
                    turn_width=2 * turn_radius,
                    target_width=0.0,
                    width_error=0.0
                )
                turn_segments.append(segment)

        logger.info(f"Analyzed path: found {len(turn_segments)} turn segments")

        return turn_segments

    def _estimate_turn_radius(self, waypoints: List[Tuple[float, float, float]]) -> float:
        """선회 반경 추정"""
        if len(waypoints) < 3:
            return 0.0

        # 3점을 이용한 원의 반지름 계산
        p1 = np.array(waypoints[0][:2])
        p2 = np.array(waypoints[len(waypoints)//2][:2])
        p3 = np.array(waypoints[-1][:2])

        # 외접원 반지름
        a = np.linalg.norm(p2 - p1)
        b = np.linalg.norm(p3 - p2)
        c = np.linalg.norm(p1 - p3)

        s = (a + b + c) / 2  # 반둘레

        if s * (s - a) * (s - b) * (s - c) <= 0:
            return 0.0

        area = np.sqrt(s * (s - a) * (s - b) * (s - c))

        if area < 1e-6:
            return 0.0

        radius = (a * b * c) / (4 * area)

        return radius


# 테스트 코드
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("\n=== Turn Path Generator Test ===\n")

    # 생성기 초기화
    generator = TurnPathGenerator(turn_width_tolerance_mm=70.0)

    # U턴 포함 경로 생성
    print("1. Generating U-turn test path...")
    waypoints_u, turns_u = generator.generate_test_path(
        num_turns=3,
        lane_width=1.5,
        straight_length=10.0,
        turn_radius=0.75,  # 선회폭 = 2 * 0.75 = 1.5m
        speed=1.0
    )

    print(f"\nGenerated path with {len(waypoints_u)} waypoints and {len(turns_u)} turns")

    # 레인 변경 경로 생성
    print("\n2. Generating lane change path...")
    waypoints_lc, turns_lc = generator.generate_lane_change_path(
        num_changes=3,
        lane_width=1.5,
        transition_length=5.0,
        straight_length=10.0,
        speed=1.0
    )

    print(f"\nGenerated path with {len(waypoints_lc)} waypoints and {len(turns_lc)} lane changes")

    # 경로 분석
    print("\n3. Analyzing path turns...")
    detected_turns = generator.analyze_path_turns(waypoints_u, curvature_threshold=0.1)
    print(f"Detected {len(detected_turns)} turn segments in the path")
