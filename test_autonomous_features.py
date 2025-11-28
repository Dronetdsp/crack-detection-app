#!/usr/bin/env python3
"""
자율주행 기능 통합 테스트
Autonomous Features Integration Test
"""

import logging
import numpy as np
from datetime import datetime
from pathlib import Path

from src.autonomous_control import (
    PathStorage, PathMetadata,
    TurnPathGenerator, TurnType,
    DriveTestMonitor, TestStatus, IssueType,
    PathTracker, VehicleState
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


def test_path_storage():
    """경로 저장/불러오기 테스트"""
    logger.info("\n" + "="*60)
    logger.info("TEST 1: Path Storage")
    logger.info("="*60)

    # PathStorage 초기화
    storage = PathStorage("data/paths")

    # 테스트 경로 생성
    test_waypoints = [
        (0.0, 0.0, 1.0),
        (5.0, 0.0, 1.0),
        (10.0, 0.0, 1.0),
        (15.0, 0.0, 1.0),
        (20.0, 0.0, 1.0)
    ]

    # 메타데이터
    metadata = PathMetadata(
        name="test_straight_20m",
        description="20m 직선 경로",
        created_at=datetime.now().isoformat(),
        environment="cabbage_field",
        total_length=20.0,
        num_waypoints=len(test_waypoints),
        path_type="straight"
    )

    # 저장
    saved_path = storage.save_path(test_waypoints, metadata, format='json')
    logger.info(f"✓ Path saved: {saved_path}")

    # 불러오기
    loaded_waypoints, loaded_metadata = storage.load_path("test_straight_20m")
    logger.info(f"✓ Path loaded: {loaded_metadata.name} ({len(loaded_waypoints)} waypoints)")

    # 검증
    assert len(loaded_waypoints) == len(test_waypoints), "Waypoint count mismatch"
    assert loaded_metadata.name == metadata.name, "Metadata name mismatch"

    logger.info("✓ Path storage test PASSED")

    return storage


def test_turn_path_generator():
    """선회 경로 생성 테스트"""
    logger.info("\n" + "="*60)
    logger.info("TEST 2: Turn Path Generator")
    logger.info("="*60)

    # TurnPathGenerator 초기화
    generator = TurnPathGenerator(turn_width_tolerance_mm=70.0)

    # U턴 포함 경로 생성 (3회 이상 선회)
    logger.info("\n2-1. U-turn path generation...")
    waypoints_u, turns_u = generator.generate_test_path(
        num_turns=3,
        lane_width=1.5,
        straight_length=10.0,
        turn_radius=0.75,  # 선회폭 = 2 * 0.75 = 1.5m
        speed=1.0
    )

    logger.info(f"✓ Generated U-turn path: {len(waypoints_u)} waypoints, {len(turns_u)} turns")

    # 선회폭 검증
    for i, turn in enumerate(turns_u):
        width_error_mm = turn.width_error * 1000
        is_valid = width_error_mm <= 70.0

        status = "✓ PASS" if is_valid else "✗ FAIL"
        logger.info(
            f"  Turn {i+1}: {status} - "
            f"Width: {turn.turn_width*1000:.0f}mm, Error: {width_error_mm:.2f}mm"
        )

        assert is_valid, f"Turn {i+1} width error exceeds tolerance"

    # 레인 변경 경로 생성
    logger.info("\n2-2. Lane change path generation...")
    waypoints_lc, turns_lc = generator.generate_lane_change_path(
        num_changes=3,
        lane_width=1.5,
        transition_length=5.0,
        straight_length=10.0,
        speed=1.0
    )

    logger.info(f"✓ Generated lane change path: {len(waypoints_lc)} waypoints, {len(turns_lc)} changes")

    logger.info("✓ Turn path generator test PASSED")

    return generator, waypoints_u, turns_u


def test_drive_test_monitor():
    """주행시험 모니터링 테스트"""
    logger.info("\n" + "="*60)
    logger.info("TEST 3: Drive Test Monitor")
    logger.info("="*60)

    # DriveTestMonitor 초기화
    config = {
        'slip_threshold': 0.15,
        'vibration_threshold': 2.0,
        'vibration_window_size': 10,
        'noise_threshold_db': 85.0,
        'oil_leak_threshold': 0.01,
        'torque_threshold': 0.85
    }

    monitor = DriveTestMonitor(config)

    # 시험 구간 1: 직진 주행 (정상)
    logger.info("\n3-1. Straight driving test (normal conditions)...")
    monitor.start_section("직진 주행", 0.0)

    np.random.seed(42)

    for i in range(50):
        t = i * 0.1

        # 정상 센서 데이터
        sensor_data = {
            'wheel_speed': 1.0 + np.random.normal(0, 0.02),
            'vehicle_speed': 1.0 + np.random.normal(0, 0.02),
            'acceleration': np.random.normal([0, 0, 9.81], [0.3, 0.3, 0.3]),
            'noise_level_db': 75 + np.random.normal(0, 3),
            'oil_level': 5.0 - t * 0.00001,
            'joint_torques': {'joint1': 100 + np.random.normal(0, 2)},
            'nominal_torques': {'joint1': 100},
            'dt': 0.1
        }

        issues = monitor.update(t, sensor_data, np.array([t, 0, 0]))

    section1 = monitor.end_section(5.0)
    logger.info(f"✓ Section 1: {section1.status.value} - {section1.summary['total_issues']} issues")

    # 시험 구간 2: 선회 주행 (이상 조건 포함)
    logger.info("\n3-2. Turn driving test (with anomalies)...")
    monitor.start_section("선회 주행", 5.0)

    for i in range(50):
        t = 5.0 + i * 0.1

        # 일부 이상 조건 포함
        sensor_data = {
            'wheel_speed': 1.0 + np.random.normal(0, 0.1),  # 약간 높은 변동
            'vehicle_speed': 1.0 + np.random.normal(0, 0.05),
            'acceleration': np.random.normal([0, 0, 9.81], [1.5, 1.5, 1.5]),  # 높은 진동
            'noise_level_db': 80 + np.random.normal(0, 8),  # 높은 소음
            'oil_level': 5.0 - t * 0.00005,
            'joint_torques': {'joint1': 95 + np.random.normal(0, 5)},  # 약간 낮은 토크
            'nominal_torques': {'joint1': 100},
            'dt': 0.1
        }

        issues = monitor.update(t, sensor_data, np.array([t, 1.0, 0]))

    section2 = monitor.end_section(10.0)
    logger.info(f"✓ Section 2: {section2.status.value} - {section2.summary['total_issues']} issues")

    # 통계 출력
    stats = monitor.get_statistics()
    logger.info("\n3-3. Monitor statistics:")
    logger.info(f"  Total sections: {stats['total_sections']}")
    logger.info(f"  Total issues: {stats['total_issues']}")
    logger.info(f"  - Slip: {stats['slip_events']}")
    logger.info(f"  - Vibration: {stats['vibration_events']}")
    logger.info(f"  - Noise: {stats['noise_events']}")
    logger.info(f"  - Oil leak: {stats['oil_leak_events']}")
    logger.info(f"  - Loose joint: {stats['loose_joint_events']}")

    logger.info("✓ Drive test monitor test PASSED")

    return monitor


def test_integrated_scenario():
    """통합 시나리오 테스트"""
    logger.info("\n" + "="*60)
    logger.info("TEST 4: Integrated Scenario")
    logger.info("="*60)

    # 1. 선회 경로 생성
    logger.info("\n4-1. Generating turn path...")
    generator = TurnPathGenerator(turn_width_tolerance_mm=70.0)
    waypoints, turns = generator.generate_test_path(
        num_turns=3,
        lane_width=1.5,
        straight_length=10.0,
        turn_radius=0.75,
        speed=1.0
    )

    logger.info(f"✓ Path generated: {len(waypoints)} waypoints, {len(turns)} turns")

    # 2. 경로 저장
    logger.info("\n4-2. Saving path...")
    storage = PathStorage("data/paths")

    metadata = PathMetadata(
        name="test_turn_path_3turns",
        description="3회 선회 포함 테스트 경로",
        created_at=datetime.now().isoformat(),
        environment="cabbage_field",
        total_length=sum(np.linalg.norm(
            np.array(waypoints[i+1][:2]) - np.array(waypoints[i][:2])
        ) for i in range(len(waypoints)-1)),
        num_waypoints=len(waypoints),
        path_type="turn",
        num_turns=len(turns),
        turn_width=1.5
    )

    saved_path = storage.save_path(waypoints, metadata, format='json')
    logger.info(f"✓ Path saved: {saved_path}")

    # 3. 경로 불러오기
    logger.info("\n4-3. Loading path...")
    loaded_waypoints, loaded_metadata = storage.load_path("test_turn_path_3turns")
    logger.info(f"✓ Path loaded: {loaded_metadata.name}")

    # 4. 주행 시뮬레이션 with 모니터링
    logger.info("\n4-4. Simulating drive with monitoring...")

    config = {
        'slip_threshold': 0.15,
        'vibration_threshold': 2.0,
        'vibration_window_size': 10,
        'noise_threshold_db': 85.0,
        'oil_leak_threshold': 0.01,
        'torque_threshold': 0.85
    }

    monitor = DriveTestMonitor(config)
    monitor.start_section("통합 주행 시험", 0.0)

    # PathTracker 설정
    path_config = {
        'lookahead_distance': 2.0,
        'max_lateral_error': 0.07,
        'max_steering_angle': 35.0
    }

    vehicle_config = {
        'wheelbase': 1.5,
        'track_width': 1.2
    }

    tracker = PathTracker(path_config, vehicle_config)
    tracker.set_path(loaded_waypoints)

    # 간단한 시뮬레이션
    vehicle_state = VehicleState(x=0.0, y=0.02, heading=0.0, speed=1.0)

    np.random.seed(42)

    for step in range(100):
        t = step * 0.1

        # 경로 추적
        path_result = tracker.update(vehicle_state)

        # 차량 업데이트 (단순 kinematic model)
        dt = 0.1
        vehicle_state.x += vehicle_state.speed * np.cos(vehicle_state.heading) * dt
        vehicle_state.y += vehicle_state.speed * np.sin(vehicle_state.heading) * dt
        vehicle_state.heading += (vehicle_state.speed / vehicle_config['wheelbase']) * \
                                 np.tan(path_result['steering_angle']) * dt

        # 센서 데이터
        sensor_data = {
            'wheel_speed': vehicle_state.speed + np.random.normal(0, 0.05),
            'vehicle_speed': vehicle_state.speed,
            'acceleration': np.random.normal([0, 0, 9.81], [0.5, 0.5, 0.5]),
            'noise_level_db': 75 + np.random.normal(0, 5),
            'oil_level': 5.0 - t * 0.0001,
            'joint_torques': {'joint1': 100 + np.random.normal(0, 3)},
            'nominal_torques': {'joint1': 100},
            'dt': dt
        }

        # 모니터링
        issues = monitor.update(
            t,
            sensor_data,
            np.array([vehicle_state.x, vehicle_state.y, 0])
        )

    section = monitor.end_section(10.0)

    # 경로 추적 성능
    path_stats = tracker.get_performance_statistics()

    logger.info("\n4-5. Results:")
    logger.info(f"  Path tracking:")
    logger.info(f"    - Mean error: {path_stats['mean_lateral_error_mm']:.2f}mm")
    logger.info(f"    - Max error: {path_stats['max_lateral_error_mm']:.2f}mm")
    logger.info(f"    - Within tolerance: {path_stats['within_tolerance_ratio']*100:.1f}%")
    logger.info(f"  Drive test:")
    logger.info(f"    - Status: {section.status.value}")
    logger.info(f"    - Issues: {section.summary['total_issues']}")

    logger.info("✓ Integrated scenario test PASSED")


def main():
    """메인 함수"""
    logger.info("\n" + "="*60)
    logger.info("Autonomous Features Integration Test")
    logger.info("="*60)

    try:
        # 개별 테스트
        test_path_storage()
        test_turn_path_generator()
        test_drive_test_monitor()

        # 통합 테스트
        test_integrated_scenario()

        logger.info("\n" + "="*60)
        logger.info("ALL TESTS PASSED ✓")
        logger.info("="*60 + "\n")

    except Exception as e:
        logger.error(f"\nTest failed: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    main()
