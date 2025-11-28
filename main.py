#!/usr/bin/env python3
"""
자율주행 배추 수확기 통합 시스템
Main Application Entry Point
"""

import argparse
import logging
import yaml
from pathlib import Path
import numpy as np
import time

from src.data_collection import SensorManager, SimulatedSensorManager
from src.data_collection import EnvironmentConfig, MeasurementPointTracker
from src.autonomous_control import PathTracker, SpeedController, ErrorValidator
from src.autonomous_control.speed_controller import SpeedLevel
from src.autonomous_control.path_tracker import generate_test_path, VehicleState
from src.simulation import EnvironmentSimulator
from src.visualization import RealtimeDisplay, AnalysisPlots

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


class AutonomousHarvesterSystem:
    """
    자율주행 배추 수확기 통합 시스템
    """

    def __init__(self, config_path: str):
        """
        Args:
            config_path: 설정 파일 경로
        """
        # 설정 로드
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        logger.info("=== Autonomous Cabbage Harvester System ===")
        logger.info(f"Config loaded from: {config_path}")

        # 구성요소 초기화
        self._init_components()

    def _init_components(self):
        """시스템 구성요소 초기화"""
        # 센서 관리자
        self.sensor_manager = SimulatedSensorManager(
            self.config['sensors']
        )

        # 환경 설정
        self.env_config = EnvironmentConfig(
            self.config['environments']
        )

        # 측정 포인트 추적기
        self.measurement_tracker = MeasurementPointTracker(
            self.config['measurement']
        )

        # 경로 추적기
        self.path_tracker = PathTracker(
            self.config['path_tracking'],
            self.config['vehicle']
        )

        # 속도 제어기
        self.speed_controller = SpeedController(
            self.config['speed_profiles'],
            self.config['vehicle']
        )

        # 오차 검증기
        self.error_validator = ErrorValidator(
            tolerance_mm=self.config['measurement']['path_error_tolerance']
        )

        # 시뮬레이터
        self.simulator = EnvironmentSimulator(
            self.config['simulation']
        )

        # 시각화 (선택적)
        if self.config.get('visualization', {}).get('realtime_display', False):
            self.display = RealtimeDisplay(
                self.config['visualization']
            )
        else:
            self.display = None

        logger.info("All components initialized successfully")

    def run_simulation(self, environment: str = 'cabbage_field',
                      speed_level: str = 'low',
                      duration: float = 100.0):
        """
        시뮬레이션 실행

        Args:
            environment: 환경 타입
            speed_level: 속도 수준
            duration: 시뮬레이션 시간 (초)
        """
        logger.info(f"\n{'='*60}")
        logger.info(f"Starting simulation")
        logger.info(f"Environment: {environment}")
        logger.info(f"Speed level: {speed_level}")
        logger.info(f"Duration: {duration}s")
        logger.info(f"{'='*60}\n")

        # 환경 설정
        from src.data_collection.environment_config import EnvironmentType
        env_type = EnvironmentType(environment)
        self.env_config.set_environment(env_type)
        self.simulator.set_environment(environment)

        # 속도 설정
        speed_enum = SpeedLevel(speed_level)
        self.speed_controller.set_target_speed(speed_enum)

        # 테스트 경로 생성 (20m 직선)
        test_path = generate_test_path('straight', length=20.0, num_points=100)
        self.path_tracker.set_path(test_path)

        # 초기 차량 상태
        vehicle_state = VehicleState(
            x=0.0,
            y=0.02,  # 20mm 초기 오프셋
            heading=0.0,
            speed=0.0,
            steering_angle=0.0
        )

        # 시뮬레이션 변수
        dt = self.config['simulation']['timestep']
        time_elapsed = 0.0
        step_count = 0

        # 데이터 수집 시작
        self.sensor_manager.start_collection()
        self.measurement_tracker.start_new_section()

        logger.info("Simulation running...")

        # 시뮬레이션 루프
        while time_elapsed < duration:
            # 경로 추적
            path_result = self.path_tracker.update(vehicle_state)

            # 속도 제어
            current_rpm = self.speed_controller.rpm_controller.speed_to_rpm(
                vehicle_state.speed
            )
            speed_result = self.speed_controller.update(
                current_rpm,
                vehicle_state.speed,
                dt
            )

            # 제어 명령 통합
            control_input = {
                'steering_angle': path_result['steering_angle'],
                'throttle': speed_result['throttle']
            }

            # 시뮬레이터 업데이트
            sim_state = {
                'x': vehicle_state.x,
                'y': vehicle_state.y,
                'heading': vehicle_state.heading,
                'speed': vehicle_state.speed
            }

            new_state = self.simulator.step(sim_state, control_input)

            # 차량 상태 업데이트
            vehicle_state.x = new_state['x']
            vehicle_state.y = new_state['y']
            vehicle_state.heading = new_state['heading']
            vehicle_state.speed = new_state['speed']
            vehicle_state.steering_angle = control_input['steering_angle']

            # 센서 데이터 수집
            sensor_data = self.simulator.get_sensor_data(new_state)
            self.sensor_manager.generate_simulated_data(dt)

            # 측정 포인트 추가
            distance = vehicle_state.x
            position = np.array([vehicle_state.x, vehicle_state.y, 0.0])

            self.measurement_tracker.add_measurement(
                distance=distance,
                position=position,
                velocity=vehicle_state.speed,
                rpm=current_rpm,
                steering_angle=np.degrees(vehicle_state.steering_angle),
                lateral_error=path_result['lateral_error']
            )

            # 오차 검증 데이터 추가
            self.error_validator.add_sample(
                timestamp=time_elapsed,
                lateral_error=path_result['lateral_error'],
                position=position[:2]
            )

            # 시각화 업데이트
            if self.display and step_count % 10 == 0:
                display_data = {
                    'time': time_elapsed,
                    'lateral_error': path_result['lateral_error'],
                    'speed': vehicle_state.speed,
                    'steering_angle': np.degrees(vehicle_state.steering_angle)
                }
                self.display.update(display_data)
                self.display.draw()

            # 진행 상황 출력
            if step_count % 100 == 0:
                logger.info(
                    f"[{time_elapsed:6.2f}s] "
                    f"Pos: ({vehicle_state.x:6.2f}, {vehicle_state.y:6.3f}m) "
                    f"Speed: {vehicle_state.speed:5.2f}m/s "
                    f"Error: {path_result['lateral_error']*1000:5.2f}mm "
                    f"Steering: {path_result['steering_angle_deg']:5.2f}°"
                )

            time_elapsed += dt
            step_count += 1

        # 데이터 수집 종료
        self.sensor_manager.stop_collection()

        logger.info("\nSimulation completed!")

        # 결과 분석
        self._analyze_results()

    def _analyze_results(self):
        """결과 분석 및 출력"""
        logger.info(f"\n{'='*60}")
        logger.info("ANALYSIS RESULTS")
        logger.info(f"{'='*60}\n")

        # 경로 추적 성능
        path_stats = self.path_tracker.get_performance_statistics()
        logger.info("Path Tracking Performance:")
        logger.info(f"  Mean lateral error: {path_stats['mean_lateral_error_mm']:.2f}mm")
        logger.info(f"  Max lateral error: {path_stats['max_lateral_error_mm']:.2f}mm")
        logger.info(f"  Within tolerance: {path_stats['within_tolerance_ratio']*100:.1f}%")
        logger.info(f"  Path completed: {path_stats['path_completed']}")

        # 측정 포인트 통계
        measurement_summary = self.measurement_tracker.get_section_summary()
        logger.info(f"\nMeasurement Summary:")
        logger.info(f"\n{measurement_summary.to_string()}\n")

        # 오차 검증
        validation_results = self.error_validator.validate()
        logger.info("Error Validation:")
        logger.info(f"  Status: {validation_results['status']}")
        logger.info(f"  {validation_results['message']}")

        # 성능 검증
        performance = self.measurement_tracker.validate_performance()
        logger.info(f"\nPerformance Validation:")
        logger.info(f"  Status: {performance['performance_status']}")
        logger.info(f"  Mean error: {performance['mean_error_mm']:.2f}mm")
        logger.info(f"  Within 70mm: {performance['within_70mm_ratio']*100:.1f}%")

        logger.info(f"\n{'='*60}\n")

    def save_results(self, output_dir: str):
        """
        결과 저장

        Args:
            output_dir: 출력 디렉토리
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # 센서 데이터 저장
        sensor_file = output_path / "sensor_data.hdf5"
        self.sensor_manager.save_to_file(str(sensor_file), format='hdf5')

        # 측정 데이터 저장
        measurement_file = output_path / "measurements.csv"
        self.measurement_tracker.save_to_file(str(measurement_file))

        logger.info(f"Results saved to {output_dir}")


def main():
    """메인 함수"""
    parser = argparse.ArgumentParser(
        description="Autonomous Cabbage Harvester System"
    )

    parser.add_argument(
        '--config',
        type=str,
        default='configs/experiment_config.yaml',
        help='Configuration file path'
    )

    parser.add_argument(
        '--environment',
        type=str,
        choices=['cabbage_field', 'dirt_road', 'paved_road'],
        default='cabbage_field',
        help='Test environment'
    )

    parser.add_argument(
        '--speed',
        type=str,
        choices=['low', 'medium', 'high'],
        default='low',
        help='Speed level'
    )

    parser.add_argument(
        '--duration',
        type=float,
        default=100.0,
        help='Simulation duration (seconds)'
    )

    parser.add_argument(
        '--output',
        type=str,
        default='data/results',
        help='Output directory for results'
    )

    args = parser.parse_args()

    # 시스템 초기화
    system = AutonomousHarvesterSystem(args.config)

    # 시뮬레이션 실행
    system.run_simulation(
        environment=args.environment,
        speed_level=args.speed,
        duration=args.duration
    )

    # 결과 저장
    system.save_results(args.output)

    logger.info("Program completed successfully!")


if __name__ == "__main__":
    main()
