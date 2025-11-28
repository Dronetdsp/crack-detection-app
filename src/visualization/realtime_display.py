"""
실시간 디스플레이 모듈
주행 중 데이터 실시간 모니터링
"""

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np
from collections import deque
from typing import Dict, List
import logging

logger = logging.getLogger(__name__)


class RealtimeDisplay:
    """
    실시간 데이터 디스플레이
    """

    def __init__(self, config: Dict):
        """
        Args:
            config: 디스플레이 설정
        """
        self.config = config
        self.update_freq = config.get('update_frequency', 10)  # Hz

        # 데이터 버퍼
        self.time_buffer = deque(maxlen=500)
        self.lateral_error_buffer = deque(maxlen=500)
        self.speed_buffer = deque(maxlen=500)
        self.steering_buffer = deque(maxlen=500)

        # 플롯 설정
        self.fig, self.axes = plt.subplots(3, 1, figsize=(12, 8))
        self.setup_plots()

        logger.info("RealtimeDisplay initialized")

    def setup_plots(self):
        """플롯 초기 설정"""
        # 횡방향 오차
        self.axes[0].set_title('Lateral Error (mm)')
        self.axes[0].set_ylabel('Error (mm)')
        self.axes[0].grid(True)
        self.axes[0].axhline(y=70, color='r', linestyle='--', label='Tolerance')
        self.axes[0].axhline(y=-70, color='r', linestyle='--')

        # 속도
        self.axes[1].set_title('Speed (m/s)')
        self.axes[1].set_ylabel('Speed (m/s)')
        self.axes[1].grid(True)

        # 조향각
        self.axes[2].set_title('Steering Angle (deg)')
        self.axes[2].set_xlabel('Time (s)')
        self.axes[2].set_ylabel('Angle (deg)')
        self.axes[2].grid(True)

        plt.tight_layout()

    def update(self, data: Dict):
        """
        데이터 업데이트

        Args:
            data: 디스플레이 데이터
        """
        time = data.get('time', 0.0)
        lateral_error = data.get('lateral_error', 0.0) * 1000  # mm
        speed = data.get('speed', 0.0)
        steering = data.get('steering_angle', 0.0)

        self.time_buffer.append(time)
        self.lateral_error_buffer.append(lateral_error)
        self.speed_buffer.append(speed)
        self.steering_buffer.append(steering)

    def draw(self):
        """플롯 그리기"""
        if not self.time_buffer:
            return

        times = list(self.time_buffer)

        # 횡방향 오차
        self.axes[0].clear()
        self.axes[0].plot(times, list(self.lateral_error_buffer), 'b-')
        self.axes[0].axhline(y=70, color='r', linestyle='--', label='±70mm')
        self.axes[0].axhline(y=-70, color='r', linestyle='--')
        self.axes[0].set_title('Lateral Error (mm)')
        self.axes[0].set_ylabel('Error (mm)')
        self.axes[0].grid(True)
        self.axes[0].legend()

        # 속도
        self.axes[1].clear()
        self.axes[1].plot(times, list(self.speed_buffer), 'g-')
        self.axes[1].set_title('Speed (m/s)')
        self.axes[1].set_ylabel('Speed (m/s)')
        self.axes[1].grid(True)

        # 조향각
        self.axes[2].clear()
        self.axes[2].plot(times, list(self.steering_buffer), 'orange')
        self.axes[2].set_title('Steering Angle (deg)')
        self.axes[2].set_xlabel('Time (s)')
        self.axes[2].set_ylabel('Angle (deg)')
        self.axes[2].grid(True)

        plt.tight_layout()
        plt.pause(0.01)

    def show(self):
        """디스플레이 표시"""
        plt.show()


class AnalysisPlots:
    """분석 플롯 생성"""

    @staticmethod
    def plot_path_tracking(actual_path: np.ndarray, target_path: np.ndarray,
                          title: str = "Path Tracking"):
        """경로 추적 플롯"""
        plt.figure(figsize=(10, 8))

        plt.plot(target_path[:, 0], target_path[:, 1], 'b--',
                label='Target Path', linewidth=2)
        plt.plot(actual_path[:, 0], actual_path[:, 1], 'r-',
                label='Actual Path', linewidth=2)

        plt.xlabel('X (m)')
        plt.ylabel('Y (m)')
        plt.title(title)
        plt.legend()
        plt.grid(True)
        plt.axis('equal')

        return plt.gcf()

    @staticmethod
    def plot_error_histogram(errors: np.ndarray, tolerance: float = 0.07):
        """오차 히스토그램"""
        plt.figure(figsize=(10, 6))

        plt.hist(errors * 1000, bins=50, edgecolor='black', alpha=0.7)
        plt.axvline(x=tolerance * 1000, color='r', linestyle='--',
                   label=f'Tolerance (±{tolerance*1000:.0f}mm)')
        plt.axvline(x=-tolerance * 1000, color='r', linestyle='--')

        plt.xlabel('Lateral Error (mm)')
        plt.ylabel('Frequency')
        plt.title('Error Distribution')
        plt.legend()
        plt.grid(True, alpha=0.3)

        return plt.gcf()


class Dashboard:
    """통합 대시보드"""

    def __init__(self, config: Dict):
        self.config = config
        self.port = config.get('port', 8050)

        logger.info(f"Dashboard initialized on port {self.port}")

    def run(self):
        """대시보드 실행"""
        logger.info(f"Dashboard would run on http://localhost:{self.port}")
        logger.info("(Dash/Plotly integration required for full dashboard)")
