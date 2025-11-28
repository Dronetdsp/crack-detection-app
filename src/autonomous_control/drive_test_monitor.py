"""
주행시험 모니터링 시스템
Drive Test Monitoring System
- 슬립 현상 감지
- 진동 감지
- 소음 감지
- 누유 현상 감지
- 체결부 풀림 감지
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from enum import Enum
import logging
from collections import deque

logger = logging.getLogger(__name__)


class TestStatus(Enum):
    """시험 상태"""
    PASS = "pass"
    WARNING = "warning"
    FAIL = "fail"


class IssueType(Enum):
    """문제 유형"""
    SLIP = "slip"  # 슬립
    VIBRATION = "vibration"  # 진동
    NOISE = "noise"  # 소음
    OIL_LEAK = "oil_leak"  # 누유
    LOOSE_JOINT = "loose_joint"  # 체결부 풀림


@dataclass
class IssueEvent:
    """문제 이벤트"""
    timestamp: float
    issue_type: IssueType
    severity: str  # 'low', 'medium', 'high'
    value: float
    threshold: float
    position: Optional[np.ndarray] = None
    metadata: Dict = field(default_factory=dict)


@dataclass
class TestSection:
    """시험 구간"""
    name: str
    start_time: float
    end_time: float
    status: TestStatus
    issues: List[IssueEvent]
    summary: Dict


class SlipDetector:
    """슬립 감지기"""

    def __init__(self, slip_threshold: float = 0.15):
        """
        Args:
            slip_threshold: 슬립 임계값 (15% 차이)
        """
        self.slip_threshold = slip_threshold
        self.slip_events = []

        logger.info(f"SlipDetector initialized - threshold: {slip_threshold*100:.1f}%")

    def detect(self, timestamp: float, wheel_speed: float,
               vehicle_speed: float, position: Optional[np.ndarray] = None) -> Optional[IssueEvent]:
        """
        슬립 감지

        Args:
            timestamp: 타임스탬프
            wheel_speed: 바퀴 속도 (m/s)
            vehicle_speed: 차량 속도 (m/s)
            position: 위치

        Returns:
            감지된 이슈 또는 None
        """
        if vehicle_speed < 0.1:
            return None

        # 슬립률 계산: (wheel_speed - vehicle_speed) / vehicle_speed
        slip_ratio = abs(wheel_speed - vehicle_speed) / vehicle_speed

        if slip_ratio > self.slip_threshold:
            severity = self._classify_severity(slip_ratio)

            event = IssueEvent(
                timestamp=timestamp,
                issue_type=IssueType.SLIP,
                severity=severity,
                value=slip_ratio,
                threshold=self.slip_threshold,
                position=position,
                metadata={
                    'wheel_speed': wheel_speed,
                    'vehicle_speed': vehicle_speed,
                    'slip_percentage': slip_ratio * 100
                }
            )

            self.slip_events.append(event)
            logger.warning(f"Slip detected: {slip_ratio*100:.2f}% at t={timestamp:.2f}s")

            return event

        return None

    def _classify_severity(self, slip_ratio: float) -> str:
        """심각도 분류"""
        if slip_ratio < 0.25:
            return 'low'
        elif slip_ratio < 0.5:
            return 'medium'
        else:
            return 'high'


class VibrationDetector:
    """진동 감지기"""

    def __init__(self, vibration_threshold: float = 2.0, window_size: int = 10):
        """
        Args:
            vibration_threshold: 진동 임계값 (m/s²)
            window_size: 윈도우 크기 (샘플 수)
        """
        self.vibration_threshold = vibration_threshold
        self.window_size = window_size
        self.accel_window = deque(maxlen=window_size)
        self.vibration_events = []

        logger.info(f"VibrationDetector initialized - threshold: {vibration_threshold} m/s²")

    def detect(self, timestamp: float, acceleration: np.ndarray,
               position: Optional[np.ndarray] = None) -> Optional[IssueEvent]:
        """
        진동 감지 (가속도 표준편차 기반)

        Args:
            timestamp: 타임스탬프
            acceleration: 가속도 벡터 [ax, ay, az] (m/s²)
            position: 위치

        Returns:
            감지된 이슈 또는 None
        """
        # 가속도 크기
        accel_magnitude = np.linalg.norm(acceleration)
        self.accel_window.append(accel_magnitude)

        if len(self.accel_window) < self.window_size:
            return None

        # 표준편차 계산
        accel_std = np.std(self.accel_window)

        if accel_std > self.vibration_threshold:
            severity = self._classify_severity(accel_std)

            event = IssueEvent(
                timestamp=timestamp,
                issue_type=IssueType.VIBRATION,
                severity=severity,
                value=accel_std,
                threshold=self.vibration_threshold,
                position=position,
                metadata={
                    'acceleration': acceleration.tolist(),
                    'accel_magnitude': accel_magnitude,
                    'accel_std': accel_std
                }
            )

            self.vibration_events.append(event)
            logger.warning(f"Vibration detected: {accel_std:.2f} m/s² std at t={timestamp:.2f}s")

            return event

        return None

    def _classify_severity(self, accel_std: float) -> str:
        """심각도 분류"""
        if accel_std < 3.0:
            return 'low'
        elif accel_std < 5.0:
            return 'medium'
        else:
            return 'high'


class NoiseDetector:
    """소음 감지기"""

    def __init__(self, noise_threshold_db: float = 85.0):
        """
        Args:
            noise_threshold_db: 소음 임계값 (dB)
        """
        self.noise_threshold = noise_threshold_db
        self.noise_events = []

        logger.info(f"NoiseDetector initialized - threshold: {noise_threshold_db} dB")

    def detect(self, timestamp: float, noise_level_db: float,
               position: Optional[np.ndarray] = None) -> Optional[IssueEvent]:
        """
        소음 감지

        Args:
            timestamp: 타임스탬프
            noise_level_db: 소음 레벨 (dB)
            position: 위치

        Returns:
            감지된 이슈 또는 None
        """
        if noise_level_db > self.noise_threshold:
            severity = self._classify_severity(noise_level_db)

            event = IssueEvent(
                timestamp=timestamp,
                issue_type=IssueType.NOISE,
                severity=severity,
                value=noise_level_db,
                threshold=self.noise_threshold,
                position=position,
                metadata={
                    'noise_level_db': noise_level_db
                }
            )

            self.noise_events.append(event)
            logger.warning(f"Noise detected: {noise_level_db:.1f} dB at t={timestamp:.2f}s")

            return event

        return None

    def _classify_severity(self, noise_level: float) -> str:
        """심각도 분류"""
        if noise_level < 90:
            return 'low'
        elif noise_level < 95:
            return 'medium'
        else:
            return 'high'


class OilLeakDetector:
    """누유 감지기"""

    def __init__(self, leak_threshold: float = 0.01):
        """
        Args:
            leak_threshold: 누유 임계값 (L/min)
        """
        self.leak_threshold = leak_threshold
        self.leak_events = []

        logger.info(f"OilLeakDetector initialized - threshold: {leak_threshold} L/min")

    def detect(self, timestamp: float, oil_level: float,
               previous_oil_level: float, dt: float,
               position: Optional[np.ndarray] = None) -> Optional[IssueEvent]:
        """
        누유 감지 (오일 레벨 변화율 기반)

        Args:
            timestamp: 타임스탬프
            oil_level: 현재 오일 레벨 (L)
            previous_oil_level: 이전 오일 레벨 (L)
            dt: 시간 간격 (s)
            position: 위치

        Returns:
            감지된 이슈 또는 None
        """
        if dt <= 0:
            return None

        # 누유율 계산 (L/min)
        leak_rate = (previous_oil_level - oil_level) / (dt / 60.0)

        if leak_rate > self.leak_threshold:
            severity = self._classify_severity(leak_rate)

            event = IssueEvent(
                timestamp=timestamp,
                issue_type=IssueType.OIL_LEAK,
                severity=severity,
                value=leak_rate,
                threshold=self.leak_threshold,
                position=position,
                metadata={
                    'oil_level': oil_level,
                    'previous_oil_level': previous_oil_level,
                    'leak_rate_l_per_min': leak_rate
                }
            )

            self.leak_events.append(event)
            logger.warning(f"Oil leak detected: {leak_rate:.4f} L/min at t={timestamp:.2f}s")

            return event

        return None

    def _classify_severity(self, leak_rate: float) -> str:
        """심각도 분류"""
        if leak_rate < 0.05:
            return 'low'
        elif leak_rate < 0.1:
            return 'medium'
        else:
            return 'high'


class LooseJointDetector:
    """체결부 풀림 감지기"""

    def __init__(self, torque_threshold: float = 0.85):
        """
        Args:
            torque_threshold: 토크 임계값 (정상 토크 대비 비율)
        """
        self.torque_threshold = torque_threshold
        self.loose_events = []

        logger.info(f"LooseJointDetector initialized - threshold: {torque_threshold*100:.0f}%")

    def detect(self, timestamp: float, joint_torques: Dict[str, float],
               nominal_torques: Dict[str, float],
               position: Optional[np.ndarray] = None) -> Optional[List[IssueEvent]]:
        """
        체결부 풀림 감지 (토크 비율 기반)

        Args:
            timestamp: 타임스탬프
            joint_torques: 현재 조인트 토크 {joint_name: torque}
            nominal_torques: 정상 조인트 토크 {joint_name: torque}
            position: 위치

        Returns:
            감지된 이슈 리스트 또는 None
        """
        events = []

        for joint_name, current_torque in joint_torques.items():
            if joint_name not in nominal_torques:
                continue

            nominal_torque = nominal_torques[joint_name]

            if nominal_torque <= 0:
                continue

            # 토크 비율 계산
            torque_ratio = current_torque / nominal_torque

            if torque_ratio < self.torque_threshold:
                severity = self._classify_severity(torque_ratio)

                event = IssueEvent(
                    timestamp=timestamp,
                    issue_type=IssueType.LOOSE_JOINT,
                    severity=severity,
                    value=torque_ratio,
                    threshold=self.torque_threshold,
                    position=position,
                    metadata={
                        'joint_name': joint_name,
                        'current_torque': current_torque,
                        'nominal_torque': nominal_torque,
                        'torque_ratio': torque_ratio
                    }
                )

                events.append(event)
                self.loose_events.append(event)

                logger.warning(
                    f"Loose joint detected: {joint_name} "
                    f"({torque_ratio*100:.1f}% of nominal) at t={timestamp:.2f}s"
                )

        return events if events else None

    def _classify_severity(self, torque_ratio: float) -> str:
        """심각도 분류"""
        if torque_ratio > 0.7:
            return 'low'
        elif torque_ratio > 0.5:
            return 'medium'
        else:
            return 'high'


class DriveTestMonitor:
    """
    주행시험 종합 모니터링 시스템
    """

    def __init__(self, config: Dict):
        """
        Args:
            config: 설정 딕셔너리
        """
        self.config = config

        # 감지기 초기화
        self.slip_detector = SlipDetector(
            slip_threshold=config.get('slip_threshold', 0.15)
        )

        self.vibration_detector = VibrationDetector(
            vibration_threshold=config.get('vibration_threshold', 2.0),
            window_size=config.get('vibration_window_size', 10)
        )

        self.noise_detector = NoiseDetector(
            noise_threshold_db=config.get('noise_threshold_db', 85.0)
        )

        self.oil_leak_detector = OilLeakDetector(
            leak_threshold=config.get('oil_leak_threshold', 0.01)
        )

        self.loose_joint_detector = LooseJointDetector(
            torque_threshold=config.get('torque_threshold', 0.85)
        )

        # 이벤트 저장
        self.all_issues: List[IssueEvent] = []

        # 시험 구간
        self.test_sections: List[TestSection] = []
        self.current_section: Optional[Dict] = None

        # 이전 상태 (누유 감지용)
        self.previous_oil_level = None

        logger.info("DriveTestMonitor initialized")

    def start_section(self, name: str, start_time: float):
        """시험 구간 시작"""
        self.current_section = {
            'name': name,
            'start_time': start_time,
            'issues': []
        }

        logger.info(f"Started test section: {name} at t={start_time:.2f}s")

    def update(self, timestamp: float, sensor_data: Dict,
               position: Optional[np.ndarray] = None) -> List[IssueEvent]:
        """
        모니터링 업데이트

        Args:
            timestamp: 타임스탬프
            sensor_data: 센서 데이터
            position: 위치

        Returns:
            감지된 이슈 리스트
        """
        issues = []

        # 슬립 감지
        if 'wheel_speed' in sensor_data and 'vehicle_speed' in sensor_data:
            slip_issue = self.slip_detector.detect(
                timestamp,
                sensor_data['wheel_speed'],
                sensor_data['vehicle_speed'],
                position
            )
            if slip_issue:
                issues.append(slip_issue)

        # 진동 감지
        if 'acceleration' in sensor_data:
            vib_issue = self.vibration_detector.detect(
                timestamp,
                np.array(sensor_data['acceleration']),
                position
            )
            if vib_issue:
                issues.append(vib_issue)

        # 소음 감지
        if 'noise_level_db' in sensor_data:
            noise_issue = self.noise_detector.detect(
                timestamp,
                sensor_data['noise_level_db'],
                position
            )
            if noise_issue:
                issues.append(noise_issue)

        # 누유 감지
        if 'oil_level' in sensor_data:
            if self.previous_oil_level is not None:
                leak_issue = self.oil_leak_detector.detect(
                    timestamp,
                    sensor_data['oil_level'],
                    self.previous_oil_level,
                    sensor_data.get('dt', 0.1),
                    position
                )
                if leak_issue:
                    issues.append(leak_issue)

            self.previous_oil_level = sensor_data['oil_level']

        # 체결부 풀림 감지
        if 'joint_torques' in sensor_data and 'nominal_torques' in sensor_data:
            loose_issues = self.loose_joint_detector.detect(
                timestamp,
                sensor_data['joint_torques'],
                sensor_data['nominal_torques'],
                position
            )
            if loose_issues:
                issues.extend(loose_issues)

        # 이슈 저장
        self.all_issues.extend(issues)

        if self.current_section:
            self.current_section['issues'].extend(issues)

        return issues

    def end_section(self, end_time: float) -> TestSection:
        """시험 구간 종료"""
        if not self.current_section:
            raise ValueError("No active test section")

        # 구간 요약
        issues = self.current_section['issues']
        summary = self._generate_section_summary(issues)

        # 상태 판정
        status = self._determine_status(issues)

        section = TestSection(
            name=self.current_section['name'],
            start_time=self.current_section['start_time'],
            end_time=end_time,
            status=status,
            issues=issues,
            summary=summary
        )

        self.test_sections.append(section)
        self.current_section = None

        logger.info(
            f"Ended test section: {section.name} - "
            f"Status: {status.value}, Issues: {len(issues)}"
        )

        return section

    def _generate_section_summary(self, issues: List[IssueEvent]) -> Dict:
        """구간 요약 생성"""
        summary = {
            'total_issues': len(issues),
            'by_type': {},
            'by_severity': {'low': 0, 'medium': 0, 'high': 0}
        }

        for issue in issues:
            # 유형별 집계
            issue_type = issue.issue_type.value
            if issue_type not in summary['by_type']:
                summary['by_type'][issue_type] = 0
            summary['by_type'][issue_type] += 1

            # 심각도별 집계
            summary['by_severity'][issue.severity] += 1

        return summary

    def _determine_status(self, issues: List[IssueEvent]) -> TestStatus:
        """상태 판정"""
        if not issues:
            return TestStatus.PASS

        # 심각도 높은 이슈가 있으면 FAIL
        high_severity = sum(1 for issue in issues if issue.severity == 'high')
        if high_severity > 0:
            return TestStatus.FAIL

        # 중간 심각도 이슈가 3개 이상이면 FAIL
        medium_severity = sum(1 for issue in issues if issue.severity == 'medium')
        if medium_severity >= 3:
            return TestStatus.FAIL

        # 그 외는 WARNING
        return TestStatus.WARNING

    def generate_report(self) -> str:
        """종합 리포트 생성"""
        report = "# 주행시험 모니터링 리포트\n\n"

        # 전체 요약
        report += "## 전체 요약\n\n"
        report += f"- **총 시험 구간**: {len(self.test_sections)}\n"
        report += f"- **총 이슈**: {len(self.all_issues)}\n\n"

        # 유형별 통계
        type_counts = {}
        for issue in self.all_issues:
            t = issue.issue_type.value
            type_counts[t] = type_counts.get(t, 0) + 1

        report += "### 유형별 이슈\n\n"
        for issue_type, count in sorted(type_counts.items()):
            report += f"- **{issue_type}**: {count}건\n"

        report += "\n## 구간별 상세\n\n"

        # 구간별 상세
        for section in self.test_sections:
            report += f"### {section.name}\n\n"
            report += f"- **상태**: {section.status.value}\n"
            report += f"- **기간**: {section.start_time:.2f}s ~ {section.end_time:.2f}s\n"
            report += f"- **총 이슈**: {section.summary['total_issues']}건\n"

            if section.summary['by_type']:
                report += "- **유형별**:\n"
                for t, count in section.summary['by_type'].items():
                    report += f"  - {t}: {count}건\n"

            report += "\n"

        return report

    def get_statistics(self) -> Dict:
        """통계 조회"""
        return {
            'total_sections': len(self.test_sections),
            'total_issues': len(self.all_issues),
            'slip_events': len(self.slip_detector.slip_events),
            'vibration_events': len(self.vibration_detector.vibration_events),
            'noise_events': len(self.noise_detector.noise_events),
            'oil_leak_events': len(self.oil_leak_detector.leak_events),
            'loose_joint_events': len(self.loose_joint_detector.loose_events),
            'pass_sections': sum(1 for s in self.test_sections if s.status == TestStatus.PASS),
            'warning_sections': sum(1 for s in self.test_sections if s.status == TestStatus.WARNING),
            'fail_sections': sum(1 for s in self.test_sections if s.status == TestStatus.FAIL)
        }


# 테스트 코드
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("\n=== Drive Test Monitor Test ===\n")

    # 설정
    config = {
        'slip_threshold': 0.15,
        'vibration_threshold': 2.0,
        'vibration_window_size': 10,
        'noise_threshold_db': 85.0,
        'oil_leak_threshold': 0.01,
        'torque_threshold': 0.85
    }

    # 모니터 초기화
    monitor = DriveTestMonitor(config)

    # 시험 구간 시작
    monitor.start_section("직진 주행", 0.0)

    # 시뮬레이션 데이터
    np.random.seed(42)

    for i in range(100):
        t = i * 0.1

        # 센서 데이터 생성
        sensor_data = {
            'wheel_speed': 1.0 + np.random.normal(0, 0.05),
            'vehicle_speed': 1.0 + np.random.normal(0, 0.03),
            'acceleration': np.random.normal([0, 0, 9.81], [0.5, 0.5, 0.5]),
            'noise_level_db': 75 + np.random.normal(0, 5),
            'oil_level': 5.0 - t * 0.0001,
            'joint_torques': {'joint1': 100 + np.random.normal(0, 5)},
            'nominal_torques': {'joint1': 100},
            'dt': 0.1
        }

        # 업데이트
        issues = monitor.update(t, sensor_data, np.array([t, 0, 0]))

    # 시험 구간 종료
    section = monitor.end_section(10.0)

    print(f"\nSection: {section.name}")
    print(f"Status: {section.status.value}")
    print(f"Issues: {section.summary['total_issues']}")

    # 통계
    stats = monitor.get_statistics()
    print("\nStatistics:")
    for key, value in stats.items():
        print(f"  {key}: {value}")

    # 리포트 생성
    print("\n" + monitor.generate_report())
