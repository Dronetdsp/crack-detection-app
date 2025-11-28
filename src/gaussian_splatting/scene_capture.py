"""
장면 캡처 모듈
3D Gaussian Splatting을 위한 이미지 및 포즈 데이터 수집
"""

import numpy as np
import cv2
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from pathlib import Path
import json
import logging

logger = logging.getLogger(__name__)


@dataclass
class CameraIntrinsics:
    """카메라 내부 파라미터"""
    width: int
    height: int
    fx: float  # focal length x
    fy: float  # focal length y
    cx: float  # principal point x
    cy: float  # principal point y

    def get_matrix(self) -> np.ndarray:
        """내부 파라미터 행렬 반환"""
        K = np.array([
            [self.fx, 0, self.cx],
            [0, self.fy, self.cy],
            [0, 0, 1]
        ])
        return K


@dataclass
class CameraPose:
    """카메라 외부 파라미터 (포즈)"""
    position: np.ndarray  # [x, y, z]
    rotation: np.ndarray  # 3x3 rotation matrix or quaternion
    timestamp: float

    def get_transform_matrix(self) -> np.ndarray:
        """4x4 변환 행렬 반환"""
        T = np.eye(4)

        # Rotation (3x3 또는 quaternion을 3x3로 변환)
        if self.rotation.shape == (4,):
            # Quaternion to rotation matrix
            R = self._quaternion_to_rotation_matrix(self.rotation)
        else:
            R = self.rotation

        T[:3, :3] = R
        T[:3, 3] = self.position

        return T

    def _quaternion_to_rotation_matrix(self, q: np.ndarray) -> np.ndarray:
        """쿼터니언을 회전 행렬로 변환"""
        qw, qx, qy, qz = q

        R = np.array([
            [1 - 2*(qy**2 + qz**2), 2*(qx*qy - qw*qz), 2*(qx*qz + qw*qy)],
            [2*(qx*qy + qw*qz), 1 - 2*(qx**2 + qz**2), 2*(qy*qz - qw*qx)],
            [2*(qx*qz - qw*qy), 2*(qy*qz + qw*qx), 1 - 2*(qx**2 + qy**2)]
        ])

        return R


@dataclass
class ImageFrame:
    """이미지 프레임"""
    frame_id: int
    image: np.ndarray
    camera_pose: CameraPose
    camera_intrinsics: CameraIntrinsics
    timestamp: float
    metadata: Dict = field(default_factory=dict)


class CameraCapture:
    """
    카메라 캡처 시스템
    이미지와 카메라 포즈를 동시에 수집
    """

    def __init__(self, camera_config: Dict):
        """
        Args:
            camera_config: 카메라 설정
        """
        self.config = camera_config

        # 카메라 내부 파라미터 설정
        resolution = camera_config.get('resolution', [1920, 1080])
        fov = camera_config.get('fov', 90)  # degrees

        # FOV로부터 focal length 계산
        width, height = resolution
        fx = fy = width / (2 * np.tan(np.radians(fov) / 2))

        self.intrinsics = CameraIntrinsics(
            width=width,
            height=height,
            fx=fx,
            fy=fy,
            cx=width / 2.0,
            cy=height / 2.0
        )

        self.frames: List[ImageFrame] = []
        self.frame_count = 0

        logger.info(f"CameraCapture initialized - {width}x{height}, FOV: {fov}°")

    def capture_frame(self, image: np.ndarray, position: np.ndarray,
                     rotation: np.ndarray, timestamp: float,
                     metadata: Optional[Dict] = None) -> ImageFrame:
        """
        프레임 캡처

        Args:
            image: 이미지 배열
            position: 카메라 위치 [x, y, z]
            rotation: 카메라 회전 (3x3 행렬 또는 quaternion)
            timestamp: 타임스탬프
            metadata: 추가 메타데이터

        Returns:
            ImageFrame
        """
        pose = CameraPose(
            position=position.copy(),
            rotation=rotation.copy(),
            timestamp=timestamp
        )

        frame = ImageFrame(
            frame_id=self.frame_count,
            image=image.copy(),
            camera_pose=pose,
            camera_intrinsics=self.intrinsics,
            timestamp=timestamp,
            metadata=metadata or {}
        )

        self.frames.append(frame)
        self.frame_count += 1

        logger.debug(f"Captured frame {self.frame_count}")

        return frame

    def save_frames(self, output_dir: Path):
        """
        프레임 저장 (COLMAP 포맷)

        Args:
            output_dir: 출력 디렉토리
        """
        output_dir = Path(output_dir)
        images_dir = output_dir / "images"
        images_dir.mkdir(parents=True, exist_ok=True)

        # 이미지 저장
        for frame in self.frames:
            image_path = images_dir / f"frame_{frame.frame_id:06d}.png"
            cv2.imwrite(str(image_path), frame.image)

        # 카메라 파라미터 저장 (transforms.json 포맷 - Gaussian Splatting용)
        transforms = {
            'camera_angle_x': 2 * np.arctan(self.intrinsics.width / (2 * self.intrinsics.fx)),
            'camera_angle_y': 2 * np.arctan(self.intrinsics.height / (2 * self.intrinsics.fy)),
            'fl_x': self.intrinsics.fx,
            'fl_y': self.intrinsics.fy,
            'cx': self.intrinsics.cx,
            'cy': self.intrinsics.cy,
            'w': self.intrinsics.width,
            'h': self.intrinsics.height,
            'frames': []
        }

        for frame in self.frames:
            transform_matrix = frame.camera_pose.get_transform_matrix()

            frame_data = {
                'file_path': f"images/frame_{frame.frame_id:06d}.png",
                'transform_matrix': transform_matrix.tolist(),
                'time': frame.timestamp
            }

            transforms['frames'].append(frame_data)

        # JSON 저장
        transforms_path = output_dir / "transforms.json"
        with open(transforms_path, 'w') as f:
            json.dump(transforms, f, indent=2)

        logger.info(f"Saved {len(self.frames)} frames to {output_dir}")


class SceneCapture:
    """
    장면 캡처 시스템
    주행 중 3D 재구성을 위한 데이터 수집
    """

    def __init__(self, config: Dict):
        """
        Args:
            config: 캡처 설정
        """
        self.config = config

        # 카메라 캡처
        camera_config = config.get('camera', {})
        self.camera_capture = CameraCapture(camera_config)

        # 캡처 간격
        self.capture_interval = config.get('capture_interval', 0.5)  # seconds
        self.last_capture_time = 0.0

        # 자동 캡처 설정
        self.auto_capture = config.get('auto_capture', True)
        self.min_distance_threshold = config.get('min_distance_threshold', 0.5)  # meters

        # 상태
        self.last_capture_position: Optional[np.ndarray] = None
        self.total_captures = 0

        logger.info("SceneCapture initialized")

    def should_capture(self, current_time: float,
                      current_position: np.ndarray) -> bool:
        """
        캡처 조건 확인

        Args:
            current_time: 현재 시간
            current_position: 현재 위치

        Returns:
            캡처 여부
        """
        # 시간 간격 확인
        if current_time - self.last_capture_time < self.capture_interval:
            return False

        # 거리 기반 캡처 (이동 거리가 충분한 경우)
        if self.last_capture_position is not None:
            distance = np.linalg.norm(current_position - self.last_capture_position)
            if distance < self.min_distance_threshold:
                return False

        return True

    def capture(self, image: np.ndarray, position: np.ndarray,
               rotation: np.ndarray, timestamp: float,
               metadata: Optional[Dict] = None) -> bool:
        """
        장면 캡처

        Args:
            image: 이미지
            position: 위치
            rotation: 회전
            timestamp: 타임스탬프
            metadata: 메타데이터

        Returns:
            캡처 수행 여부
        """
        if not self.auto_capture or self.should_capture(timestamp, position):
            self.camera_capture.capture_frame(
                image, position, rotation, timestamp, metadata
            )

            self.last_capture_time = timestamp
            self.last_capture_position = position.copy()
            self.total_captures += 1

            logger.debug(f"Scene captured - Total: {self.total_captures}")

            return True

        return False

    def export_for_training(self, output_dir: Path):
        """
        학습용 데이터 내보내기

        Args:
            output_dir: 출력 디렉토리
        """
        self.camera_capture.save_frames(output_dir)

        logger.info(f"Exported {self.total_captures} captures for 3DGS training")

    def get_capture_statistics(self) -> Dict:
        """캡처 통계 반환"""
        return {
            'total_captures': self.total_captures,
            'capture_interval': self.capture_interval,
            'frames': len(self.camera_capture.frames)
        }


class VirtualCameraTrajectory:
    """
    가상 카메라 궤적 생성
    시뮬레이션 또는 테스트용
    """

    @staticmethod
    def generate_circular_trajectory(radius: float = 5.0, height: float = 2.0,
                                    num_views: int = 36) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        원형 궤적 생성

        Args:
            radius: 반지름
            height: 높이
            num_views: 뷰 개수

        Returns:
            [(position, rotation), ...] 리스트
        """
        trajectory = []

        for i in range(num_views):
            angle = (i / num_views) * 2 * np.pi

            # 위치
            position = np.array([
                radius * np.cos(angle),
                radius * np.sin(angle),
                height
            ])

            # 카메라가 중심을 바라보도록 회전
            # Look-at 행렬 계산
            target = np.array([0, 0, 0])
            up = np.array([0, 0, 1])

            forward = target - position
            forward = forward / np.linalg.norm(forward)

            right = np.cross(forward, up)
            right = right / np.linalg.norm(right)

            up_new = np.cross(right, forward)

            rotation = np.column_stack([right, up_new, -forward])

            trajectory.append((position, rotation))

        return trajectory

    @staticmethod
    def generate_path_following_trajectory(waypoints: List[np.ndarray],
                                          camera_height: float = 2.0,
                                          look_ahead: float = 2.0) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        경로 추종 궤적 생성

        Args:
            waypoints: 경로점 리스트
            camera_height: 카메라 높이
            look_ahead: 전방 주시 거리

        Returns:
            [(position, rotation), ...] 리스트
        """
        trajectory = []

        for i, waypoint in enumerate(waypoints):
            # 카메라 위치 (waypoint 위 camera_height)
            position = np.array([waypoint[0], waypoint[1], camera_height])

            # 전방 주시 방향
            if i < len(waypoints) - 1:
                target = waypoints[i + 1]
            else:
                target = waypoints[i]

            # Look-at 행렬
            forward = np.array([target[0] - position[0],
                              target[1] - position[1],
                              -camera_height / 2])
            forward = forward / (np.linalg.norm(forward) + 1e-6)

            up = np.array([0, 0, 1])
            right = np.cross(forward, up)
            right = right / (np.linalg.norm(right) + 1e-6)

            up_new = np.cross(right, forward)

            rotation = np.column_stack([right, up_new, -forward])

            trajectory.append((position, rotation))

        return trajectory


# 테스트 코드
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("\n=== Scene Capture Test ===\n")

    # 설정
    config = {
        'camera': {
            'resolution': [1920, 1080],
            'fov': 90
        },
        'capture_interval': 0.5,
        'min_distance_threshold': 0.5
    }

    # SceneCapture 생성
    scene_capture = SceneCapture(config)

    # 가상 궤적 생성
    trajectory = VirtualCameraTrajectory.generate_circular_trajectory(
        radius=10.0, height=2.0, num_views=20
    )

    # 캡처 시뮬레이션
    for i, (position, rotation) in enumerate(trajectory):
        # 가상 이미지 생성
        image = np.random.randint(0, 255, (1080, 1920, 3), dtype=np.uint8)

        # 캡처
        captured = scene_capture.capture(
            image=image,
            position=position,
            rotation=rotation,
            timestamp=i * 0.5,
            metadata={'view_id': i}
        )

        if captured:
            print(f"Captured view {i} at position {position}")

    # 통계
    stats = scene_capture.get_capture_statistics()
    print(f"\nTotal captures: {stats['total_captures']}")

    # 저장
    output_dir = Path("/tmp/scene_capture_test")
    scene_capture.export_for_training(output_dir)
    print(f"Exported to {output_dir}")
