"""
경로 저장/불러오기 시스템
Path Storage and Loading System
"""

import json
import pickle
import numpy as np
from pathlib import Path
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass, asdict
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


@dataclass
class StoredWaypoint:
    """저장용 경로점"""
    x: float
    y: float
    heading: float
    speed: float
    timestamp: Optional[float] = None
    metadata: Optional[Dict] = None


@dataclass
class PathMetadata:
    """경로 메타데이터"""
    name: str
    description: str
    created_at: str
    environment: str
    total_length: float
    num_waypoints: int
    path_type: str  # 'straight', 'turn', 'curve', etc.
    num_turns: int = 0
    turn_width: Optional[float] = None


class PathStorage:
    """
    경로 저장/불러오기 시스템
    자율주행 경로를 파일로 저장하고 불러오는 기능 제공
    """

    def __init__(self, storage_dir: str = "data/paths"):
        """
        Args:
            storage_dir: 경로 저장 디렉토리
        """
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"PathStorage initialized - directory: {self.storage_dir}")

    def save_path(self, waypoints: List[Tuple[float, float, float]],
                  metadata: PathMetadata,
                  format: str = 'json') -> str:
        """
        경로 저장

        Args:
            waypoints: [(x, y, speed), ...] 리스트
            metadata: 경로 메타데이터
            format: 저장 형식 ('json', 'pickle', 'csv')

        Returns:
            저장된 파일 경로
        """
        # 저장 파일명 생성
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{metadata.name}_{timestamp}"

        # Waypoint 변환
        stored_waypoints = []
        for i, (x, y, speed) in enumerate(waypoints):
            wp = StoredWaypoint(
                x=x, y=y,
                heading=self._calculate_heading(waypoints, i),
                speed=speed,
                timestamp=float(i),
                metadata={}
            )
            stored_waypoints.append(wp)

        # 저장 데이터 구조
        save_data = {
            'metadata': asdict(metadata),
            'waypoints': [asdict(wp) for wp in stored_waypoints]
        }

        # 형식에 따라 저장
        if format == 'json':
            filepath = self.storage_dir / f"{filename}.json"
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(save_data, f, indent=2, ensure_ascii=False)

        elif format == 'pickle':
            filepath = self.storage_dir / f"{filename}.pkl"
            with open(filepath, 'wb') as f:
                pickle.dump(save_data, f)

        elif format == 'csv':
            filepath = self.storage_dir / f"{filename}.csv"
            self._save_as_csv(save_data, filepath)
        else:
            raise ValueError(f"Unsupported format: {format}")

        logger.info(f"Path saved: {filepath}")

        # 메타데이터 인덱스 파일 업데이트
        self._update_index(metadata.name, str(filepath), metadata)

        return str(filepath)

    def load_path(self, name_or_path: str) -> Tuple[List[Tuple[float, float, float]], PathMetadata]:
        """
        경로 불러오기

        Args:
            name_or_path: 경로 이름 또는 파일 경로

        Returns:
            (waypoints, metadata) 튜플
        """
        # 파일 경로 찾기
        filepath = self._find_path_file(name_or_path)

        if not filepath.exists():
            raise FileNotFoundError(f"Path not found: {name_or_path}")

        # 파일 형식 판단
        if filepath.suffix == '.json':
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)

        elif filepath.suffix == '.pkl':
            with open(filepath, 'rb') as f:
                data = pickle.load(f)

        elif filepath.suffix == '.csv':
            data = self._load_from_csv(filepath)
        else:
            raise ValueError(f"Unsupported file format: {filepath.suffix}")

        # 데이터 파싱
        metadata = PathMetadata(**data['metadata'])
        waypoints = [(wp['x'], wp['y'], wp['speed']) for wp in data['waypoints']]

        logger.info(f"Path loaded: {filepath} ({len(waypoints)} waypoints)")

        return waypoints, metadata

    def list_paths(self) -> List[Dict]:
        """
        저장된 경로 목록 조회

        Returns:
            경로 정보 리스트
        """
        index_file = self.storage_dir / "path_index.json"

        if not index_file.exists():
            return []

        with open(index_file, 'r', encoding='utf-8') as f:
            index = json.load(f)

        return index.get('paths', [])

    def delete_path(self, name: str) -> bool:
        """
        경로 삭제

        Args:
            name: 경로 이름

        Returns:
            삭제 성공 여부
        """
        filepath = self._find_path_file(name)

        if filepath.exists():
            filepath.unlink()
            self._remove_from_index(name)
            logger.info(f"Path deleted: {name}")
            return True

        return False

    def _calculate_heading(self, waypoints: List[Tuple[float, float, float]],
                          index: int) -> float:
        """헤딩 계산"""
        if index < len(waypoints) - 1:
            dx = waypoints[index+1][0] - waypoints[index][0]
            dy = waypoints[index+1][1] - waypoints[index][1]
            return float(np.arctan2(dy, dx))
        elif index > 0:
            dx = waypoints[index][0] - waypoints[index-1][0]
            dy = waypoints[index][1] - waypoints[index-1][1]
            return float(np.arctan2(dy, dx))
        return 0.0

    def _find_path_file(self, name_or_path: str) -> Path:
        """경로 파일 찾기"""
        # 직접 경로인 경우
        filepath = Path(name_or_path)
        if filepath.exists():
            return filepath

        # 이름으로 검색
        index = self.list_paths()
        for path_info in index:
            if path_info['name'] == name_or_path:
                return Path(path_info['filepath'])

        # 파일명으로 검색 (최신 파일)
        matching_files = sorted(self.storage_dir.glob(f"{name_or_path}_*.json"),
                               reverse=True)
        if matching_files:
            return matching_files[0]

        matching_files = sorted(self.storage_dir.glob(f"{name_or_path}_*.pkl"),
                               reverse=True)
        if matching_files:
            return matching_files[0]

        return Path(name_or_path)

    def _update_index(self, name: str, filepath: str, metadata: PathMetadata):
        """인덱스 파일 업데이트"""
        index_file = self.storage_dir / "path_index.json"

        # 기존 인덱스 로드
        if index_file.exists():
            with open(index_file, 'r', encoding='utf-8') as f:
                index = json.load(f)
        else:
            index = {'paths': []}

        # 기존 항목 제거
        index['paths'] = [p for p in index['paths'] if p['name'] != name]

        # 새 항목 추가
        index['paths'].append({
            'name': name,
            'filepath': filepath,
            'created_at': metadata.created_at,
            'environment': metadata.environment,
            'path_type': metadata.path_type,
            'num_waypoints': metadata.num_waypoints,
            'total_length': metadata.total_length
        })

        # 저장
        with open(index_file, 'w', encoding='utf-8') as f:
            json.dump(index, f, indent=2, ensure_ascii=False)

    def _remove_from_index(self, name: str):
        """인덱스에서 제거"""
        index_file = self.storage_dir / "path_index.json"

        if not index_file.exists():
            return

        with open(index_file, 'r', encoding='utf-8') as f:
            index = json.load(f)

        index['paths'] = [p for p in index['paths'] if p['name'] != name]

        with open(index_file, 'w', encoding='utf-8') as f:
            json.dump(index, f, indent=2, ensure_ascii=False)

    def _save_as_csv(self, data: Dict, filepath: Path):
        """CSV로 저장"""
        import csv

        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)

            # 헤더
            writer.writerow(['x', 'y', 'heading', 'speed', 'timestamp'])

            # 데이터
            for wp in data['waypoints']:
                writer.writerow([
                    wp['x'], wp['y'], wp['heading'],
                    wp['speed'], wp['timestamp']
                ])

    def _load_from_csv(self, filepath: Path) -> Dict:
        """CSV에서 로드"""
        import csv

        waypoints = []

        with open(filepath, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)

            for row in reader:
                wp = {
                    'x': float(row['x']),
                    'y': float(row['y']),
                    'heading': float(row['heading']),
                    'speed': float(row['speed']),
                    'timestamp': float(row['timestamp']) if row.get('timestamp') else None,
                    'metadata': {}
                }
                waypoints.append(wp)

        # 메타데이터는 파일명에서 추출
        metadata = {
            'name': filepath.stem,
            'description': '',
            'created_at': datetime.now().isoformat(),
            'environment': 'unknown',
            'total_length': 0.0,
            'num_waypoints': len(waypoints),
            'path_type': 'unknown',
            'num_turns': 0
        }

        return {'metadata': metadata, 'waypoints': waypoints}


# 테스트 코드
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("\n=== Path Storage Test ===\n")

    # PathStorage 생성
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
        name="test_straight_path",
        description="20m 직선 경로 테스트",
        created_at=datetime.now().isoformat(),
        environment="cabbage_field",
        total_length=20.0,
        num_waypoints=len(test_waypoints),
        path_type="straight"
    )

    # 저장
    saved_path = storage.save_path(test_waypoints, metadata, format='json')
    print(f"Path saved to: {saved_path}")

    # 불러오기
    loaded_waypoints, loaded_metadata = storage.load_path("test_straight_path")
    print(f"\nLoaded path: {loaded_metadata.name}")
    print(f"Waypoints: {len(loaded_waypoints)}")
    print(f"First waypoint: {loaded_waypoints[0]}")
    print(f"Last waypoint: {loaded_waypoints[-1]}")

    # 목록 조회
    print("\nStored paths:")
    for path_info in storage.list_paths():
        print(f"  - {path_info['name']}: {path_info['num_waypoints']} waypoints")
