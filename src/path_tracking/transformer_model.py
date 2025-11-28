"""
Transformer 기반 경로 제어 모듈
최신 Attention 메커니즘을 활용한 정밀 경로 추종
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class PositionalEncoding(nn.Module):
    """위치 인코딩"""

    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                           (-np.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class PathTransformer(nn.Module):
    """
    경로 추종을 위한 Transformer 모델
    """

    def __init__(self, input_dim: int = 10, hidden_dim: int = 256,
                 num_heads: int = 8, num_layers: int = 4,
                 output_dim: int = 2, dropout: float = 0.1):
        """
        Args:
            input_dim: 입력 차원 (센서 데이터 차원)
            hidden_dim: 은닉 차원
            num_heads: Attention 헤드 수
            num_layers: Transformer 레이어 수
            output_dim: 출력 차원 (steering angle, throttle 등)
            dropout: 드롭아웃 비율
        """
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        # 입력 임베딩
        self.input_embedding = nn.Linear(input_dim, hidden_dim)

        # 위치 인코딩
        self.pos_encoder = PositionalEncoding(hidden_dim)

        # Transformer 인코더
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )

        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        # 출력 레이어
        self.output_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim)
        )

        logger.info(f"PathTransformer initialized - "
                   f"input_dim: {input_dim}, hidden_dim: {hidden_dim}, "
                   f"heads: {num_heads}, layers: {num_layers}")

    def forward(self, x, mask=None):
        """
        Forward pass

        Args:
            x: [batch, seq_len, input_dim]
            mask: Attention mask

        Returns:
            [batch, seq_len, output_dim]
        """
        # 입력 임베딩
        x = self.input_embedding(x)

        # 위치 인코딩
        x = self.pos_encoder(x)

        # Transformer 인코더
        x = self.transformer_encoder(x, src_key_padding_mask=mask)

        # 출력
        output = self.output_head(x)

        return output


class TransformerPathController:
    """
    Transformer 기반 경로 제어기
    센서 데이터를 입력받아 제어 명령 생성
    """

    def __init__(self, config: Dict):
        """
        Args:
            config: 모델 설정
        """
        self.config = config

        # 모델 파라미터
        input_dim = config.get('input_dim', 10)
        hidden_dim = config.get('hidden_dim', 256)
        num_heads = config.get('num_heads', 8)
        num_layers = config.get('num_layers', 4)
        dropout = config.get('dropout', 0.1)

        # 모델 생성
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = PathTransformer(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            output_dim=2,  # steering angle, throttle
            dropout=dropout
        ).to(self.device)

        # 입력 시퀀스 길이
        self.sequence_length = config.get('input_sequence_length', 50)

        # 입력 버퍼
        self.input_buffer = []

        # 정규화 파라미터
        self.input_mean = None
        self.input_std = None

        logger.info(f"TransformerPathController initialized on {self.device}")

    def process_sensor_data(self, sensor_data: Dict) -> np.ndarray:
        """
        센서 데이터를 모델 입력으로 변환

        Args:
            sensor_data: 센서 데이터 딕셔너리

        Returns:
            입력 벡터
        """
        # 센서 데이터 추출 및 정규화
        features = []

        # GPS 데이터
        if 'gps' in sensor_data:
            features.extend([
                sensor_data['gps'].get('latitude', 0),
                sensor_data['gps'].get('longitude', 0)
            ])

        # IMU 데이터
        if 'imu' in sensor_data:
            features.extend(sensor_data['imu'].get('acceleration', [0, 0, 0]))
            features.extend(sensor_data['imu'].get('gyroscope', [0, 0, 0]))

        # 속도
        if 'velocity' in sensor_data:
            features.append(sensor_data['velocity'])

        # 조향각
        if 'steering_angle' in sensor_data:
            features.append(sensor_data['steering_angle'])

        # 경로 오차
        if 'lateral_error' in sensor_data:
            features.append(sensor_data['lateral_error'])

        # 벡터로 변환
        feature_vector = np.array(features, dtype=np.float32)

        # 차원 맞추기
        if len(feature_vector) < self.config['input_dim']:
            feature_vector = np.pad(feature_vector,
                                   (0, self.config['input_dim'] - len(feature_vector)))
        elif len(feature_vector) > self.config['input_dim']:
            feature_vector = feature_vector[:self.config['input_dim']]

        return feature_vector

    def update(self, sensor_data: Dict) -> Dict:
        """
        센서 데이터로 제어 명령 계산

        Args:
            sensor_data: 센서 데이터

        Returns:
            제어 명령 딕셔너리
        """
        # 센서 데이터 처리
        feature_vector = self.process_sensor_data(sensor_data)

        # 버퍼에 추가
        self.input_buffer.append(feature_vector)

        # 버퍼 크기 유지
        if len(self.input_buffer) > self.sequence_length:
            self.input_buffer.pop(0)

        # 시퀀스가 충분하지 않으면 기본값 반환
        if len(self.input_buffer) < self.sequence_length:
            return {
                'steering_angle': 0.0,
                'throttle': 0.0,
                'status': 'warming_up'
            }

        # 입력 텐서 생성
        input_sequence = np.array(self.input_buffer)
        input_tensor = torch.FloatTensor(input_sequence).unsqueeze(0).to(self.device)

        # 모델 추론
        self.model.eval()
        with torch.no_grad():
            output = self.model(input_tensor)

            # 마지막 타임스텝의 출력 사용
            control = output[0, -1, :].cpu().numpy()

        steering_angle = float(control[0])
        throttle = float(control[1])

        # 제어 명령 제한
        steering_angle = np.clip(steering_angle, -np.radians(35), np.radians(35))
        throttle = np.clip(throttle, 0.0, 1.0)

        return {
            'steering_angle': steering_angle,
            'steering_angle_deg': np.degrees(steering_angle),
            'throttle': throttle,
            'status': 'active'
        }

    def train(self, training_data, epochs: int = 100, lr: float = 0.001):
        """
        모델 학습

        Args:
            training_data: 학습 데이터
            epochs: 에포크 수
            lr: 학습률
        """
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr)
        criterion = nn.MSELoss()

        self.model.train()

        for epoch in range(epochs):
            total_loss = 0

            for batch_input, batch_target in training_data:
                optimizer.zero_grad()

                # Forward
                output = self.model(batch_input)

                # Loss
                loss = criterion(output, batch_target)

                # Backward
                loss.backward()
                optimizer.step()

                total_loss += loss.item()

            avg_loss = total_loss / len(training_data)

            if (epoch + 1) % 10 == 0:
                logger.info(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.6f}")

    def save_model(self, path: str):
        """모델 저장"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'config': self.config
        }, path)

        logger.info(f"Model saved to {path}")

    def load_model(self, path: str):
        """모델 로드"""
        checkpoint = torch.load(path, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.config = checkpoint['config']

        logger.info(f"Model loaded from {path}")

    def reset(self):
        """입력 버퍼 초기화"""
        self.input_buffer.clear()


# 테스트 코드
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("\n=== Transformer Path Controller Test ===\n")

    # 설정
    config = {
        'input_dim': 10,
        'hidden_dim': 128,
        'num_heads': 4,
        'num_layers': 2,
        'dropout': 0.1,
        'input_sequence_length': 20
    }

    # 제어기 생성
    controller = TransformerPathController(config)

    # 테스트 데이터
    for i in range(50):
        sensor_data = {
            'gps': {'latitude': 37.5, 'longitude': 127.0},
            'imu': {
                'acceleration': [0.1, 0.0, 9.81],
                'gyroscope': [0.0, 0.0, 0.1]
            },
            'velocity': 1.0,
            'steering_angle': 0.05,
            'lateral_error': 0.02 * np.sin(i * 0.1)
        }

        result = controller.update(sensor_data)

        if i % 10 == 0:
            print(f"Step {i}: steering={result['steering_angle_deg']:.2f}°, "
                  f"throttle={result['throttle']:.2f}, "
                  f"status={result['status']}")
