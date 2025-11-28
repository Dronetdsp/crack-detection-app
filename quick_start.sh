#!/bin/bash
# Quick Start Script for Autonomous Cabbage Harvester System

echo "=============================================="
echo "Autonomous Cabbage Harvester System"
echo "Quick Start Setup"
echo "=============================================="

# 1. Conda 환경 생성
echo ""
echo "[1/4] Creating conda environment..."
conda env create -f environment.yml

# 2. 환경 활성화
echo ""
echo "[2/4] Activating environment..."
source $(conda info --base)/etc/profile.d/conda.sh
conda activate autonomous-cabbage-harvester

# 3. 패키지 설치
echo ""
echo "[3/4] Installing additional packages..."
pip install -e .

# 4. 테스트 실행
echo ""
echo "[4/4] Running test simulation..."
python main.py --environment cabbage_field --speed low --duration 50

echo ""
echo "=============================================="
echo "Setup complete!"
echo ""
echo "To run the system:"
echo "  conda activate autonomous-cabbage-harvester"
echo "  python main.py --help"
echo "=============================================="
