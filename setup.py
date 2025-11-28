"""
Setup script for Autonomous Cabbage Harvester System
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="autonomous-cabbage-harvester",
    version="1.0.0",
    author="Research Team",
    description="AI-driven autonomous vehicle testing and data collection system",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/crack-detection-app",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
    ],
    python_requires=">=3.10",
    install_requires=[
        "numpy>=1.24.0",
        "scipy>=1.10.0",
        "pandas>=2.0.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
        "scikit-learn>=1.3.0",
        "opencv-python>=4.8.0",
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "pyyaml>=6.0",
        "h5py>=3.9.0",
        "tqdm>=4.65.0",
    ],
    entry_points={
        "console_scripts": [
            "autonomous-harvester=main:main",
        ],
    },
)
