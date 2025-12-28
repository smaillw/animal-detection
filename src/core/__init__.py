#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
核心模块包初始化
Core Module Package Initialization
"""

# 导出核心模块中的主要类
from .detector import AnimalDetector
from .tracker import CentroidTracker
from .behavior_analyzer import BehaviorAnalyzer
from .video_processor import VideoProcessor

__all__ = [
    'AnimalDetector',
    'CentroidTracker',
    'BehaviorAnalyzer',
    'VideoProcessor'
]