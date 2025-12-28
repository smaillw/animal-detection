#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
多目标跟踪模块
Multi-Object Tracking Module
"""

# pyright配置指令
# pyright: reportMissingImports=false
# pyright: reportExplicitAny=false
# pyright: reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false

import numpy as np
from typing import Any
import logging

logger = logging.getLogger(__name__)

class CentroidTracker:
    """质心跟踪器类"""
    
    max_disappeared: int
    max_distance: int
    next_object_id: int
    objects: dict[int, tuple[int, int]]
    disappeared: dict[int, int]
    
    def __init__(self, max_disappeared: int = 30, max_distance: int = 50):
        """
        初始化质心跟踪器
        
        Args:
            max_disappeared: 对象消失的最大帧数
            max_distance: 最大距离阈值
        """
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
        self.next_object_id = 0
        self.objects = {}  # 存储对象ID和质心
        self.disappeared = {}  # 存储对象消失的帧数
    
    def register(self, centroid: tuple[int, int]) -> int:
        """
        注册新对象
        
        Args:
            centroid: 质心坐标
            
        Returns:
            对象ID
        """
        self.objects[self.next_object_id] = centroid
        self.disappeared[self.next_object_id] = 0
        self.next_object_id += 1
        return self.next_object_id - 1
    
    def deregister(self, object_id: int) -> None:
        """
        注销对象
        
        Args:
            object_id: 对象ID
        """
        if object_id in self.objects:
            del self.objects[object_id]
        if object_id in self.disappeared:
            del self.disappeared[object_id]
    
    def update(self, rects: list[tuple[int, int, int, int]]) -> dict[int, tuple[int, int]]:
        """
        更新跟踪器
        
        Args:
            rects: 边界框列表，格式为 (x1, y1, x2, y2)
            
        Returns:
            对象ID和质心的字典
        """
        if len(rects) == 0:
            # 所有对象都消失了
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
            return self.objects
        
        # 计算输入边界框的质心
        input_centroids = np.zeros((len(rects), 2), dtype="int")
        
        for (i, (startX, startY, endX, endY)) in enumerate(rects):
            cX = int((startX + endX) / 2.0)
            cY = int((startY + endY) / 2.0)
            input_centroids[i] = (cX, cY)
        
        # 如果当前没有跟踪的对象，则注册所有质心
        if len(self.objects) == 0:
            for i in range(len(input_centroids)):
                self.register(tuple(input_centroids[i]))
        else:
            # 获取现有对象的ID和质心
            object_ids = list(self.objects.keys())
            object_centroids = list(self.objects.values())
            
            # 计算距离矩阵
            distance_matrix = np.linalg.norm(np.array(object_centroids)[:, np.newaxis] - 
                             input_centroids[np.newaxis, :], axis=2)
            
            # 找到最小行/列索引
            rows = distance_matrix.min(axis=1).argsort()
            cols = distance_matrix.argmin(axis=1)[rows]
            
            # 跟踪已分配和未分配的行索引
            used_row_idxs: set[int] = set()
            used_col_idxs: set[int] = set()
            
            # 遍历(行,列)索引元组的组合
            for (row, col) in zip(rows, cols):
                # 如果已经检查过这个行或列，则忽略
                if row in used_row_idxs or col in used_col_idxs:
                    continue
                
                # 如果距离大于最大距离，则不关联
                if distance_matrix[row, col] > self.max_distance:
                    continue
                
                # 获取对象ID并更新其质心
                object_id = object_ids[row]
                self.objects[object_id] = tuple(input_centroids[col])
                self.disappeared[object_id] = 0
                
                # 标记已使用的行和列索引
                used_row_idxs.add(row)
                used_col_idxs.add(col)
            
            # 计算未使用的行和列索引
            unused_row_idxs = set(range(0, distance_matrix.shape[0])).difference(used_row_idxs)
            unused_col_idxs = set(range(0, distance_matrix.shape[1])).difference(used_col_idxs)
            
            # 如果对象数量大于等于输入质心数量，检查是否有对象消失
            if distance_matrix.shape[0] >= distance_matrix.shape[1]:
                for row in unused_row_idxs:
                    object_id = object_ids[row]
                    self.disappeared[object_id] += 1
                    
                    if self.disappeared[object_id] > self.max_disappeared:
                        self.deregister(object_id)
            
            # 否则注册新的质心作为可跟踪对象
            else:
                for col in unused_col_idxs:
                    self.register(tuple(input_centroids[col]))
        
        return self.objects

class ObjectTracker:
    """对象跟踪器类"""
    
    tracker: CentroidTracker
    
    def __init__(self, max_disappeared: int = 30, max_distance: int = 50):
        """
        初始化对象跟踪器
        
        Args:
            max_disappeared: 对象消失的最大帧数
            max_distance: 最大距离阈值
        """
        self.tracker = CentroidTracker(max_disappeared, max_distance)
        logger.info(f"初始化对象跟踪器，最大消失帧数: {max_disappeared}, 最大距离: {max_distance}")
    
    def update(self, detections: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """
        更新跟踪器
        
        Args:
            detections: 检测结果列表
            
        Returns:
            跟踪结果列表
        """
        # 提取边界框
        rects: list[tuple[int, int, int, int]] = []
        for detection in detections:
            x1, y1, x2, y2 = detection['bbox']
            rects.append((x1, y1, x2, y2))
        
        # 更新跟踪器
        objects = self.tracker.update(rects)
        
        # 创建跟踪结果
        tracked_objects: list[dict[str, Any]] = []
        for (object_id, centroid) in objects.items():
            # 找到对应的检测结果
            matched_detection = None
            min_distance = float('inf')
            
            for detection in detections:
                x1, y1, x2, y2 = detection['bbox']
                cX = int((x1 + x2) / 2.0)
                cY = int((y1 + y2) / 2.0)
                
                distance = np.sqrt((cX - centroid[0])**2 + (cY - centroid[1])**2)
                if distance < min_distance:
                    min_distance = distance
                    matched_detection = detection
            
            if matched_detection and min_distance < self.tracker.max_distance:
                tracked_object = matched_detection.copy()
                tracked_object['track_id'] = object_id
                tracked_objects.append(tracked_object)
        
        return tracked_objects


def main():
    """主函数 - 测试对象跟踪器"""
    import argparse
    import sys
    import random
    from pathlib import Path
    
    # 添加项目根目录到Python路径
    project_root = Path(__file__).resolve().parent.parent.parent
    sys.path.insert(0, str(project_root))
    
    parser = argparse.ArgumentParser(description='对象跟踪器测试')
    _ = parser.add_argument('--max_disappeared', type=int, default=30, help='对象消失的最大帧数')
    _ = parser.add_argument('--max_distance', type=int, default=50, help='最大距离阈值')
    _ = parser.add_argument('--frames', type=int, default=10, help='测试帧数')
    
    args = parser.parse_args()
    
    # 创建跟踪器
    tracker = CentroidTracker(args.max_disappeared, args.max_distance)
    
    print(f"跟踪器已初始化")
    print(f"最大消失帧数: {args.max_disappeared}")
    print(f"最大距离阈值: {args.max_distance}")
    print(f"测试帧数: {args.frames}")
    
    # 模拟检测序列
    print("\n开始模拟跟踪测试...")
    
    # 创建一些模拟对象
    objects = []
    for i in range(3):  # 3个对象
        objects.append({
            'id': i,
            'x': random.randint(50, 200),
            'y': random.randint(50, 200),
            'vx': random.uniform(-2, 2),  # x方向速度
            'vy': random.uniform(-2, 2)   # y方向速度
        })
    
    # 模拟多帧跟踪
    for frame in range(args.frames):
        # 生成当前帧的检测
        detections = []
        for obj in objects:
            # 更新对象位置
            obj['x'] += obj['vx']
            obj['y'] += obj['vy']
            
            # 随机添加一些噪声
            x = int(obj['x'] + random.uniform(-5, 5))
            y = int(obj['y'] + random.uniform(-5, 5))
            w = random.randint(20, 40)
            h = random.randint(20, 40)
            
            # 模拟检测（随机丢失一些对象）
            if random.random() > 0.1:  # 90%概率检测到
                detections.append({
                    'class': f'object_{obj["id"]}',
                    'confidence': random.uniform(0.7, 0.95),
                    'bbox': [x, y, x+w, y+h]
                })
        
        # 更新跟踪器
        tracked_objects = tracker.update(detections)
        
        # 显示跟踪结果
        print(f"\n帧 {frame+1}:")
        print(f"  检测到 {len(detections)} 个对象")
        print(f"  跟踪到 {len(tracked_objects)} 个对象")
        
        # tracked_objects 是字典，键是对象ID，值是质心坐标
        for obj_id, centroid in tracked_objects.items():
            print(f"    对象ID: {obj_id}, 位置: {centroid}")
        
        # 随机让一些对象消失
        for obj in objects:
            if random.random() < 0.05:  # 5%概率消失
                obj['disappeared'] = obj.get('disappeared', 0) + 1
            else:
                obj['disappeared'] = 0
    
    print("\n跟踪测试完成")


if __name__ == '__main__':
    main()