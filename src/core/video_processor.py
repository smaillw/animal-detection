#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
视频处理器模块
Video Processor Module
"""

import os
import cv2
import numpy as np
import time
from pathlib import Path
from typing import Optional, Dict, Any, List, Callable
import logging

from src.utils.video_utils import VideoCapture, VideoWriter

logger = logging.getLogger(__name__)

class VideoProcessor:
    """视频处理器类 - 用于处理动物检测和行为分析视频"""
    
    def __init__(self, detector=None, tracker=None, behavior_analyzer=None, 
                 output_dir="output", frame_interval: int = 1, 
                 progress_callback: Callable | None = None):
        """
        初始化视频处理器
        
        Args:
            detector: 动物检测器
            tracker: 目标跟踪器
            behavior_analyzer: 行为分析器
            output_dir: 输出目录
            frame_interval: 处理间隔，每隔N帧处理一次
            progress_callback: 进度回调函数
        """
        self.detector = detector
        self.tracker = tracker
        self.behavior_analyzer = behavior_analyzer
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.frame_interval = frame_interval
        self.progress_callback = progress_callback
        
        # 处理状态
        self.is_processing = False
        self.should_stop = False
        self.processing_stats = {
            "total_frames": 0,
            "processed_frames": 0,
            "detections": 0,
            "tracks": 0,
            "behaviors": 0,
            "start_time": None,
            "end_time": None
        }
    
    def process_video(self, input_path: str, output_path: str | None = None,
                     show_detections: bool = True, show_tracking: bool = True,
                     show_behavior: bool = True) -> dict[str, Any]:
        """
        处理视频文件
        
        Args:
            input_path: 输入视频路径
            output_path: 输出视频路径
            show_detections: 是否显示检测结果
            show_tracking: 是否显示跟踪结果
            show_behavior: 是否显示行为分析结果
            
        Returns:
            处理结果统计
        """
        if self.is_processing:
            return {"success": False, "error": "已有视频正在处理中"}
        
        if not os.path.exists(input_path):
            return {"success": False, "error": f"视频文件不存在: {input_path}"}
        
        self.is_processing = True
        self.should_stop = False
        self.processing_stats["start_time"] = time.time()
        
        try:
            # 打开视频
            cap = VideoCapture(input_path)
            if not cap.is_opened():
                return {"success": False, "error": "无法打开视频文件"}
            
            # 获取视频信息
            fps = cap.fps
            width = cap.width
            height = cap.height
            total_frames = cap.total_frames
            
            # 设置输出路径
            if output_path is None:
                output_path = self.output_dir / f"processed_{int(time.time())}.mp4"
            
            # 创建视频写入器
            writer = VideoWriter(output_path, fps, (width, height))
            
            logger.info(f"开始处理视频: {input_path}")
            logger.info(f"视频信息: {width}x{height}, {fps} FPS, {total_frames} 帧")
            
            # 重置统计
            self.processing_stats.update({
                "total_frames": total_frames,
                "processed_frames": 0,
                "detections": 0,
                "tracks": 0,
                "behaviors": 0,
                "frame_interval": self.frame_interval
            })
            
            # 逐帧处理
            frame_count = 0
            processed_frames = 0
            all_detections = []
            all_behaviors = []
            
            while cap.is_opened() and not self.should_stop:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                
                # 按间隔处理帧
                if frame_count % self.frame_interval != 0:
                    # 仍然写入原始帧到输出
                    writer.write(frame)
                    continue
                
                processed_frames += 1
                self.processing_stats["processed_frames"] = processed_frames
                
                # 更新进度
                if self.progress_callback:
                    progress = frame_count / total_frames if total_frames > 0 else 0
                    self.progress_callback(progress, frame_count, total_frames)
                
                # 检测动物
                detections = []
                if self.detector and show_detections:
                    try:
                        raw_detections = self.detector.detect(frame)
                        
                        # 过滤置信度大于0.2的检测结果
                        filtered_detections = []
                        for detection in raw_detections:
                            confidence = detection.get('confidence', 0)
                            if confidence > 0.2:  # 只保留置信度大于0.2的检测
                                bbox = detection.get('bbox', [])
                                if len(bbox) == 4:
                                    filtered_detections.append(detection)
                                    logger.debug(f"动物检测成功: {detection.get('class', 'object')} (置信度: {confidence:.3f})")
                                else:
                                    logger.warning(f"检测框格式错误，跳过: {bbox}")
                            else:
                                logger.debug(f"动物置信度{confidence:.3f}低于阈值0.2，已过滤")
                        
                        detections = filtered_detections
                        self.processing_stats["detections"] += len(detections)
                        all_detections.extend(detections)
                        
                        # 在帧上绘制检测结果
                        for detection in detections:
                            bbox = detection.get('bbox', [])
                            if bbox and len(bbox) == 4:
                                x1, y1, x2, y2 = map(int, bbox)
                                # 确保边界框在图像范围内
                                x1 = max(0, x1)
                                y1 = max(0, y1)
                                x2 = min(frame.shape[1], x2)
                                y2 = min(frame.shape[0], y2)
                                
                                if x2 > x1 and y2 > y1:
                                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                                    label = detection.get('class', 'standing')
                                    confidence = detection.get('confidence', 0)
                                    cv2.putText(frame, f"{label}: {confidence:.2f}", 
                                               (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 
                                               0.5, (0, 255, 0), 2)
                            else:
                                logger.warning(f"检测框无效，跳过绘制: {bbox}")
                    except Exception as e:
                        logger.error(f"检测错误: {e}")
                
                # 目标跟踪
                if self.tracker and show_tracking and hasattr(self.tracker, 'update'):
                    try:
                        # 这里需要根据实际的tracker实现进行调整
                        objects = self.tracker.update(detections)
                        self.processing_stats["tracks"] += len(objects)
                        
                        # 在帧上绘制跟踪结果
                        for object_id, obj in objects.items():
                            if hasattr(obj, 'bbox'):
                                bbox = obj.bbox
                            elif isinstance(obj, dict) and 'bbox' in obj:
                                bbox = obj['bbox']
                            else:
                                continue
                                
                            if bbox:
                                x1, y1, x2, y2 = map(int, bbox)
                                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                                cv2.putText(frame, f"ID: {object_id}", 
                                           (x1, y1 - 30), cv2.FONT_HERSHEY_SIMPLEX, 
                                           0.5, (255, 0, 0), 2)
                    except Exception as e:
                        logger.error(f"跟踪错误: {e}")
                
                # 行为分析
                behaviors = []
                if self.behavior_analyzer and show_behavior:
                    try:
                        # 对每个检测到的动物进行行为分析
                        for detection in detections:
                            bbox = detection.get('bbox', [])
                            if bbox and len(bbox) == 4:
                                x1, y1, x2, y2 = map(int, bbox)
                                # 确保边界框在图像范围内
                                x1 = max(0, x1)
                                y1 = max(0, y1)
                                x2 = min(frame.shape[1], x2)
                                y2 = min(frame.shape[0], y2)
                                
                                if x2 > x1 and y2 > y1:
                                    # 提取ROI区域
                                    animal_img = frame[y1:y2, x1:x2]
                                    
                                    # 分析行为
                                    behavior_results = self.behavior_analyzer.analyze(animal_img)
                                    
                                    # 只保留置信度大于0.2的行为结果
                                    for behavior in behavior_results:
                                        confidence = behavior.get('confidence', 0)
                                        if confidence > 0.2:  # 只保留置信度大于0.2的行为
                                            behavior_with_bbox = behavior.copy()
                                            behavior_with_bbox['bbox'] = [x1, y1, x2, y2]
                                            behavior_with_bbox['frame'] = frame_count
                                            behaviors.append(behavior_with_bbox)
                                            
                                            # 在帧上绘制行为结果
                                            action = behavior_with_bbox.get('action', 'standing')
                                            cv2.putText(frame, f"Action: {action}", 
                                                       (x1, y2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 
                                                       0.5, (0, 0, 255), 2)
                                            logger.debug(f"行为分析成功: {action} (置信度: {confidence:.3f})")
                                        else:
                                            logger.debug(f"行为置信度{confidence:.3f}低于阈值0.2，已过滤")
                                else:
                                    logger.warning(f"边界框无效，跳过行为分析: {x1},{y1},{x2},{y2}")
                            else:
                                logger.warning(f"检测框格式错误，跳过行为分析: {bbox}")
                        
                        self.processing_stats["behaviors"] += len(behaviors)
                        all_behaviors.extend(behaviors)
                    except Exception as e:
                        logger.error(f"行为分析错误: {e}")
                
                # 写入处理后的帧
                writer.write(frame)
            
            # 释放资源
            cap.release()
            writer.release()
            
            # 更新统计
            self.processing_stats["end_time"] = time.time()
            processing_time = self.processing_stats["end_time"] - self.processing_stats["start_time"]
            
            result = {
                "success": True,
                "output_path": str(output_path),
                "stats": {
                    **self.processing_stats,
                    "processing_time": processing_time,
                    "total_frames_read": frame_count,
                    "fps": frame_count / processing_time if processing_time > 0 else 0
                },
                "detections": all_detections,
                "behaviors": all_behaviors
            }
            
            logger.info(f"视频处理完成: {output_path}")
            logger.info(f"处理统计: {result['stats']}")
            
            return result
            
        except Exception as e:
            logger.error(f"视频处理失败: {e}")
            return {"success": False, "error": str(e)}
            
        finally:
            self.is_processing = False
    
    def stop_processing(self):
        """停止视频处理"""
        self.should_stop = True
        logger.info("视频处理已停止")
    
    def get_processing_status(self) -> dict[str, Any]:
        """获取处理状态"""
        return {
            "is_processing": self.is_processing,
            "should_stop": self.should_stop,
            "stats": self.processing_stats
        }


def main():
    """主函数 - 视频处理器测试"""
    import argparse
    import sys
    import os
    from pathlib import Path
    import cv2
    import numpy as np
    import tempfile
    
    # 添加项目根目录到Python路径
    project_root = Path(__file__).resolve().parent.parent.parent
    sys.path.insert(0, str(project_root))
    
    parser = argparse.ArgumentParser(description='视频处理器测试')
    parser.add_argument('--input', type=str, help='输入视频路径')
    parser.add_argument('--output', type=str, help='输出视频路径')
    parser.add_argument('--detector-model', type=str, default='models/animal_detection.pt', help='检测模型路径')
    parser.add_argument('--behavior-model', type=str, default='models/behavior_classification.pt', help='行为分析模型路径')
    parser.add_argument('--frame-interval', type=int, default=30, help='处理间隔帧数')
    parser.add_argument('--create-test', action='store_true', help='创建测试视频')
    
    args = parser.parse_args()
    
    # 创建检测器和行为分析器
    try:
        from src.core.detector import AnimalDetector
        from src.core.behavior_analyzer import BehaviorAnalyzer
        from src.core.tracker import CentroidTracker
        
        detector = AnimalDetector(args.detector_model)
        behavior_analyzer = BehaviorAnalyzer(args.behavior_model)
        tracker = CentroidTracker()
    except Exception as e:
        print(f"创建模型失败: {e}")
        return
    
    # 创建视频处理器
    processor = VideoProcessor(
        detector=detector,
        tracker=tracker,
        behavior_analyzer=behavior_analyzer,
        frame_interval=args.frame_interval
    )
    
    if args.create_test:
        # 创建测试视频
        print("创建测试视频...")
        width, height = 640, 480
        fps = 30
        frames = 300  # 10秒
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        output_path = args.output or os.path.join(tempfile.gettempdir(), 'test_video.mp4')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        for frame_idx in range(frames):
            # 创建随机彩色帧
            frame = np.random.randint(0, 256, (height, width, 3), dtype=np.uint8)
            
            # 添加一些移动的对象
            x = int(width * 0.5 + 100 * np.sin(frame_idx * 0.05))
            y = int(height * 0.5 + 100 * np.cos(frame_idx * 0.05))
            
            cv2.circle(frame, (x, y), 20, (255, 255, 255), -1)
            
            out.write(frame)
        
        out.release()
        print(f"测试视频已创建: {output_path}")
        args.input = output_path
    
    if args.input:
        # 处理视频
        print(f"处理视频: {args.input}")
        if not os.path.exists(args.input):
            print(f"错误: 视频文件不存在 {args.input}")
            return
        
        # 处理视频
        result = processor.process_video(
            args.input,
            output_path=args.output,
            show_detections=True,
            show_tracking=True,
            show_behavior=True
        )
        
        print("处理完成")
        if result['success']:
            print(f"总帧数: {result['stats']['total_frames']}")
            print(f"处理帧数: {result['stats']['processed_frames']}")
            print(f"检测到的对象: {len(result['detections'])}")
            print(f"识别的行为: {len(result['behaviors'])}")
            
            if args.output:
                print(f"输出视频: {args.output}")
        else:
            print(f"处理失败: {result['error']}")
    else:
        print("视频处理器已创建")
        print("使用 --input 指定要处理的视频")
        print("使用 --create-test 创建测试视频")
        print("使用 --output 指定输出视频路径")


if __name__ == '__main__':
    main()