#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
系统管理模块
System Management Module
"""

# pyright: reportMissingImports=false
# pyright: reportExplicitAny=false
# pyright: reportUnknownMemberType=false
# pyright: reportUnusedParameter=false
# pyright: reportRedeclaration=false
try:
    import cv2
except ImportError as e:
    print(f"Warning: Missing dependency {e}. Some features may not work.")
    cv2 = None

import time
from typing import Any
import logging
from pathlib import Path

try:
    from .detector import AnimalDetector
    from .tracker import ObjectTracker
    from .behavior_analyzer import BehaviorAnalyzer
    from ..utils.download_manager import DownloadManager
except ImportError as e:
    print(f"Warning: Import error: {e}")
    
    class MockComponent:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.model_loaded: bool = False
            self.model_path: str = ""
        def detect(self, *args: Any, **kwargs: Any) -> list[Any]:
            return []
        def update(self, *args: Any, **kwargs: Any) -> list[Any]:
            return []
        def analyze_behavior(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            return {}
        def draw_behavior_info(self, *args: Any, **kwargs: Any) -> Any:
            return None
        def draw_detections(self, *args: Any, **kwargs: Any) -> Any:
            return args[0] if args else None
    
    AnimalDetector = MockComponent
    ObjectTracker = MockComponent
    BehaviorAnalyzer = MockComponent
    DownloadManager = None

logger = logging.getLogger(__name__)

class SystemManager:
    """系统管理器类"""
    
    def __init__(self, config: dict[str, Any]) -> None:
        """
        初始化系统管理器
        
        Args:
            config: 配置字典
        """
        self.config: dict[str, Any] = config
        
        # 初始化检测器
        detection_config: Any = config.get('model', {}).get('detection', {})
        detector_config = {
            'detector': detection_config
        }
        self.detector: Any = AnimalDetector(detector_config)
        
        # 初始化跟踪器
        tracking_config: Any = config.get('model', {}).get('tracking', {})
        max_disappeared: int = tracking_config.get('max_disappeared', 30)
        max_distance: int = tracking_config.get('max_distance', 50)
        self.tracker: Any = ObjectTracker(max_disappeared, max_distance)
        
        # 初始化行为分析器
        behavior_config: Any = config.get('model', {}).get('behavior', {})
        behavior_model_path: str = behavior_config.get('model_path')
        behavior_confidence_threshold: float = behavior_config.get('confidence_threshold', 0.6)
        self.behavior_analyzer: Any = BehaviorAnalyzer(
            behavior_model_path, behavior_confidence_threshold
        )
        
        # 初始化下载管理器
        if DownloadManager is not None:
            detection_model_path: str = detection_config.get('model_path')
            models_dir = Path(detection_model_path).parent
            self.download_manager: Any = DownloadManager(str(models_dir))
        else:
            self.download_manager: Any = None
        
        # 性能监控
        self.frame_count: int = 0
        self.fps: float = 0
        self.last_frame_time: float = time.time()
        
        logger.info("系统管理器初始化完成")
    
    def process_image(self, image: Any) -> dict[str, Any]:
        """
        处理图像
        
        Args:
            image: 输入图像
            
        Returns:
            处理结果字典
        """
        start_time = time.time()
        
        # 检测
        detections = self.detector.detect(image)
        logger.debug(f"检测到 {len(detections)} 个对象")
        
        # 跟踪
        tracked_objects = self.tracker.update(detections)
        logger.debug(f"跟踪到 {len(tracked_objects)} 个对象")
        
        # 行为分析
        behavior_results = []
        for obj in tracked_objects:
            track_id = obj.get('track_id', 0)
            bbox = obj.get('bbox')
            
            bbox_list = list(bbox) if bbox is not None else []
            behavior_info = self.behavior_analyzer.analyze_behavior(track_id, bbox_list, image)
            behavior_results.append(behavior_info)
        
        # 更新帧计数和FPS
        self.frame_count += 1
        current_time = time.time()
        if current_time - self.last_frame_time >= 1.0:
            self.fps = self.frame_count / (current_time - self.last_frame_time)
            self.frame_count = 0
            self.last_frame_time = current_time
        
        processing_time = time.time() - start_time
        
        return {
            'detections': detections,
            'tracked_objects': tracked_objects,
            'behavior_results': behavior_results,
            'fps': self.fps,
            'processing_time': processing_time
        }
    
    def draw_results(self, image: Any, results: dict[str, Any]) -> Any:
        """
        在图像上绘制结果
        
        Args:
            image: 输入图像
            results: 处理结果
            
        Returns:
            绘制结果的图像
        """
        result_image = image.copy()
        
        # 绘制检测结果
        result_image = image.copy()
        
        # 绘制检测结果
        try:
            result_image = self.detector.draw_detections(image, results['detections'])
        except Exception:
            result_image = image.copy()
        
        # 绘制行为信息
        for behavior_info in results['behavior_results']:
            try:
                result_image = self.behavior_analyzer.draw_behavior_info(result_image, behavior_info)
            except Exception:
                pass
        
        # 绘制性能信息
        if cv2 is not None:
            try:
                fps_text = f"FPS: {results['fps']:.1f}"
                cv2.putText(result_image, fps_text, (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                
                time_text = f"Process Time: {results['processing_time']*1000:.1f}ms"
                cv2.putText(result_image, time_text, (10, 60), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            except Exception:
                pass  # 绘制失败时跳过
        
        return result_image
    
    def get_system_status(self) -> dict[str, Any]:
        """
        获取系统状态
        
        Returns:
            系统状态字典
        """
        download_status = self.download_manager.get_download_status() if self.download_manager else {}
        
        return {
            'detector_loaded': self.detector.model_loaded,
            'current_fps': self.fps,
            'total_frames_processed': self.frame_count,
            'download_status': download_status
        }
    
    def download_model(self, model_id: str, force: bool = False) -> bool:
        """
        下载模型
        
        Args:
            model_id: 模型ID
            force: 是否强制重新下载
            
        Returns:
            是否成功开始下载
        """
        if not self.download_manager:
            logger.error("下载管理器未初始化")
            return False
            
        return self.download_manager.download_model(model_id, force)
    
    def get_available_models(self) -> dict[str, Any]:
        """
        获取可下载的模型列表
        
        Returns:
            模型信息字典
        """
        if not self.download_manager:
            return {}
            
        return self.download_manager.list_available_models()
    
    def initialize_system(self) -> bool:
        """
        初始化系统
        
        Returns:
            bool: 是否初始化成功
        """
        try:
            # 检查检测器
            if not hasattr(self.detector, 'model_loaded'):
                logger.error("检测器未正确初始化")
                return False
            
            # 检查跟踪器
            if not hasattr(self.tracker, 'tracker'):
                logger.error("跟踪器未正确初始化")
                return False
            
            # 检查行为分析器
            if not hasattr(self.behavior_analyzer, 'model_loaded'):
                logger.error("行为分析器未正确初始化")
                return False
            
            # 检查下载管理器
            if self.download_manager is None:
                logger.error("下载管理器未正确初始化")
                return False
            
            logger.info("系统初始化成功")
            return True
        except Exception as e:
            logger.error(f"系统初始化失败: {e}")
            return False
    
    def list_models(self) -> dict[str, Any]:
        """
        列出可用的模型
        
        Returns:
            dict[str, Any]: 模型列表
        """
        models = {}
        
        try:
            # 添加检测模型
            if hasattr(self.detector, 'model_path'):
                models['detection'] = {
                    'path': self.detector.model_path,
                    'loaded': getattr(self.detector, 'model_loaded', False)
                }
            
            # 添加行为分析模型
            if hasattr(self.behavior_analyzer, 'model_path'):
                models['behavior'] = {
                    'path': self.behavior_analyzer.model_path,
                    'loaded': getattr(self.behavior_analyzer, 'model_loaded', False)
                }
            
            # 添加可下载的模型
            if self.download_manager:
                available = self.download_manager.list_available_models()
                models.update(available)
            
            return models
        except Exception as e:
            logger.error(f"获取模型列表失败: {e}")
            return {}


def main():
    """主函数 - 系统管理器测试"""
    import argparse
    import sys
    from pathlib import Path
    

    
    # 添加项目根目录到Python路径
    project_root = Path(__file__).resolve().parent.parent.parent
    sys.path.insert(0, str(project_root))
    
    parser = argparse.ArgumentParser(description='系统管理器测试')
    parser.add_argument('--config', type=str, default='config.yaml', help='配置文件路径')
    parser.add_argument('--list-models', action='store_true', help='列出可用模型')
    parser.add_argument('--init-system', action='store_true', help='初始化系统')
    
    args = parser.parse_args()
    
    # 加载配置
    try:
        with open(args.config, 'r', encoding='utf-8') as f:
            import json
            config = json.load(f)
    except Exception as e:
        print(f"加载配置文件失败: {e}")
        config = {}
    
    # 创建系统管理器
    manager = SystemManager(config)
    
    if args.list_models:
        models = manager.list_models()
        print("可用模型:")
        for model_id, model_info in models.items():
            print(f"  {model_id}: {model_info.get('description', '无描述')}")
    
    if args.init_system:
        print("初始化系统...")
        success = manager.initialize_system()
        if success:
            print("系统初始化成功")
        else:
            print("系统初始化失败")
        
        # 获取系统状态
        status = manager.get_system_status()
        print("\n系统状态:")
        for component, is_ready in status.items():
            status_text = "就绪" if is_ready else "未就绪"
            print(f"  {component}: {status_text}")
    
    if not args.list_models and not args.init_system:
        print("系统管理器已创建")
        print("使用 --list-models 列出可用模型")
        print("使用 --init-system 初始化系统")
        print(f"配置文件: {args.config}")


if __name__ == '__main__':
    main()