#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
行为分析模块
Behavior Analysis Module
"""

# pyright配置指令
# pyright: reportMissingImports=false
# pyright: reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false
# pyright: reportExplicitAny=false

import cv2
import numpy as np
from pathlib import Path
import logging
from typing import List, Dict, Optional, Tuple, Any
from collections import deque

logger = logging.getLogger(__name__)

class BehaviorAnalyzer:
    """行为分析器类"""
    
    def __init__(self, model_path: str, confidence_threshold: float = 0.6):
        """
        初始化行为分析器
        
        Args:
            model_path: 模型路径
            confidence_threshold: 置信度阈值
        """
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        
        # 行为类别映射 - 与模型实际类别顺序保持一致
        self.behavior_classes = [
            "eating",     # 0 - 吃东西
            "running",    # 1 - 奔跑
            "sleeping",   # 2 - 睡觉
            "standing",   # 3 - 站立
            "walking"     # 4 - 行走
        ]
        
        # 有效的类别映射（过滤掉模型可能输出的其他类别）
        self.valid_classes = {
            "eating": 0,
            "running": 1,
            "sleeping": 2,
            "standing": 3,
            "walking": 4
        }
        
        # 行为特征和颜色定义 - 5个类别
        self.behavior_info = {
            "standing": {
                "emoji": "🧍",
                "color": "酸橙绿",
                "rgb": (50, 205, 50),  # lime green
                "description": "四腿直立，身体垂直，警觉姿态",
                "characteristics": ["四肢直立", "身体垂直", "警觉状态"]
            },
            "walking": {
                "emoji": "🚶",
                "color": "浅绿色",
                "rgb": (144, 238, 144),  # light green
                "description": "平稳步态，四肢交替运动",
                "characteristics": ["中速移动", "四肢协调", "头部稳定"]
            },
            "running": {
                "emoji": "🏃",
                "color": "天蓝色",
                "rgb": (135, 206, 235),  # sky blue
                "description": "身体倾斜，腿部伸展，运动模糊",
                "characteristics": ["高速移动", "身体前倾", "腿部大幅度运动"]
            },
            "eating": {
                "emoji": "🍽️",
                "color": "深粉色",
                "rgb": (219, 112, 147),  # deep pink
                "description": "头部低下，嘴部接触食物",
                "characteristics": ["头部向下", "嘴部接触食物", "专注进食"]
            },
            "sleeping": {
                "emoji": "😴", 
                "color": "蓝紫色",
                "rgb": (138, 43, 226),  # blue-violet
                "description": "身体蜷缩，闭眼，放松姿态",
                "characteristics": ["身体蜷曲", "静止", "放松状态"]
            }
        }
        
        # 轨迹历史记录
        self.track_history = {}
        
        # YOLO模型实例
        self.model = None
        self.model_loaded = False
        logger.info(f"初始化行为分析器，模型路径: {model_path}")
        
        # 自动加载模型
        self.load_model()
    
    def load_model(self) -> bool:
        """
        加载YOLO行为识别模型
        
        Returns:
            是否成功加载
        """
        try:
            from ultralytics import YOLO
            
            # 检查模型文件是否存在
            model_path_obj = Path(self.model_path)
            
            # 如果路径不存在，尝试相对路径
            if not model_path_obj.exists():
                # 尝试从项目根目录查找
                project_root = Path(__file__).resolve().parent.parent.parent
                model_path_obj = project_root / self.model_path
                if not model_path_obj.exists():
                    logger.error(f"模型文件不存在: {self.model_path}")
                    return False
            
            logger.info(f"加载模型文件: {model_path_obj}")
            
            # 加载YOLO模型
            self.model = YOLO(str(model_path_obj))
            
            # 验证模型是否真正加载成功
            if hasattr(self.model, 'names'):
                actual_classes = list(self.model.names.values())
                logger.info(f"✓ 模型实际支持的类别: {actual_classes}")
                logger.info(f"✓ 代码中定义的类别: {self.behavior_classes}")
                
                # 检查类别是否匹配
                if len(actual_classes) != len(self.behavior_classes):
                    logger.warning(f"模型类别数({len(actual_classes)})与代码定义({len(self.behavior_classes)})不匹配")
                    # 强制使用5个核心类别，忽略模型中的额外类别
                    logger.info(f"✓ 强制使用5个核心类别: {self.behavior_classes}")
                
            self.model_loaded = True
            
            logger.info(f"✓ 成功加载YOLO行为识别模型: {model_path_obj}")
            return True
            
        except Exception as e:
            logger.error(f"❌ 加载YOLO模型失败: {e}")
            import traceback
            logger.error(f"详细错误信息: {traceback.format_exc()}")
            self.model_loaded = False
            return False
    
    def analyze_behavior(self, track_id: int, bbox: list[int], 
                       frame: np.ndarray = None) -> dict[str, Any]:
        """
        分析对象行为
        
        Args:
            track_id: 跟踪ID
            bbox: 边界框 [x1, y1, x2, y2]
            frame: 当前帧（必须提供）
            
        Returns:
            行为分析结果
        """
        if frame is None:
            logger.error("分析行为需要提供当前帧图像")
            return {'behavior': 'standing', 'confidence': 0.0}
            
        if not self.model_loaded:
            if not self.load_model():
                return {'behavior': 'standing', 'confidence': 0.0}
        
        try:
            # 从边界框提取ROI区域
            x1, y1, x2, y2 = bbox
            roi = frame[y1:y2, x1:x2]
            
            # 如果ROI太小，无法进行有效分析（提高阈值到40x40像素）
            if roi.size == 0 or roi.shape[0] < 40 or roi.shape[1] < 40:
                logger.warning(f"ROI区域太小，无法进行行为分析: {roi.shape}")
                return {'behavior': 'standing', 'confidence': 0.1}  # 降低默认置信度
            
            # 使用YOLO模型进行行为分析，使用更高的置信度阈值
            if self.model is None:
                logger.error("模型未正确加载，无法进行行为分析")
                return {'behavior': 'standing', 'confidence': 0.0}
            
            # 使用YOLO分类模型进行行为分析
            results = self.model(roi)
            
            if len(results) == 0:
                logger.debug("未检测到行为")
                return {'behavior': 'standing', 'confidence': 0.1}
            
            # YOLO分类模型返回的是概率分布，而不是边界框
            try:
                # 获取预测结果
                probs = results[0].probs  # 概率分布
                
                if probs is None:
                    logger.debug("未获得概率分布")
                    return {'behavior': 'standing', 'confidence': 0.1}
                
                # 获取所有类别的概率
                if hasattr(probs, 'data'):
                    all_probs = probs.data.cpu().numpy()
                    # 打印所有类别的概率，用于调试
                    logger.debug(f"所有类别概率: {all_probs}")
                
                # 获取最高概率的类别和置信度
                top1_idx = int(probs.top1)
                top1_conf = float(probs.top1conf)
                
                # 调试信息：显示检测到的类别ID和置信度
                logger.debug(f"检测到类别ID: {top1_idx}, 置信度: {top1_conf}")
                
                # 检查类别ID是否在有效范围内
                if top1_idx < len(self.behavior_classes):
                    best_behavior = self.behavior_classes[top1_idx]
                    max_confidence = top1_conf
                    logger.debug(f"映射到行为: {best_behavior}")
                else:
                    # 如果类别ID超出范围，映射到有效类别
                    best_behavior = self.behavior_classes[top1_idx % len(self.behavior_classes)]
                    max_confidence = top1_conf
                    logger.warning(f"类别ID {top1_idx} 超出范围，映射到: {best_behavior}")
                
                # 额外检查：确保最终行为在有效类别中
                if best_behavior not in self.valid_classes:
                    logger.warning(f"检测到无效行为类别: {best_behavior}，映射到standing")
                    best_behavior = 'standing'
                    
            except Exception as e:
                logger.error(f"处理分类结果失败: {e}")
                import traceback
                logger.error(f"详细错误: {traceback.format_exc()}")
                return {'behavior': 'standing', 'confidence': 0.1}
            
            # 如果最高置信度仍然低于阈值，返回standing但保持原始置信度
            if max_confidence < 0.4:  # 提高到0.4
                logger.debug(f"行为置信度过低({max_confidence:.3f})，使用默认行为: standing")
                best_behavior = 'standing'
                # 保持原始置信度，不要强制设为0.1
            
            # 最终验证：确保行为类别有效
            if best_behavior not in self.valid_classes:
                logger.warning(f"最终行为类别无效: {best_behavior}，强制映射到standing")
                best_behavior = 'standing'
                # 保持原始置信度，不要强制设为0.1
            
            # 获取行为详细信息
            behavior_info = self.behavior_info.get(best_behavior, {})
            
            logger.info(f"行为分析成功: {best_behavior} (置信度: {max_confidence:.3f})")
            
            return {
                'track_id': track_id,
                'behavior': best_behavior,
                'confidence': max_confidence,
                'bbox': bbox,
                'emoji': behavior_info.get('emoji', ''),
                'color': behavior_info.get('color', ''),
                'description': behavior_info.get('description', '')
            }
            
        except Exception as e:
            logger.error(f"行为分析失败: {e}")
            return {'behavior': 'standing', 'confidence': 0.0}
    
    def analyze(self, image: np.ndarray, detections: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
        """
        使用YOLO模型分析图像中的行为
        
        Args:
            image: 输入图像
            detections: 检测结果列表（可选）
            
        Returns:
            行为分析结果列表
        """
        if not self.model_loaded:
            if not self.load_model():
                logger.error("行为分析模型未加载")
                return [{'action': 'standing', 'confidence': 0.0}]
        
        try:
            # 使用YOLO模型进行推理，提高置信度阈值到0.4
            if self.model is None:
                logger.error("模型未正确加载，无法进行行为分析")
                return [{'action': 'standing', 'confidence': 0.0}]
            
            # 使用更高的置信度阈值，避免低置信度检测
            results = self.model(image, conf=0.4)
            
            behaviors = []
            
            # 处理YOLO检测结果
            for result in results:
                if result.boxes is not None:
                    boxes = result.boxes
                    
                    for i in range(len(boxes)):
                        # 获取边界框坐标
                        x1, y1, x2, y2 = boxes.xyxy[i].cpu().numpy()
                        bbox = [int(x1), int(y1), int(x2), int(y2)]
                        
                        # 获取类别和置信度
                        class_id = int(boxes.cls[i].cpu().numpy())
                        confidence = float(boxes.conf[i].cpu().numpy())
                        
                        # 获取行为类别名称
                        try:
                            if class_id < len(self.behavior_classes):
                                behavior_name = self.behavior_classes[class_id]
                            else:
                                # 使用模运算确保总是返回有效类别
                                behavior_name = self.behavior_classes[class_id % len(self.behavior_classes)]
                                logger.warning(f"类别ID {class_id} 超出范围，映射到: {behavior_name}")
                        except IndexError:
                            # 安全处理索引错误
                            behavior_name = "standing"
                            logger.warning(f"类别ID {class_id} 索引错误，使用默认行为: {behavior_name}")
                        
                        # 过滤低置信度检测结果，提高到0.4
                        if confidence < 0.4:
                            logger.debug(f"过滤低置信度行为检测: {behavior_name} (置信度: {confidence:.3f})")
                            continue
                        
                        # 获取行为详细信息
                        behavior_info = self.behavior_info.get(behavior_name, {})
                        
                        behavior_result = {
                            'action': behavior_name,
                            'behavior': behavior_name,  # 兼容性
                            'confidence': confidence,
                            'bbox': bbox,
                            'class_id': class_id,
                            'emoji': behavior_info.get('emoji', ''),
                            'color': behavior_info.get('color', ''),
                            'description': behavior_info.get('description', ''),
                            'characteristics': behavior_info.get('characteristics', [])
                        }
                        
                        behaviors.append(behavior_result)
                        logger.info(f"检测到行为: {behavior_name} (置信度: {confidence:.3f})")
            
            logger.info(f"行为分析完成，检测到 {len(behaviors)} 个行为")
            return behaviors
            
        except Exception as e:
            logger.error(f"YOLO行为分析失败: {e}")
            # 返回一个默认的失败行为，使用standing而不是unknown
            return [{
                'action': 'standing',
                'behavior': 'standing',
                'confidence': 0.0,
                'bbox': [0, 0, 0, 0],
                'class_id': -1,
                'emoji': '🧍',
                'color': '酸橙绿',
                'description': '行为分析失败，默认为站立'
            }]
    
    def update_track_history(self, track_id: int, bbox: list[int]) -> None:
        """
        更新跟踪历史
        
        Args:
            track_id: 跟踪ID
            bbox: 边界框 [x1, y1, x2, y2]
        """
        # 计算中心点
        center_x = int((bbox[0] + bbox[2]) / 2)
        center_y = int((bbox[1] + bbox[3]) / 2)
        
        # 初始化或更新轨迹历史
        if track_id not in self.track_history:
            self.track_history[track_id] = deque(maxlen=30)  # 保留30帧的历史
        
        self.track_history[track_id].append((center_x, center_y))
    
    def draw_behavior_info(self, image: np.ndarray, behavior_info: dict[str, Any]) -> np.ndarray:
        """
        在图像上绘制行为信息
        
        Args:
            image: 输入图像
            behavior_info: 行为信息
            
        Returns:
            绘制行为信息的图像
        """
        result_image = image.copy()
        
        track_id = behavior_info['track_id']
        behavior = behavior_info['behavior']
        confidence = behavior_info['confidence']
        bbox = behavior_info['bbox']
        
        # 绘制行为标签
        label = f"ID:{track_id} {behavior}: {confidence:.2f}"
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
        
        # 在边界框上方绘制行为标签
        cv2.rectangle(result_image, 
                    (bbox[0], bbox[1] - label_size[1] - 10), 
                    (bbox[0] + label_size[0], bbox[1]), 
                    (0, 0, 255), -1)
        cv2.putText(result_image, label, 
                   (bbox[0], bbox[1] - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        # 如果有轨迹历史，绘制轨迹
        if track_id in self.track_history and len(self.track_history[track_id]) > 1:
            points = list(self.track_history[track_id])
            for i in range(1, len(points)):
                cv2.line(result_image, points[i-1], points[i], (255, 0, 0), 2)
        
        return result_image


def main():
    """主函数 - 测试行为分析器"""
    import argparse
    import sys
    from pathlib import Path
    
    # 添加项目根目录到Python路径
    project_root = Path(__file__).resolve().parent.parent.parent
    sys.path.insert(0, str(project_root))
    
    parser = argparse.ArgumentParser(description='行为分析器测试')
    parser.add_argument('--image', type=str, help='测试图像路径')
    parser.add_argument('--model', type=str, default='models/behavior_classification.pt', help='模型路径')
    parser.add_argument('--output', type=str, help='输出图像路径')
    
    args = parser.parse_args()
    
    # 创建行为分析器
    analyzer = BehaviorAnalyzer(args.model)
    
    # 如果指定了图像路径，测试该图像
    if args.image:
        print(f"测试图像: {args.image}")
        image = cv2.imread(args.image)
        if image is None:
            print(f"错误: 无法读取图像 {args.image}")
            return
        
        # 执行行为分析
        behaviors = analyzer.analyze(image)
        result_image = image.copy()  # 创建结果图像副本
        
        if behaviors:
            behavior = behaviors[0]
            print(f"行为分析结果: {behavior['action']} (置信度: {behavior['confidence']:.3f})")
            # 在图像上绘制行为信息
            result_image = analyzer.draw_behavior_info(result_image, behavior)
        else:
            print("未检测到行为")
        
        # 保存或显示结果
        if args.output:
            cv2.imwrite(args.output, result_image)
            print(f"结果已保存到: {args.output}")
        else:
            cv2.imshow('行为分析结果', result_image)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
    else:
        # 交互模式
        print("行为分析器已初始化")
        print("使用 --image 参数指定要测试的图像")
        print(f"模型路径: {args.model}")
        
        # 测试创建随机图像
        print("\n测试随机图像分析...")
        test_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        behaviors = analyzer.analyze(test_image)
        if behaviors:
            behavior = behaviors[0]
            print(f"随机图像行为分析结果: {behavior['action']} (置信度: {behavior['confidence']:.3f})")
        else:
            print("未检测到行为")


if __name__ == '__main__':
    main()