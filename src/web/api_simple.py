#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# pyright配置指令
# pyright: reportMissingImports=false
# pyright: reportExplicitAny=false
# pyright: reportUnknownMemberType=false
# pyright: reportUnknownParameterType=false
# pyright: reportUnknownVariableType=false
# pyright: reportUnusedImport=false
# pyright: reportRedeclaration=false

"""
简化的API蓝图 - 处理API请求
Simplified API Blueprint - Handle API Requests
"""
import time
import os
import sys
import threading
import cv2
import numpy as np
import math
import tempfile
from pathlib import Path
from flask import Blueprint, request, jsonify, send_from_directory, Response
from werkzeug.utils import secure_filename
import logging
import base64
from typing import Any, Optional

# 项目根目录
project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

from src.core.detector import AnimalDetector
from src.core.behavior_analyzer import BehaviorAnalyzer
from src.core.tracker import CentroidTracker
from src.core.camera_handler import CameraHandler

bp = Blueprint('api', __name__)

# 全局变量 - 添加模型预加载和缓存机制
detector: Optional[AnimalDetector] = None
behavior_analyzer: Optional[BehaviorAnalyzer] = None
tracker: Optional[CentroidTracker] = None
_detector_initialized: bool = False  # 添加初始化状态标记

def draw_behavior_annotation(image: np.ndarray, behavior_data: dict[str, Any]) -> np.ndarray:
    """在图像上绘制行为标注"""
    try:
        # 获取边界框和行为信息
        bbox = behavior_data.get('bbox', [])
        behavior = behavior_data.get('behavior', 'standing')
        confidence = behavior_data.get('confidence', 0.0)
        animal_class = behavior_data.get('class', 'object')
        
        if len(bbox) != 4:
            return image
        
        x1, y1, x2, y2 = bbox
        
        # 定义不同行为的颜色
        behavior_colors = {
            'standing': (0, 0, 255),    # 蓝色 - 站立
            'walking': (0, 255, 0),     # 绿色 - 行走
            'running': (255, 0, 0),     # 红色 - 奔跑
            'eating': (0, 255, 255),    # 青色 - 吃东西
            'sleeping': (128, 0, 128)   # 紫色 - 睡觉
        }
        
        # 获取颜色，如果没有对应的行为颜色，使用默认颜色
        color = behavior_colors.get(behavior, (128, 128, 128))
        
        # 绘制边界框
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 3)
        
        # 构建标签文本
        label = f"{animal_class} {behavior}: {confidence:.3f}"
        
        # 计算标签大小
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
        
        # 绘制标签背景
        cv2.rectangle(image, (x1, y1 - label_size[1] - 10), 
                     (x1 + label_size[0] + 10, y1), color, -1)
        
        # 绘制标签文本
        cv2.putText(image, label, (x1 + 5, y1 - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # 在边界框内绘制行为名称
        behavior_text = behavior.upper()
        behavior_size = cv2.getTextSize(behavior_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
        behavior_x = x1 + (x2 - x1 - behavior_size[0]) // 2
        behavior_y = y1 + (y2 - y1 + behavior_size[1]) // 2
        
        # 绘制行为文本背景
        cv2.rectangle(image, (behavior_x - 5, behavior_y - behavior_size[1] - 5),
                     (behavior_x + behavior_size[0] + 5, behavior_y + 5), (0, 0, 0), -1)
        
        # 绘制行为文本
        cv2.putText(image, behavior_text, (behavior_x, behavior_y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        
        return image
        
    except Exception as e:
        logging.error(f"绘制行为标注失败: {e}")
        return image

def get_detector() -> Optional[AnimalDetector]:
    """获取检测器实例（确保YOLO模型正确加载）"""
    global detector, _detector_initialized
    
    if detector is None and not _detector_initialized:
        try:
            print("🔍 正在初始化YOLO检测器...")
            
            # 使用智能配置管理器获取检测配置
            from src.utils.config_manager import get_config_manager
            config_manager = get_config_manager()
            detection_config = config_manager.get_detection_config()
            
            # 使用配置中的模型路径和置信度阈值
            actual_model_path = detection_config['model_path']
            confidence_threshold = detection_config['confidence_threshold']
            
            print(f"📊 检测配置 - 模型: {actual_model_path}, 置信度: {confidence_threshold}")
            
            # 检查模型文件是否存在
            if not Path(actual_model_path).exists():
                print(f"❌ 模型文件不存在: {actual_model_path}")
                
                # 自动下载预训练模型
                print("🔍 尝试自动下载预训练模型...")
                try:
                    from ultralytics import YOLO
                    
                    # 根据模型路径确定要下载的模型类型
                    model_name = "yolo11n.pt" if "yolo11n" in actual_model_path else "yolov8n.pt"
                    print(f"📥 正在下载 {model_name}...")
                    
                    # 下载预训练模型
                    model = YOLO(model_name)
                    
                    # 保存模型到指定路径
                    project_root = Path(__file__).resolve().parent.parent.parent
                    downloaded_path = str(project_root / model_name)
                    
                    # 检查模型是否已下载
                    if Path(downloaded_path).exists():
                        print(f"✓ 模型已下载到: {downloaded_path}")
                        actual_model_path = downloaded_path
                    else:
                        # 如果模型文件不存在，尝试直接使用下载的模型
                        actual_model_path = model_name
                        print(f"🔁 使用在线模型: {model_name}")
                        
                except Exception as download_error:
                    print(f"❌ 模型下载失败: {download_error}")
                    
                    # 尝试使用根目录下的模型文件
                    project_root = Path(__file__).resolve().parent.parent.parent
                    root_model_path = str(project_root / "yolo11n.pt")
                    if Path(root_model_path).exists():
                        print(f"🔁 使用根目录模型: {root_model_path}")
                        actual_model_path = root_model_path
                    else:
                        print("❌ 没有可用的模型文件")
                        _detector_initialized = True
                        return None
            
            print(f"📁 使用YOLO模型文件: {actual_model_path}")
            
            # 直接测试YOLO模型加载
            try:
                from ultralytics import YOLO
                yolo_model = YOLO(actual_model_path)
                print(f"✓ YOLO模型加载成功: {yolo_model.info()}")
            except Exception as e:
                print(f"❌ YOLO模型加载失败: {e}")
                _detector_initialized = True
                return None
            
            detector = AnimalDetector(actual_model_path, confidence_threshold=confidence_threshold)
            
            # 强制加载模型
            if hasattr(detector, 'load_model'):
                success = detector.load_model()
                if success:
                    print(f"✓ 动物检测器初始化成功: {actual_model_path}")
                    # 预热模型（首次推理）
                    try:
                        warmup_image = np.zeros((100, 100, 3), dtype=np.uint8)
                        if hasattr(detector, 'detect'):
                            detector.detect(warmup_image)
                            print("✓ YOLO检测预热完成")
                    except Exception as warmup_error:
                        print(f"⚠ YOLO检测预热失败: {warmup_error}")
                else:
                    print("❌ 检测器模型加载失败")
                    detector = None
            else:
                print("⚠ 检测器缺少load_model方法")
                
        except Exception as e:
            print(f"❌ 检测器初始化失败: {e}")
            import traceback
            traceback.print_exc()
            detector = None
        
        _detector_initialized = True  # 标记为已初始化
    
    return detector

def get_behavior_analyzer() -> Optional[BehaviorAnalyzer]:
    """获取行为分析器实例（延迟加载）"""
    global behavior_analyzer
    if behavior_analyzer is None:
        try:
            # 使用智能配置管理器获取行为分析配置
            from src.utils.config_manager import get_config_manager
            config_manager = get_config_manager()
            behavior_config = config_manager.get_behavior_config()
            
            # 使用安全的字典访问方法
            model_path = behavior_config.get('model_path', './best.pt')
            confidence_threshold = behavior_config.get('confidence_threshold', 0.4)
            
            print(f"📊 行为分析配置 - 模型: {model_path}, 置信度: {confidence_threshold}")
            
            # 检查模型文件是否存在，如果不存在则自动下载
            if not Path(model_path).exists():
                print(f"❌ 行为模型文件不存在: {model_path}")
                
                # 自动下载预训练行为分类模型
                print("🔍 尝试自动下载行为分类模型...")
                try:
                    from ultralytics import YOLO
                    
                    # 下载行为分类模型
                    print("📥 正在下载行为分类模型...")
                    
                    # 尝试下载通用的行为分类模型
                    behavior_model = YOLO("yolov8n-cls.pt")  # 使用分类模型
                    
                    # 保存模型到指定路径
                    project_root = Path(__file__).resolve().parent.parent.parent
                    downloaded_path = str(project_root / "behavior_model.pt")
                    
                    # 检查模型是否已下载
                    if Path(downloaded_path).exists():
                        print(f"✓ 行为模型已下载到: {downloaded_path}")
                        model_path = downloaded_path
                    else:
                        # 如果模型文件不存在，尝试直接使用下载的模型
                        model_path = "yolov8n-cls.pt"
                        print(f"🔁 使用在线行为模型: yolov8n-cls.pt")
                        
                except Exception as download_error:
                    print(f"❌ 行为模型下载失败: {download_error}")
                    
                    # 尝试使用现有的模型文件
                    project_root = Path(__file__).resolve().parent.parent.parent
                    existing_paths = [
                        str(project_root / "model训练" / "training_results" / "animal_behavior_classification" / "weights" / "best.pt"),
                        str(project_root / "models" / "action.pt"),
                        str(project_root / "yolov8n-cls.pt")
                    ]
                    
                    for existing_path in existing_paths:
                        if Path(existing_path).exists():
                            print(f"🔁 使用现有模型: {existing_path}")
                            model_path = existing_path
                            break
                    else:
                        print("❌ 没有可用的行为模型文件")
                        behavior_analyzer = None
                        return behavior_analyzer
            
            # 初始化行为分析器
            behavior_analyzer = BehaviorAnalyzer(model_path, confidence_threshold=confidence_threshold)
            
            # 验证模型是否真正加载成功
            if behavior_analyzer.model_loaded:
                print(f"✓ 行为分析器初始化成功: {model_path}")
                print(f"✓ 模型支持的行为类别: {behavior_analyzer.behavior_classes}")
            else:
                print("⚠ 行为分析器初始化但模型未加载")
                behavior_analyzer = None
                
        except Exception as e:
            print(f"❌ 行为分析器初始化失败: {e}")
            behavior_analyzer = None
    return behavior_analyzer

def get_tracker() -> Optional[CentroidTracker]:
    """获取跟踪器实例（延迟加载）"""
    global tracker
    if tracker is None:
        try:
            tracker = CentroidTracker()
            print("✓ 质心跟踪器初始化成功")
        except Exception as e:
            print(f"⚠ 质心跟踪器初始化失败: {e}")
            tracker = None
    return tracker

def allowed_file(filename: str, allowed_extensions: set[str]) -> bool:
    """检查文件扩展名是否允许"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in allowed_extensions

def analyze_simple_behavior(frame_count: int, current_position: tuple[int, int], 
                          animal_info: dict[str, Any], bbox: tuple[int, int, int, int]) -> dict[str, Any]:
    """标准化行为分析 - 基于位置、运动和历史数据"""
    try:
        x, y = current_position
        x1, y1, x2, y2 = bbox
        width = x2 - x1
        height = y2 - y1
        aspect_ratio = width / height if height > 0 else 1.0
        
        # 获取历史位置信息
        history = animal_info.get('position_history', [])
        history.append((frame_count, x, y))
        
        # 只保留最近10帧的历史
        if len(history) > 10:
            history = history[-10:]
        
        # 计算运动信息
        movement = ""
        speed = 0
        if len(history) >= 2:
            _, prev_x, prev_y = history[-2]
            dx = x - prev_x
            dy = y - prev_y
            distance = math.sqrt(dx*dx + dy*dy)
            speed = distance
            
            # 判断运动方向和类型
            if distance > 50:  # 快速移动
                movement = "running"
            elif distance > 10:  # 正常移动
                movement = "walking"
            elif distance > 2:   # 缓慢移动
                movement = "walking"  # 缓慢移动也归类为行走
            else:  # 基本不动
                movement = "standing"
        
        # 基于位置判断行为
        behavior_type = movement
        confidence = 0.8
        description = f"动物{movement}"
        
        # 根据形状判断姿态
        if aspect_ratio > 2.0:  # 长条形 - 可能是趴下或躺下
            behavior_type = "lying_down"
            confidence = 0.7
            description = "动物处于趴卧状态"
        elif aspect_ratio < 0.7:  # 高瘦形 - 可能站立
            behavior_type = "standing"
            confidence = 0.8
            description = "动物处于站立状态"
        
        # 如果在画面边缘，可能是进出画面 - 映射到已知类别
        margin = 50
        if (x < margin or x > 1280 - margin or y < margin or y > 720 - margin):
            behavior_type = "walking"  # 进出画面通常是行走状态
            confidence = 0.9
            description = "动物正在移动（可能进入或离开画面）"
        
        # 如果运动缓慢且位置固定，可能是休息 - 映射到已知类别
        if movement == "standing" and speed < 2:
            behavior_type = "sitting"  # 静止状态映射为就坐
            confidence = 0.75
            description = "动物处于静止状态"
        
        # 更新历史位置
        animal_info['position_history'] = history
        
        return {
            'type': behavior_type,
            'confidence': confidence,
            'description': description,
            'speed': speed,
            'position': (x, y),
            'aspect_ratio': aspect_ratio
        }
        
    except Exception as e:
        logging.warning(f"行为分析计算失败: {e}")
        return {
            'type': 'standing',  # 默认返回站立状态而不是unknown
            'confidence': 0.3,
            'description': '无法确定行为，默认为站立状态',
            'speed': 0,
            'position': current_position,
            'aspect_ratio': 1.0
        }

def create_processed_video(input_path: str, output_path: str, detections: list[dict[str, Any]]) -> None:
    """创建带检测框的处理视频 - 逐帧实时框选"""
    try:
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            logging.error(f"无法打开输入视频: {input_path}")
            return
        
        # 获取视频属性
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cv2.CAP_PROP_FRAME_COUNT)
        
        logging.info(f"开始创建处理视频: 总帧数={total_frames}, 尺寸={width}x{height}, FPS={fps}")
        
        # 创建视频写入器
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # 将检测结果按帧号组织，并提取行为信息
        frame_detections_map = {}
        track_last_behavior = {}  # 存储每个track_id最后一次的行为分析结果
        
        # 先处理行为信息
        for detection in detections:
            frame_num = detection.get('frame', 0)
            track_id = detection.get('track_id')
            
            if frame_num not in frame_detections_map:
                frame_detections_map[frame_num] = []
            frame_detections_map[frame_num].append(detection)
            
            # 更新该track_id的最后一次行为信息
            if 'behavior' in detection and track_id is not None:
                track_last_behavior[track_id] = {
                    'behavior': detection.get('behavior', 'standing'),
                    'behavior_confidence': detection.get('behavior_confidence', 0.0),
                    'frame': frame_num
                }
        
        frame_idx = 0
        tracked_colors = {}  # 为每个track_id分配颜色
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # 获取当前帧的检测结果
            current_frame_detections = frame_detections_map.get(frame_idx, [])
            
            # 在当前帧上绘制所有检测框
            for detection in current_frame_detections:
                bbox = detection.get('bbox', [])
                if bbox and len(bbox) == 4:
                    x1, y1, x2, y2 = map(int, bbox)
                    class_name = detection.get('class_name', detection.get('class', 'object'))
                    confidence = detection.get('confidence', 0)
                    track_id = detection.get('track_id', None)
                    
                    # 为不同的track_id分配不同颜色
                    if track_id not in tracked_colors:
                        tracked_colors[track_id] = (
                            (0, 255, 0),   # 绿色
                            (255, 0, 0),   # 蓝色  
                            (0, 0, 255),   # 红色
                            (255, 255, 0), # 青色
                            (255, 0, 255), # 洋红色
                            (0, 255, 255), # 黄色
                        )[len(tracked_colors) % 6]
                    
                    color = tracked_colors[track_id]
                    
                    # 绘制边界框
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    
                    # 获取该track_id最后一次的行为信息
                    behavior_info = track_last_behavior.get(track_id, {})
                    current_behavior = behavior_info.get('behavior', 'standing')
                    # 绘制多行标签背景
                    lines = []
                    lines.append(f"ID:{track_id} {class_name}: {confidence:.2f}")
                    if current_behavior:
                        lines.append(current_behavior)
                    
                    # 计算标签总高度
                    line_height = 25
                    total_height = len(lines) * line_height
                    max_width = max([cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0] for line in lines])
                    
                    # 绘制标签背景
                    cv2.rectangle(frame, (x1, y1 - total_height - 10), 
                                (x1 + max_width + 10, y1), color, -1)
                    
                    # 绘制多行文字
                    for i, line in enumerate(lines):
                        y_pos = y1 - (len(lines) - i - 1) * line_height - 5
                        # 行为标签用黄色高亮
                        text_color = (0, 255, 255) if i > 0 else (255, 255, 255)  # 黄色vs白色
                        font_scale = 0.6 if i == 0 else 0.5  # 行为标签稍小
                        cv2.putText(frame, line, (x1 + 5, y_pos), 
                                  cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_color, 2)
            
            # 在视频左上角显示帧号
            cv2.putText(frame, f"Frame: {frame_idx}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            # 在视频右上角显示检测到的对象数量
            cv2.putText(frame, f"Objects: {len(current_frame_detections)}", 
                       (width - 150, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            out.write(frame)
            frame_idx += 1
            
            # 限制处理长度
            if frame_idx > 1000:  # 最多处理1000帧
                break
            
            # 每处理100帧输出一次进度
            if frame_idx % 100 == 0:
                logging.info(f"已处理 {frame_idx}/{total_frames} 帧")
        
        cap.release()
        out.release()
        logging.info(f"处理后的视频已保存: {output_path}, 共处理{frame_idx}帧")
        
    except Exception as e:
        logging.error(f"创建处理后视频错误: {str(e)}", exc_info=True)

@bp.route('/identify/image', methods=['POST'])
def identify_image():
    """识别图像中的动物（优化性能版本）"""
    try:
        # 检查两种可能的字段名
        if 'file' in request.files:
            file = request.files['file']
        elif 'image' in request.files:
            file = request.files['image']
        else:
            return jsonify({"success": False, "error": "没有图像文件"}), 400
        if file.filename == '':
            return jsonify({"success": False, "error": "未选择文件"}), 400
        
        if not allowed_file(file.filename, {'jpg', 'jpeg', 'png', 'bmp', 'tiff'}):
            return jsonify({"success": False, "error": "不支持的文件格式"}), 400
        
        # 保存临时文件
        with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as temp_file:
            file.save(temp_file.name)
            temp_path = temp_file.name
        
        try:
            # 读取图像并优化尺寸（提高性能）
            image = cv2.imread(temp_path)
            if image is None:
                return jsonify({"success": False, "error": "无法读取图像"}), 400
            
            # 优化图像尺寸以提高检测速度
            h, w = image.shape[:2]
            max_dimension = 800  # 限制最大尺寸
            if max(h, w) > max_dimension:
                scale = max_dimension / max(h, w)
                new_h, new_w = int(h * scale), int(w * scale)
                image = cv2.resize(image, (new_w, new_h))
                logging.info(f"图像尺寸优化: {w}x{h} -> {new_w}x{new_h}")
            
            # 获取检测器
            detector_instance = get_detector()
            if detector_instance is None:
                logging.error("检测器未初始化，无法进行识别")
                return jsonify({"success": False, "error": "检测器未初始化"}), 500
            
            logging.info(f"检测器已加载，开始识别图像，图像尺寸: {image.shape}")
            
            # 检测动物（使用优化的检测参数）
            detections = detector_instance.detect(image)
            logging.info(f"检测完成，共检测到 {len(detections)} 个对象")
            
            # 获取检测配置
            from src.utils.config_manager import get_config_manager
            config_manager = get_config_manager()
            detection_config = config_manager.get_detection_config()
            
            # 转换检测结果，只保留置信度大于阈值的检测
            results = []
            filtered_detections = []
            logging.info(f"开始处理 {len(detections)} 个检测结果，置信度阈值: {detection_config['confidence_threshold']}")
            
            for i, detection in enumerate(detections):
                confidence = detection.get('confidence', 0)
                class_name = detection.get('class_name', detection.get('class', 'object'))
                logging.info(f"检测结果 {i+1}: 类别={class_name}, 置信度={confidence:.3f}")
                
                if confidence > detection_config['confidence_threshold']:  # 使用配置的置信度阈值
                    bbox = detection.get('bbox', [])
                    if len(bbox) == 4:
                        x1, y1, x2, y2 = bbox
                        results.append({
                            "class": class_name,
                            "confidence": confidence,
                            "bbox": [x1, y1, x2, y2],
                            "label": f"{class_name} ({confidence:.2f})"
                        })
                        filtered_detections.append(detection)  # 用于后续行为分析
                        logging.info(f"✓ 保留检测结果 {i+1}: {class_name} (置信度: {confidence:.3f})")
                    else:
                        logging.warning(f"检测框格式错误，跳过: {bbox}")
                else:
                    logging.info(f"✗ 过滤检测结果 {i+1}: {class_name} (置信度{confidence:.3f}低于阈值{detection_config['confidence_threshold']})")
            
            logging.info(f"最终保留 {len(results)} 个检测结果")
            
            # 更新检测结果列表，只包含过滤后的检测
            detections = filtered_detections
            
            # 如果有检测到动物，尝试行为分析
            behaviors = []
            image_with_boxes = image.copy()  # 创建带标注的图像副本
            
            # 预先定义behavior_config变量，确保在任何情况下都有默认值
            behavior_config = {
                'confidence_threshold': 0.4,
                'model_path': './best.pt'
            }
            
            if results:
                behavior_analyzer_instance = get_behavior_analyzer()
                if behavior_analyzer_instance is not None:
                    # 获取行为分析配置，尝试更新默认值
                    try:
                        from src.utils.config_manager import get_config_manager
                        config_manager = get_config_manager()
                        behavior_config = config_manager.get_behavior_config()
                        
                        # 确保behavior_config有默认值
                        if not behavior_config:
                            behavior_config = {
                                'confidence_threshold': 0.4,
                                'model_path': './best.pt'
                            }
                    except Exception as e:
                        # 如果配置获取失败，使用默认配置
                        logging.warning(f"获取行为配置失败，使用默认配置: {e}")
                        behavior_config = {
                            'confidence_threshold': 0.4,
                            'model_path': './best.pt'
                        }
                # 注意：即使behavior_analyzer_instance为None，behavior_config变量也已经定义
                    
                    for detection in detections:
                        bbox = detection.get('bbox', [])
                        if len(bbox) == 4:
                            x1, y1, x2, y2 = bbox
                            # 确保边界框在图像范围内
                            x1 = max(0, x1)
                            y1 = max(0, y1)
                            x2 = min(image.shape[1], x2)
                            y2 = min(image.shape[0], y2)
                            
                            if x2 > x1 and y2 > y1:
                                try:
                                    # 使用 analyze_behavior 方法进行精确分析
                                    behavior_result = behavior_analyzer_instance.analyze_behavior(
                                        track_id=detection.get('track_id', 0), 
                                        bbox=[x1, y1, x2, y2], 
                                        frame=image
                                    )
                                    
                                    if behavior_result and behavior_result.get('confidence', 0.0) > behavior_config.get('confidence_threshold', 0.4):  # 使用配置的置信度阈值
                                        behavior_data = {
                                            "class": detection.get('class_name', detection.get('class', 'object')),
                                            "action": behavior_result.get('behavior', 'standing'),
                                            "behavior": behavior_result.get('behavior', 'standing'),
                                            "confidence": behavior_result.get('confidence', 0.0),
                                            "bbox": [x1, y1, x2, y2],
                                            "emoji": behavior_result.get('emoji', ''),
                                            "color": behavior_result.get('color', ''),
                                            "description": behavior_result.get('description', '')
                                        }
                                        behaviors.append(behavior_data)
                                        
                                        # 在图像上绘制行为标注
                                        draw_behavior_annotation(image_with_boxes, behavior_data)
                                        logging.info(f"行为分析成功: {behavior_result.get('behavior', 'standing')} (置信度: {behavior_result.get('confidence', 0.0):.3f})")
                                    else:
                                        # 置信度低于阈值，不加入结果列表
                                        confidence = behavior_result.get('confidence', 0.0) if behavior_result else 0.0
                                        logging.info(f"行为置信度{confidence:.3f}低于阈值{behavior_config.get('confidence_threshold', 0.4)}，已过滤")
                                        
                                except Exception as e:
                                    logging.warning(f"行为分析失败: {e}")
                                    # 失败的情况也不加入结果列表
                            else:
                                logging.warning(f"边界框无效: {x1},{y1},{x2},{y2}")
                        else:
                            logging.warning(f"检测框格式错误，跳过行为分析: {bbox}")
            
            # 将带标注的图像转换为base64
            import base64
            success, buffer = cv2.imencode('.jpg', image_with_boxes)
            if success:
                image_with_boxes_base64 = base64.b64encode(buffer).decode('utf-8')
            else:
                image_with_boxes_base64 = None
            
            # 手动处理JSON响应，确保中文正确编码
            import json
            response_data = {
                "success": True,
                "detections": results,
                "behaviors": behaviors,
                "total_animals": len(results),
                "image_with_boxes": image_with_boxes_base64
            }
            
            # 使用Flask的Response确保中文正确编码
            from flask import Response
            return Response(
                json.dumps(response_data, ensure_ascii=False),
                mimetype='application/json; charset=utf-8'
            )
            
        finally:
            # 清理临时文件
            try:
                os.unlink(temp_path)
            except:
                pass
                
    except Exception as e:
        logging.error(f"图像识别错误: {str(e)}", exc_info=True)
        return jsonify({"success": False, "error": f"处理图像时出错: {str(e)}"}), 500

@bp.route('/upload', methods=['POST'])
def upload_image():
    """上传并分析图像 - 兼容前端调用"""
    return identify_image()

@bp.route('/identify/base64', methods=['POST'])
def identify_base64():
    """识别Base64编码的图像"""
    try:
        data = request.get_json()
        if not data or 'image' not in data:
            return jsonify({"success": False, "error": "没有图像数据"}), 400
        
        # 解码Base64图像
        try:
            image_data = base64.b64decode(data['image'])
            with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as temp_file:
                temp_file.write(image_data)
                temp_path = temp_file.name
        except Exception as e:
            return jsonify({"success": False, "error": f"图像解码失败: {str(e)}"}), 400
        
        try:
            # 读取图像
            image = cv2.imread(temp_path)
            if image is None:
                return jsonify({"success": False, "error": "无法读取图像"}), 400
            
            # 获取检测器
            detector_instance = get_detector()
            if detector_instance is None:
                return jsonify({"success": False, "error": "检测器未初始化"}), 500
            
            # 获取检测配置
            from src.utils.config_manager import get_config_manager
            config_manager = get_config_manager()
            detection_config = config_manager.get_detection_config()
            
            # 检测动物
            detections = detector_instance.detect(image)
            
            # 获取检测配置
            from src.utils.config_manager import get_config_manager
            config_manager = get_config_manager()
            detection_config = config_manager.get_detection_config()
            
            # 转换检测结果，只保留置信度大于阈值的检测
            results = []
            filtered_detections = []
            logging.info(f"开始处理 {len(detections)} 个检测结果，置信度阈值: {detection_config['confidence_threshold']}")
            
            for i, detection in enumerate(detections):
                confidence = detection.get('confidence', 0)
                class_name = detection.get('class_name', detection.get('class', 'object'))
                logging.info(f"检测结果 {i+1}: 类别={class_name}, 置信度={confidence:.3f}")
                
                if confidence > detection_config['confidence_threshold']:  # 使用配置的置信度阈值
                    bbox = detection.get('bbox', [])
                    if len(bbox) == 4:
                        x1, y1, x2, y2 = bbox
                        results.append({
                            "class": class_name,
                            "confidence": confidence,
                            "bbox": [x1, y1, x2, y2],
                            "label": f"{class_name} ({confidence:.2f})"
                        })
                        filtered_detections.append(detection)  # 用于后续行为分析
                        logging.info(f"✓ 保留检测结果 {i+1}: {class_name} (置信度: {confidence:.3f})")
                    else:
                        logging.warning(f"检测框格式错误，跳过: {bbox}")
                else:
                    logging.info(f"✗ 过滤检测结果 {i+1}: {class_name} (置信度{confidence:.3f}低于阈值{detection_config['confidence_threshold']})")
            
            logging.info(f"最终保留 {len(results)} 个检测结果")
            
            # 更新检测结果列表，只包含过滤后的检测
            detections = filtered_detections
            
            # 如果有检测到动物，尝试行为分析
            behaviors = []
            
            # 预先定义behavior_config变量，确保在任何情况下都有默认值
            behavior_config = {
                'confidence_threshold': 0.4,
                'model_path': './best.pt'
            }
            
            if results:
                behavior_analyzer_instance = get_behavior_analyzer()
                if behavior_analyzer_instance is not None:
                    # 获取行为分析配置，尝试更新默认值
                    try:
                        from src.utils.config_manager import get_config_manager
                        config_manager = get_config_manager()
                        behavior_config = config_manager.get_behavior_config()
                        
                        # 确保behavior_config有默认值
                        if not behavior_config:
                            behavior_config = {
                                'confidence_threshold': 0.4,
                                'model_path': './best.pt'
                            }
                    except Exception as e:
                        # 如果配置获取失败，使用默认配置
                        logging.warning(f"获取行为配置失败，使用默认配置: {e}")
                        behavior_config = {
                            'confidence_threshold': 0.4,
                            'model_path': './best.pt'
                        }
                # 注意：即使behavior_analyzer_instance为None，behavior_config变量也已经定义
                    
                    for detection in detections:
                        bbox = detection.get('bbox', [])
                        if len(bbox) == 4:
                            x1, y1, x2, y2 = bbox
                            # 确保边界框在图像范围内
                            x1 = max(0, x1)
                            y1 = max(0, y1)
                            x2 = min(image.shape[1], x2)
                            y2 = min(image.shape[0], y2)
                            
                            if x2 > x1 and y2 > y1:
                                try:
                                    # 使用 analyze_behavior 方法进行精确分析
                                    behavior_result = behavior_analyzer_instance.analyze_behavior(
                                        track_id=detection.get('track_id', 0), 
                                        bbox=[x1, y1, x2, y2], 
                                        frame=image
                                    )
                                    
                                    if behavior_result and behavior_result.get('confidence', 0.0) > behavior_config.get('confidence_threshold', 0.4):
                                        behaviors.append({
                                            "class": detection.get('class_name', detection.get('class', 'object')),
                                            "action": behavior_result.get('behavior', 'standing'),
                                            "behavior": behavior_result.get('behavior', 'standing'),
                                            "confidence": behavior_result.get('confidence', 0.0),
                                            "bbox": [x1, y1, x2, y2],
                                            "emoji": behavior_result.get('emoji', ''),
                                            "color": behavior_result.get('color', ''),
                                            "description": behavior_result.get('description', '')
                                        })
                                        logging.info(f"行为分析成功: {behavior_result.get('behavior', 'standing')} (置信度: {behavior_result.get('confidence', 0.0):.3f})")
                                    else:
                                        confidence = behavior_result.get('confidence', 0.0) if behavior_result else 0.0
                                        logging.debug(f"行为分析置信度{confidence:.3f}低于阈值{behavior_config.get('confidence_threshold', 0.4)}，已过滤")
                                except Exception as e:
                                    logging.warning(f"行为分析失败: {e}")
                            else:
                                logging.warning(f"边界框无效: {x1},{y1},{x2},{y2}")
                        else:
                            logging.warning(f"检测框格式错误，跳过行为分析: {bbox}")
            
            # 手动处理JSON响应，确保中文正确编码
            import json
            response_data = {
                "success": True,
                "detections": results,
                "behaviors": behaviors,
                "total_animals": len(results)
            }
            
            # 使用Flask的Response确保中文正确编码
            from flask import Response
            return Response(
                json.dumps(response_data, ensure_ascii=False),
                mimetype='application/json; charset=utf-8'
            )
            
        finally:
            # 清理临时文件
            try:
                os.unlink(temp_path)
            except:
                pass
                
    except Exception as e:
        logging.error(f"Base64图像识别错误: {str(e)}", exc_info=True)
        return jsonify({"success": False, "error": f"处理图像时出错: {str(e)}"}), 500

@bp.route('/live_feed')
def live_feed():
    """实时视频流"""
    try:
        # 获取是否启用识别的参数
        enable_detection = request.args.get('detection', 'false').lower() == 'true'
        
        from flask import Response
        import cv2
        import time
        
        # 创建摄像头处理器 - 使用更高的帧率和分辨率
        camera: CameraHandler = CameraHandler(fps=60, width=640, height=480)  # 提高帧率到60fps，增加检测频率
        if not camera.start_camera():
            return jsonify({'success': False, 'error': '无法启动摄像头'})
        
        # 获取检测器和行为分析器（如果启用识别）
        detector = None
        behavior_analyzer_instance = None
        if enable_detection:
            detector = get_detector()
            if detector is None:
                logging.warning("检测器初始化失败，将运行无检测模式")
                enable_detection = False  # 自动回退到无检测模式
            else:
                # 尝试获取行为分析器（但不强制要求）
                behavior_analyzer_instance = get_behavior_analyzer()
                if behavior_analyzer_instance is None:
                    logging.warning("行为分析器初始化失败，将只进行检测不进行行为分析")
        
        # 用于限制检测和行为分析的频率
        frame_counter = 0
        behavior_analysis_counter = 0  # 行为分析计数器
        
        # 存储最新的检测结果，用于每帧绘制 - 使用线程安全的队列
        latest_detections = []
        detection_lock = threading.Lock()  # 添加线程锁
        
        # 导入全局统计变量
        global camera_stats
        
        def process_frame(frame):
            """处理帧的回调函数 - 支持行为分析的高性能版本"""
            nonlocal frame_counter, behavior_analysis_counter, behavior_analyzer_instance
            
            # 预先定义behavior_config变量，防止未定义错误
            behavior_config = {
                'confidence_threshold': 0.4,
                'model_path': './best.pt'
            }
            
            if not enable_detection or detector is None:
                return
                    
                # 连续检测：每帧都进行检测
                frame_counter += 1
            
            try:
                # 缩小帧尺寸进行检测以提高性能
                h, w = frame.shape[:2]
                scale = 0.5  # 50%分辨率进行检测
                small_frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
                
                # 检测动物并过滤置信度结果
                raw_detections: list[dict[str, Any]] = detector.detect(small_frame)
                filtered_detections: list[dict[str, Any]] = []
                
                # 获取检测配置
                from src.utils.config_manager import get_config_manager
                config_manager = get_config_manager()
                detection_config = config_manager.get_detection_config()
                detection_threshold = detection_config.get('confidence_threshold', 0.2)
                
                for detection in raw_detections:
                    confidence = detection.get('confidence', 0)
                    if confidence > detection_threshold:  # 使用配置的置信度阈值
                        bbox = detection.get('bbox', [])
                        if len(bbox) == 4:
                            filtered_detections.append(detection)
                            logging.debug(f"摄像头检测成功: {detection.get('class', 'object')} (置信度: {confidence:.3f})")
                        else:
                            logging.warning(f"摄像头检测框格式错误，跳过: {bbox}")
                    else:
                        logging.debug(f"摄像头置信度{confidence:.3f}低于阈值{detection_threshold}，已过滤")
                
                # 更新全局统计信息
                # 每次检测算作1次检测（无论检测到多少个动物）
                detection_count = 1 if len(filtered_detections) > 0 else 0
                
                camera_stats["last_detection_count"] = len(filtered_detections)  # 当前检测到的动物数量
                
                # 确保 total_detections 是整数类型
                current_total = camera_stats["total_detections"]
                if isinstance(current_total, (int, float)):
                    camera_stats["total_detections"] = int(current_total + detection_count)
                else:
                    # 如果类型不正确，重新初始化
                    camera_stats["total_detections"] = detection_count
                    
                camera_stats["detection_timestamp"] = int(time.time())
                
                # 保存检测结果用于每帧绘制 - 使用线程锁确保数据安全
                new_detections = []
                for detection in filtered_detections:
                    bbox = detection.get('bbox', [])
                    if len(bbox) == 4:
                        # 将检测框坐标缩放回原始尺寸
                        x1, y1, x2, y2 = bbox
                        x1, y1, x2, y2 = int(x1/scale), int(y1/scale), int(x2/scale), int(y2/scale)
                        
                        # 确保边界框在图像范围内
                        x1 = max(0, x1)
                        y1 = max(0, y1)
                        x2 = min(frame.shape[1], x2)
                        y2 = min(frame.shape[0], y2)
                        
                        if x2 > x1 and y2 > y1:
                            new_detections.append({
                                'bbox': [x1, y1, x2, y2],
                                'class_name': detection.get('class', 'object'),
                                'confidence': detection.get('confidence', 0),
                                'behavior_info': None  # 稍后填充行为信息
                            })
                
                # 使用线程锁更新检测结果
                with detection_lock:
                    latest_detections = new_detections
                
                # 如果有行为分析器且检测到动物，进行行为分析（每1次检测进行一次行为分析）
                if behavior_analyzer_instance is not None and len(filtered_detections) > 0:
                    behavior_analysis_counter += 1
                    if behavior_analysis_counter % 1 == 0:  # 每1次检测（每15帧）进行一次行为分析
                        logging.info(f"开始行为分析，检测到{len(filtered_detections)}个动物")
                        
                        current_behavior_analysis = []
                        
                        for i, detection in enumerate(filtered_detections):
                            bbox = detection.get('bbox', [])
                            if len(bbox) == 4:
                                # 将检测框坐标缩放回原始尺寸
                                x1, y1, x2, y2 = bbox
                                x1, y1, x2, y2 = int(x1/scale), int(y1/scale), int(x2/scale), int(y2/scale)
                                
                                # 确保边界框在图像范围内
                                x1 = max(0, x1)
                                y1 = max(0, y1)
                                x2 = min(frame.shape[1], x2)
                                y2 = min(frame.shape[0], y2)
                                
                                if x2 > x1 and y2 > y1:
                                    try:
                                        # 使用行为分析器进行行为分析
                                        behavior_result = behavior_analyzer_instance.analyze_behavior(
                                            track_id=detection.get('track_id', 0), 
                                            bbox=[x1, y1, x2, y2], 
                                            frame=frame
                                        )
                                        
                                        # 使用外部定义的behavior_config变量，避免重新定义
                                        if behavior_result and behavior_result.get('confidence', 0.0) > behavior_config.get('confidence_threshold', 0.4):
                                            # 更新对应的检测结果的行为信息
                                            if i < len(latest_detections):
                                                latest_detections[i]['behavior_info'] = behavior_result
                                            
                                            # 记录行为分析结果
                                            current_behavior_analysis.append({
                                                'class': detection.get('class', 'object'),
                                                'behavior': behavior_result.get('behavior', 'unknown'),
                                                'confidence': behavior_result.get('confidence', 0.0),
                                                'timestamp': time.time()
                                            })
                                            
                                            logging.info(f"行为分析成功: {behavior_result.get('behavior', 'unknown')} (置信度: {behavior_result.get('confidence', 0.0):.3f})")
                                        else:
                                            confidence = behavior_result.get('confidence', 0.0) if behavior_result else 0.0
                                            logging.debug(f"行为分析置信度{confidence:.3f}低于阈值{behavior_config.get('confidence_threshold', 0.4)}，已过滤")
                                    except Exception as e:
                                        logging.warning(f"行为分析失败: {e}")
                                else:
                                    logging.warning(f"边界框无效，跳过行为分析: {x1},{y1},{x2},{y2}")
                            else:
                                logging.warning(f"检测框格式错误，跳过行为分析: {bbox}")
                        
                        # 更新全局行为分析统计
                        camera_stats["last_behavior_analysis"] = current_behavior_analysis
                
                # 如果有行为分析器且检测到动物，进行行为分析（每5帧分析一次）
                behavior_results = []
                if behavior_analyzer_instance is not None and len(filtered_detections) > 0:
                    behavior_analysis_counter += 1
                    if behavior_analysis_counter % 1 == 0:  # 每1次检测（每5帧）进行一次行为分析
                        logging.info(f"开始行为分析，检测到{len(filtered_detections)}个动物")
                        
                        current_behavior_analysis = []
                        
                        for detection in filtered_detections:
                            bbox = detection.get('bbox', [])
                            if len(bbox) == 4:
                                # 将检测框坐标缩放回原始尺寸
                                x1, y1, x2, y2 = bbox
                                x1, y1, x2, y2 = int(x1/scale), int(y1/scale), int(x2/scale), int(y2/scale)
                                
                                # 确保边界框在图像范围内
                                x1 = max(0, x1)
                                y1 = max(0, y1)
                                x2 = min(frame.shape[1], x2)
                                y2 = min(frame.shape[0], y2)
                                
                                if x2 > x1 and y2 > y1:
                                    try:
                                        # 使用行为分析器进行行为分析
                                        behavior_result = behavior_analyzer_instance.analyze_behavior(
                                            track_id=detection.get('track_id', 0), 
                                            bbox=[x1, y1, x2, y2], 
                                            frame=frame
                                        )
                                        
                                        # 使用外部定义的behavior_config变量，避免重新定义
                                        if behavior_result and behavior_result.get('confidence', 0.0) > behavior_config.get('confidence_threshold', 0.4):
                                            behavior_results.append({
                                                'detection': detection,
                                                'behavior': behavior_result
                                            })
                                            
                                            # 记录行为分析结果
                                            current_behavior_analysis.append({
                                                'class': detection.get('class', 'object'),
                                                'behavior': behavior_result.get('behavior', 'unknown'),
                                                'confidence': behavior_result.get('confidence', 0.0),
                                                'timestamp': time.time()
                                            })
                                            
                                            logging.info(f"行为分析成功: {behavior_result.get('behavior', 'unknown')} (置信度: {behavior_result.get('confidence', 0.0):.3f})")
                                        else:
                                            confidence = behavior_result.get('confidence', 0.0) if behavior_result else 0.0
                                            logging.debug(f"行为分析置信度{confidence:.3f}低于阈值{behavior_config.get('confidence_threshold', 0.4)}，已过滤")
                                    except Exception as e:
                                        logging.warning(f"行为分析失败: {e}")
                                else:
                                    logging.warning(f"边界框无效，跳过行为分析: {x1},{y1},{x2},{y2}")
                            else:
                                logging.warning(f"检测框格式错误，跳过行为分析: {bbox}")
                        
                        # 更新全局行为分析统计
                        camera_stats["last_behavior_analysis"] = current_behavior_analysis
                
                # 在原始帧上绘制检测结果和行为分析结果
                for detection in filtered_detections:
                    bbox = detection.get('bbox', [])
                    class_name = detection.get('class', 'object')
                    confidence = detection.get('confidence', 0)
                    
                    if bbox and len(bbox) == 4:
                        # 将检测框坐标缩放回原始尺寸
                        x1, y1, x2, y2 = bbox
                        x1, y1, x2, y2 = int(x1/scale), int(y1/scale), int(x2/scale), int(y2/scale)
                        
                        # 确保边界框在图像范围内
                        x1 = max(0, x1)
                        y1 = max(0, y1)
                        x2 = min(frame.shape[1], x2)
                        y2 = min(frame.shape[0], y2)
                        
                        if x2 > x1 and y2 > y1:
                            # 查找该检测对应的行为分析结果
                            behavior_info = None
                            for br in behavior_results:
                                if br['detection'] == detection:
                                    behavior_info = br['behavior']
                                    break
                            
                            # 定义颜色 - 如果有行为分析结果，使用行为颜色，否则使用默认绿色
                            if behavior_info:
                                # 根据行为类型使用不同颜色
                                behavior_colors = {
                                    'standing': (0, 0, 255),    # 蓝色
                                    'walking': (0, 255, 0),     # 绿色
                                    'running': (255, 0, 0),     # 红色
                                    'eating': (0, 255, 255),    # 青色
                                    'sleeping': (128, 0, 128)   # 紫色
                                }
                                behavior_type = behavior_info.get('behavior', 'standing')
                                color = behavior_colors.get(behavior_type, (0, 255, 0))
                            else:
                                color = (0, 255, 0)  # 默认绿色
                            
                            # 绘制边界框 - 更细的线
                            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)
                            
                            # 构建标签文本
                            if behavior_info:
                                behavior_type = behavior_info.get('behavior', 'standing')
                                label = f"{class_name[:4]}:{behavior_type[:3]}:{confidence:.2f}"
                            else:
                                label = f"{class_name[:4]}:{confidence:.2f}"
                            
                            # 绘制标签 - 更小的字体
                            cv2.putText(frame, label, (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                        else:
                            logging.warning(f"缩放后边界框无效，跳过绘制: {x1},{y1},{x2},{y2}")
                    else:
                        logging.warning(f"检测框无效，跳过绘制: {bbox}")
                        
            except Exception as e:
                logging.error(f"处理帧错误: {e}")
        
        def generate():
            """生成JPEG帧流 - 真正的实时绘制版本"""
            
            # 帧率控制 - 调整为实际可达的15fps，匹配当前性能
            target_fps = 15
            frame_delay = 1.0 / target_fps
            last_frame_time = 0
            detection_counter = 0
            detection_interval = 2  # 每2帧检测一次，减少检测频率
            
            # 预先定义behavior_config变量
            behavior_config = {
                'confidence_threshold': 0.4,
                'model_path': './best.pt'
            }
            
            try:
                while camera.is_opened():
                    current_time = time.time()
                    
                    # 控制帧率
                    if current_time - last_frame_time < frame_delay:
                        time.sleep(0.005)  # 增加休眠时间，减少CPU占用
                        continue
                    
                    # 获取新帧
                    frame = camera.get_frame()
                    if frame is None:
                        # 如果获取帧失败，跳过当前循环
                        continue
                    
                    display_frame = frame.copy()
                    
                    # 如果有上一帧的检测结果，立即绘制
                    if enable_detection and hasattr(camera, 'last_detections'):
                        last_detections = getattr(camera, 'last_detections', [])
                        for detection in last_detections:
                            if detection.get('confidence', 0) > 0.2:
                                bbox = detection.get('bbox', [])
                                if len(bbox) == 4:
                                    x1, y1, x2, y2 = bbox
                                    # 确保边界框在图像范围内
                                    x1 = max(0, x1)
                                    y1 = max(0, y1)
                                    x2 = min(frame.shape[1], x2)
                                    y2 = min(frame.shape[0], y2)
                                    
                                    if x2 > x1 and y2 > y1:
                                        class_name = detection.get('class', 'object')
                                        confidence = detection.get('confidence', 0)
                                        
                                        # 绘制边界框
                                        color = (0, 255, 0)  # 默认绿色
                                        cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, 2)
                                        
                                        # 绘制标签
                                        label = f"{class_name[:4]}:{confidence:.2f}"
                                        cv2.putText(display_frame, label, (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                    
                    # 异步进行当前帧的检测（为下一帧做准备）
                    if enable_detection and detector is not None:
                        detection_counter += 1
                        
                        # 添加调试信息，确认检测是否执行
                        logging.debug(f"开始第{detection_counter}次检测")
                        
                        try:
                            # 检查帧是否有效
                            if frame is None or frame.shape[0] == 0 or frame.shape[1] == 0:
                                logging.debug("跳过无效帧")
                                # 跳过当前检测，但继续循环
                                pass
                            else:
                                # 缩小帧尺寸进行检测以提高性能
                                h, w = frame.shape[:2]
                                scale = 0.5  # 50%分辨率进行检测
                                small_frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
                                
                                # 检测动物并过滤置信度结果
                                raw_detections = detector.detect(small_frame)
                                
                                # 调试信息：显示检测结果状态
                                logging.debug(f"检测完成，结果数量: {len(raw_detections)}")
                                
                                # 在后台显示识别数据 - 无论是否有检测结果都输出调试信息
                                if raw_detections:
                                    logging.info(f"检测到 {len(raw_detections)} 个目标:")
                                    for i, detection in enumerate(raw_detections):
                                        confidence = detection.get('confidence', 0)
                                        class_name = detection.get('class', 'unknown')
                                        track_id = detection.get('track_id', 0)
                                        logging.info(f"  目标{i+1}: {class_name} (检测置信度: {confidence:.3f}, 跟踪ID: {track_id})")
                                else:
                                    logging.debug("当前帧未检测到任何目标")
                                
                                # 保存检测结果供下一帧使用
                                camera.last_detections = []  # type: ignore
                                for detection in raw_detections:
                                    confidence = detection.get('confidence', 0)
                                    if confidence > 0.2:  # 使用较低阈值保存更多检测结果
                                        # 缩放坐标回原始尺寸
                                        bbox = detection.get('bbox', [])
                                        if len(bbox) == 4:
                                            x1, y1, x2, y2 = bbox
                                            x1, y1, x2, y2 = int(x1/scale), int(y1/scale), int(x2/scale), int(y2/scale)
                                            detection['bbox'] = [x1, y1, x2, y2]
                                            camera.last_detections.append(detection)
                                
                                # 更新统计信息
                                camera_stats["last_detection_count"] = len(camera.last_detections)
                                camera_stats["detection_timestamp"] = int(time.time())
                        
                        except Exception as e:
                            logging.error(f"实时检测错误: {e}")
                            camera.last_detections = []
                    
                    # 编码为JPEG - 更低的质量以提高性能
                    _, jpeg = cv2.imencode('.jpg', display_frame, [cv2.IMWRITE_JPEG_QUALITY, 60])
                    frame_bytes = jpeg.tobytes()
                    
                    # 生成multipart响应
                    yield b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n'
                    
                    last_frame_time = current_time
                else:
                    time.sleep(0.02)  # 适当休眠减少CPU使用
                    
            except Exception as e:
                logging.error(f"生成视频流帧错误: {e}")
            finally:
                # 确保摄像头资源被正确释放
                if camera and camera.is_opened():
                    camera.stop_camera()
                    logging.info("摄像头资源已释放")
        
        return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')
    
    except Exception as e:
        logging.error(f"实时视频流错误: {str(e)}", exc_info=True)
        # 确保在异常情况下也释放摄像头资源
        try:
            # 使用更安全的变量检查方式
            if 'camera' in locals():
                camera_obj = locals()['camera']
                if camera_obj and hasattr(camera_obj, 'is_opened') and camera_obj.is_opened():
                    camera_obj.stop_camera()
        except (NameError, KeyError, AttributeError):
            # camera 变量可能未定义或没有相关属性，跳过资源释放
            pass
        return jsonify({'success': False, 'error': f'实时视频流错误: {str(e)}'})

@bp.route('/save_check_results', methods=['POST'])
def save_check_results():
    """保存检查结果"""
    try:
        from datetime import datetime
        import json
        
        # 获取请求数据
        data = request.json
        if data is None:
            return jsonify({'success': False, 'error': '请求数据为空'})
        
        check_results = data.get('check_results', [])
        
        if not check_results:
            return jsonify({'success': False, 'error': '没有检查结果可保存'})
        
        # 创建保存目录
        save_dir = os.path.join(project_root, 'results', 'camera_checks')
        os.makedirs(save_dir, exist_ok=True)
        
        # 生成文件名
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"camera_check_{timestamp}.json"
        filepath = os.path.join(save_dir, filename)
        
        # 保存结果
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump({
                'timestamp': timestamp,
                'total_frames': len(check_results),
                'results': check_results
            }, f, ensure_ascii=False, indent=2)
        
        # 记录日志
        logging.info(f"检查结果已保存到: {filepath}")
        
        # 返回成功响应
        return jsonify({
            'success': True,
            'filename': filename,
            'filepath': filepath,
            'total_frames': len(check_results)
        })
    
    except Exception as e:
        logging.error(f"保存检查结果错误: {str(e)}", exc_info=True)
        return jsonify({'success': False, 'error': f'保存检查结果错误: {str(e)}'})

# 注意：这个路由需要注册到主应用而不是蓝图，因为前端期望的是 /download/ 路径

@bp.route('/upload_video', methods=['POST'])
def upload_video():
    """上传并分析视频 - 兼容前端调用"""
    try:
        return identify_video()
    except Exception as e:
        import traceback
        error_details = {
            "success": False, 
            "error": f"视频处理错误: {str(e)}",
            "error_type": str(type(e).__name__),
            "traceback": traceback.format_exc()
        }
        logging.error(f"视频上传处理错误: {str(e)}", exc_info=True)
        return jsonify(error_details), 500

@bp.route('/identify/video', methods=['POST'])
def identify_video():
    """识别视频中的动物"""
    try:
        # 检查两种可能的字段名
        if 'video' in request.files:
            file = request.files['video']
        elif 'file' in request.files:
            file = request.files['file']
        else:
            return jsonify({"success": False, "error": "没有视频文件"}), 400
        
        if file.filename == '':
            return jsonify({"success": False, "error": "未选择文件"}), 400
        
        if not allowed_file(file.filename, {'mp4', 'avi', 'mov', 'mkv', 'flv'}):
            return jsonify({"success": False, "error": "不支持的视频格式"}), 400
        
        # 保存临时文件 - 使用更安全的文件名处理
        original_filename = secure_filename(file.filename)
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4', prefix='video_') as temp_file:
            file.save(temp_file.name)
            temp_path = temp_file.name
            logging.info(f"文件已保存: {original_filename} -> {temp_path}")
        
        try:
            # 获取检测器和跟踪器
            detector_instance = get_detector()
            tracker_instance = get_tracker()
            
            if detector_instance is None:
                logging.error("检测器未初始化")
                return jsonify({"success": False, "error": "检测器未初始化"}), 500
            
            if tracker_instance is None:
                logging.error("跟踪器未初始化")
                return jsonify({"success": False, "error": "跟踪器未初始化"}), 500
            
            # 处理视频
            cap = cv2.VideoCapture(temp_path)
            if not cap.isOpened():
                logging.error(f"无法打开视频文件: {temp_path}")
                return jsonify({"success": False, "error": "无法打开视频"}), 400
            
            # 获取视频信息用于调试
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_count_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            logging.info(f"视频信息: FPS={fps}, 总帧数={frame_count_total}, 文件路径={temp_path}")
            
            frame_count = 0
            all_detections = {}  # 按帧存储检测结果
            tracked_objects = {}  # 存储跟踪的动物信息
            behavior_samples = []  # 行为分析结果
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    logging.info(f"视频读取结束，共处理{frame_count}帧")
                    break
                
                # 定期记录处理进度
                if frame_count % 50 == 0:
                    logging.info(f"正在处理第{frame_count}帧...")
                
                try:
                    # 逐帧检测动物
                    raw_detections = detector_instance.detect(frame)
                    
                    # 过滤置信度大于阈值的检测结果
                    detections = []
                    # 获取检测配置
                    from src.utils.config_manager import get_config_manager
                    config_manager = get_config_manager()
                    detection_config = config_manager.get_detection_config()
                    detection_threshold = detection_config.get('confidence_threshold', 0.2)
                    
                    for detection in raw_detections:
                        confidence = detection.get('confidence', 0)
                        if confidence > detection_threshold:  # 使用配置的置信度阈值
                            bbox = detection.get('bbox', [])
                            if len(bbox) == 4:
                                detections.append(detection)
                                logging.debug(f"视频帧{frame_count}检测成功: {detection.get('class', 'object')} (置信度: {confidence:.3f})")
                            else:
                                logging.warning(f"视频帧{frame_count}检测框格式错误，跳过: {bbox}")
                        else:
                            logging.debug(f"视频帧{frame_count}置信度{confidence:.3f}低于阈值{detection_threshold}，已过滤")
                    
                except Exception as e:
                    logging.error(f"第{frame_count}帧检测失败: {str(e)}")
                    detections = []
                
                # 使用跟踪器进行对象跟踪
                if detections and len(detections) > 0:
                    # 提取边界框用于跟踪
                    boxes = []
                    for detection in detections:
                        if not isinstance(detection, dict):
                            logging.warning(f"检测结果格式错误，不是字典类型: {type(detection)}")
                            continue
                        bbox = detection.get('bbox')
                        if bbox is None or len(bbox) != 4:
                            logging.warning(f"检测框格式错误: {bbox}")
                            continue
                        boxes.append(bbox)
                    
                    # 更新跟踪器
                    try:
                        tracked_objects_dict = tracker_instance.update(boxes)
                    except Exception as e:
                        logging.error(f"跟踪器更新失败: {str(e)}")
                        tracked_objects_dict = {}
                    
                    # 处理跟踪结果 - 将跟踪结果与检测关联
                    frame_detections = []
                    for i, detection in enumerate(detections):
                        try:
                            # 为每个检测分配跟踪ID（确保始终有值）
                            track_id = len(tracked_objects) + 1000 + i  # 默认唯一ID
                            
                            # 尝试匹配跟踪ID
                            detection_bbox = detection.get('bbox', [])
                            if len(detection_bbox) != 4:
                                logging.warning(f"检测框格式错误，跳过: {detection_bbox}")
                                continue
                                
                            detection_centroid = (
                                int((detection_bbox[0] + detection_bbox[2]) / 2),
                                int((detection_bbox[1] + detection_bbox[3]) / 2)
                            )
                        except Exception as e:
                            logging.error(f"处理检测结果失败: {str(e)}")
                            continue
                        
                        # 找到最近的跟踪对象
                        min_distance = float('inf')
                        for tracked_id, tracked_centroid in tracked_objects_dict.items():
                            distance = math.sqrt(
                                (detection_centroid[0] - tracked_centroid[0]) ** 2 +
                                (detection_centroid[1] - tracked_centroid[1]) ** 2
                            )
                            if distance < min_distance and distance < 50:  # 距离阈值
                                min_distance = distance
                                track_id = tracked_id
                        
                        # 创建检测记录
                        detection_record = {
                            'track_id': track_id,
                            'frame': frame_count,
                            'class_name': detection.get('class_name', detection.get('class', 'object')),
                            'confidence': detection['confidence'],
                            'bbox': detection['bbox'],
                            'center': detection_centroid
                        }
                        frame_detections.append(detection_record)
                        
                        # 更新跟踪的动物信息
                        if track_id not in tracked_objects:
                            tracked_objects[track_id] = {
                                'id': track_id,
                                'class': detection.get('class_name', detection.get('class', 'object')),
                                'first_seen': frame_count,
                                'last_seen': frame_count,
                                'detection_count': 1,
                                'max_confidence': detection['confidence'],
                                'position_history': [(frame_count, detection_centroid[0], detection_centroid[1])]
                            }
                        else:
                            tracked_obj = tracked_objects[track_id]
                            tracked_obj['last_seen'] = frame_count
                            tracked_obj['detection_count'] += 1
                            tracked_obj['max_confidence'] = max(tracked_obj['max_confidence'], detection['confidence'])
                        
                        # 行为分析（每15帧进行一次）
                        if frame_count % 15 == 0:
                            try:
                                bbox = detection['bbox']
                                x1, y1, x2, y2 = map(int, bbox)
                            
                                # 确保边界框在画面范围内
                                x1 = max(0, x1)
                                y1 = max(0, y1)
                                x2 = min(frame.shape[1], x2)
                                y2 = min(frame.shape[0], y2)
                                
                                if x2 > x1 and y2 > y1:
                                    # 完全使用模型进行行为分析
                                    try:
                                        # 使用行为分析器模型
                                        behavior_analyzer_instance = get_behavior_analyzer()
                                        
                                        if behavior_analyzer_instance is not None:
                                            # 使用 analyze_behavior 方法进行精确分析
                                            behavior_result = behavior_analyzer_instance.analyze_behavior(
                                                track_id=track_id, 
                                                bbox=bbox, 
                                                frame=frame
                                            )
                                            
                                            if behavior_result:
                                                behavior_type = behavior_result.get('behavior', 'standing')
                                                behavior_confidence = behavior_result.get('confidence', 0.0)
                                                behavior_description = behavior_result.get('description', f'模型分析结果: {behavior_type}')
                                                behavior_used = "model"
                                                logging.info(f"第{frame_count}帧使用模型行为分析: {behavior_type} (置信度: {behavior_confidence:.3f})")
                                                
                                                # 添加行为样本 - 只有在模型分析成功时才执行
                                                behavior_samples.append({
                                                    'track_id': track_id,
                                                    'frame': frame_count,
                                                    'behavior': behavior_type,
                                                    'confidence': behavior_confidence,
                                                    'description': behavior_description,
                                                    'analysis_method': behavior_used  # 记录分析方法
                                                })
                                            else:
                                                raise Exception("模型分析返回空结果")
                                        else:
                                            raise Exception("行为分析器未初始化")
                                            
                                    except Exception as model_error:
                                        # 模型分析失败时记录警告，但不回退到其他方法
                                        logging.error(f"模型行为分析失败 - 第{frame_count}帧, ID{track_id}: {model_error}")
                                        # 跳过行为分析，继续处理下一个检测
                                        # 不添加任何行为样本，直接继续
                                        pass
                                        
                            except Exception as bbox_error:
                                logging.error(f"边界框处理失败 - 第{frame_count}帧, ID{track_id}: {bbox_error}")
                                # 边界框有问题时跳过行为分析
                                pass
                    
                    # 存储当前帧的检测结果
                    all_detections[frame_count] = frame_detections
                
                frame_count += 1
                
                # 限制处理帧数以避免过长等待
                if frame_count > 1000:  # 最多处理1000帧
                    break
            
            cap.release()
            
            # 创建输出视频（带检测框）
            output_path = os.path.join(tempfile.gettempdir(), f"processed_{file.filename}")
            
            # 合并行为分析结果到检测记录中
            all_detection_list = []
            for frame_detections in all_detections.values():
                for detection in frame_detections:
                    # 为每个检测找到对应的行为分析结果
                    track_id = detection.get('track_id')
                    frame_num = detection.get('frame')
                    
                    # 查找该帧该动物的行为分析结果
                    matching_behavior = None
                    for behavior in behavior_samples:
                        if behavior.get('track_id') == track_id and behavior.get('frame') == frame_num:
                            matching_behavior = behavior
                            break
                    
                    # 如果找到行为结果，添加到检测记录中
                    if matching_behavior:
                        detection['behavior'] = matching_behavior.get('behavior', 'standing')
                        detection['behavior_confidence'] = matching_behavior.get('confidence', 0.0)
                        detection['behavior_description'] = matching_behavior.get('description', '')
                    else:
                        detection['behavior'] = 'standing'
                        detection['behavior_confidence'] = 0.0
                        detection['behavior_description'] = '未检测到行为，默认为站立'
                    
                    all_detection_list.append(detection)
            
            create_processed_video(temp_path, output_path, all_detection_list)
            
            # 整理行为分析结果
            animal_behaviors = {}
            for behavior in behavior_samples:
                track_id = behavior['track_id']
                if track_id not in animal_behaviors:
                    animal_behaviors[track_id] = []
                animal_behaviors[track_id].append({
                    'frame': behavior['frame'],
                    'behavior': behavior['behavior'],
                    'confidence': behavior['confidence']
                })
            
            # 汇总跟踪结果
            result_animals = []
            for track_id, animal_info in tracked_objects.items():
                # 统计主要行为
                behaviors = animal_behaviors.get(track_id, [])
                behavior_summary = {}
                for behavior in behaviors:
                    behavior_name = behavior['behavior']
                    if behavior_name not in behavior_summary:
                        behavior_summary[behavior_name] = {
                            'count': 0,
                            'avg_confidence': 0,
                            'frames': []
                        }
                    behavior_summary[behavior_name]['count'] += 1
                    behavior_summary[behavior_name]['avg_confidence'] += behavior['confidence']
                    behavior_summary[behavior_name]['frames'].append(behavior['frame'])
                
                # 计算平均置信度
                for behavior_name, info in behavior_summary.items():
                    info['avg_confidence'] = info['avg_confidence'] / info['count']
                    info['frames'] = info['frames'][:5]  # 只保留前5个示例帧
                
                animal_info.update({
                    'duration': animal_info['last_seen'] - animal_info['first_seen'] + 1,
                    'behaviors': behavior_summary,
                    'total_behavior_samples': len(behaviors)
                })
                result_animals.append(animal_info)
            
            # 整理逐帧检测结果
            frame_by_frame_analysis = {}
            for frame_num, detections in all_detections.items():
                if detections:  # 只包含有检测的帧
                    frame_by_frame_analysis[str(frame_num)] = {
                        "detections": detections,
                        "detection_count": len(detections)
                    }
            
            # 统计分析方法
            analysis_method_stats = {}
            for behavior in behavior_samples:
                method = behavior.get('analysis_method', 'model')
                analysis_method_stats[method] = analysis_method_stats.get(method, 0) + 1
            
            return jsonify({
                "success": True,
                "total_frames": frame_count,
                "unique_animals": result_animals,
                "total_animals_detected": len(tracked_objects),
                "total_detections": len(all_detection_list),
                "total_behavior_analyses": len(behavior_samples),
                "analysis_method_stats": analysis_method_stats,  # 新增：分析方法统计
                "file_path": f"/download/processed_{file.filename}",
                "frame_by_frame_analysis": frame_by_frame_analysis,  # 逐帧分析结果
                "message": f"视频处理完成，共分析{frame_count}帧，检测到{len(tracked_objects)}只动物"
            })
            
        finally:
            # 清理临时文件
            try:
                os.unlink(temp_path)
            except:
                pass
                
    except Exception as e:
        logging.error(f"视频识别错误: {str(e)}", exc_info=True)
        return jsonify({"success": False, "error": f"处理视频时出错: {str(e)}"}), 500

@bp.route('/status', methods=['GET'])
def get_status():
    """获取系统状态"""
    try:
        return jsonify({
            "success": True,
            "status": {
                "detector": get_detector() is not None,
                "behavior_analyzer": get_behavior_analyzer() is not None,
                "tracker": get_tracker() is not None,
                "models_loaded": True
            }
        })
    except Exception as e:
        logging.error(f"获取系统状态错误: {str(e)}", exc_info=True)
        return jsonify({"success": False, "error": f"获取状态时出错: {str(e)}"}), 500

# 全局变量用于存储摄像头检测统计
camera_stats = {
    "last_detection_count": 0,
    "last_behavior_analysis": [],
    "detection_timestamp": 0,
    "total_detections": 0
}

@bp.route('/camera_stats', methods=['GET'])
def get_camera_stats():
    """获取摄像头检测统计信息"""
    try:
        global camera_stats
        
        # 检查数据是否过期（超过10秒）
        current_time = time.time()
        detection_timestamp = camera_stats["detection_timestamp"]
        # 确保检测时间戳是数字类型
        if isinstance(detection_timestamp, (int, float)):
            time_diff = current_time - detection_timestamp
        else:
            # 如果类型不正确，使用默认过期时间
            time_diff = float('inf')
        
        if time_diff > 10:
            return jsonify({
                "success": True,
                "data": {
                    "live": False,
                    "detection_count": 0,
                    "behaviors": [],
                    "message": "摄像头未检测到活动"
                }
            })
        
        return jsonify({
            "success": True,
            "data": {
                "live": True,
                "detection_count": camera_stats["last_detection_count"],
                "behaviors": camera_stats["last_behavior_analysis"],
                "total_detections": camera_stats["total_detections"],
                "last_update": camera_stats["detection_timestamp"]
            }
        })
    except Exception as e:
        logging.error(f"获取摄像头统计错误: {str(e)}", exc_info=True)
        return jsonify({"success": False, "error": f"获取统计信息时出错: {str(e)}"}), 500



@bp.route('/health', methods=['GET'])
def health_check():
    """健康检查"""
    return jsonify({"status": "ok", "message": "API运行正常"})