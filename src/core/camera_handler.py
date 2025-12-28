#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
摄像头处理模块
Camera Handler Module
"""

# pyright配置指令
# pyright: reportMissingImports=false
# pyright: reportExplicitAny=false
# pyright: reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false

import cv2
import numpy as np
import time
import threading
from typing import Optional, Callable, Dict, Any, List
import logging
import warnings

# 完全禁用所有警告
warnings.filterwarnings("ignore")

logger = logging.getLogger(__name__)

# 尝试设置OpenCV日志级别
try:
    cv2.setLogLevel(cv2.LOG_LEVEL_ERROR)
except AttributeError:
    try:
        cv2.setLogLevel(2)  # 使用数值
    except:
        pass

class CameraHandler:
    """摄像头处理器类"""
    
    def __init__(self, camera_id: int = 0, fps: int = 30, width: int = 640, height: int = 480):
        """
        初始化摄像头处理器
        
        Args:
            camera_id: 摄像头ID
            fps: 帧率 (默认30fps，与GUI配置一致)
            width: 分辨率宽度 (默认640像素)
            height: 分辨率高度 (默认480像素)
        """
        self.camera_id: int = camera_id
        self.fps: int = fps
        self.width: int = width
        self.height: int = height
        self.cap = None
        self.is_running: bool = False
        self.is_paused: bool = False
        self.current_frame = None
        self.frame_lock = threading.Lock()
        self.callback = None
        self.thread = None
        self.last_detections: list[dict[str, Any]] = []  # 存储最近的检测结果
        
        logger.info(f"初始化摄像头处理器，摄像头ID: {camera_id}, 帧率: {fps}, 分辨率: {width}x{height}")
    
    def start_camera(self) -> bool:
        """
        启动摄像头
        
        Returns:
            是否成功启动
        """
        try:
            self.cap = cv2.VideoCapture(self.camera_id)
            if not self.cap.isOpened():
                logger.error(f"无法打开摄像头 {self.camera_id}")
                return False
            
            # 设置摄像头参数 (使用更高的分辨率和帧率)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self.cap.set(cv2.CAP_PROP_FPS, self.fps)
            
            # 尝试设置MJPEG格式以提高性能
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
            
            # 获取实际参数
            width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            actual_fps = self.cap.get(cv2.CAP_PROP_FPS)
            
            logger.info(f"摄像头已启动: {width}x{height}, {actual_fps} FPS")
            
            self.is_running = True
            self.is_paused = False
            
            # 启动捕获线程
            self.thread = threading.Thread(target=self._capture_loop)
            self.thread.daemon = True
            self.thread.start()
            
            return True
        except Exception as e:
            logger.error(f"启动摄像头失败: {e}")
            return False
    
    def stop_camera(self):
        """停止摄像头"""
        self.is_running = False
        
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=1.0)
        
        if self.cap:
            self.cap.release()
            self.cap = None
        
        logger.info("摄像头已停止")
    
    def _capture_loop(self):
        """摄像头捕获循环 - 优化版本"""
        frame_interval = 1.0 / self.fps
        last_time = time.time()
        frame_skip = 0  # 跳帧计数器
        
        while self.is_running:
            try:
                if not self.is_paused and self.cap is not None:
                    # 使用更彻底的警告抑制方法
                    import warnings
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        ret, frame = self.cap.read()
                    if ret:
                        # 保存原始帧
                        with self.frame_lock:
                            self.current_frame = frame.copy()
                        
                        # 如果有回调函数，调用它 (提高频率：每帧都处理)
                        frame_skip += 1
                        if self.callback and frame_skip % 1 == 0:
                            try:
                                self.callback(frame)
                            except Exception as e:
                                logger.error(f"回调函数执行错误: {e}")
                            frame_skip = 0
                    
                    # 更精确的帧率控制
                    current_time = time.time()
                    elapsed = current_time - last_time
                    sleep_time = max(0, frame_interval - elapsed)
                    if sleep_time > 0:
                        time.sleep(sleep_time)
                    last_time = current_time
                else:
                    # 暂停状态时降低CPU使用率
                    time.sleep(0.2)
            except Exception as e:
                logger.error(f"摄像头捕获循环错误: {e}")
                # 出现错误时短暂休眠，避免无限循环
                time.sleep(0.5)
    
    def get_frame(self) -> np.ndarray | None:
        """
        获取当前帧
        
        Returns:
            当前帧
        """
        with self.frame_lock:
            if self.current_frame is not None:
                return self.current_frame.copy()
            return None
    
    def set_callback(self, callback: Callable[[np.ndarray], None]):
        """
        设置帧处理回调函数
        
        Args:
            callback: 回调函数，接收帧作为参数
        """
        self.callback = callback
    
    def pause(self):
        """暂停摄像头"""
        self.is_paused = True
        logger.info("摄像头已暂停")
    
    def resume(self):
        """恢复摄像头"""
        self.is_paused = False
        logger.info("摄像头已恢复")
    
    def is_opened(self) -> bool:
        """
        检查摄像头是否已打开
        
        Returns:
            是否已打开
        """
        return self.cap is not None and self.cap.isOpened()


def main():
    """主函数 - 测试摄像头处理器"""
    import argparse
    import sys
    from pathlib import Path
    
    # 添加项目根目录到Python路径
    project_root = Path(__file__).resolve().parent.parent.parent
    sys.path.insert(0, str(project_root))
    
    parser = argparse.ArgumentParser(description='摄像头处理器测试')
    parser.add_argument('--camera-id', type=int, default=0, help='摄像头ID')
    parser.add_argument('--fps', type=int, default=30, help='帧率')
    
    args = parser.parse_args()
    
    # 创建摄像头处理器
    handler = CameraHandler(args.camera_id, args.fps)
    
    if not handler.start_camera():
        print("无法启动摄像头")
        return
    
    print("摄像头已启动，按 'q' 键退出")
    
    try:
        while True:
            frame = handler.get_frame()
            if frame is not None:
                cv2.imshow('Camera Test', frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord(' '):
                # 空格键暂停/恢复
                if handler.is_paused:
                    handler.resume()
                else:
                    handler.pause()
    except KeyboardInterrupt:
        print("\n用户中断")
    
    # 停止摄像头
    handler.stop_camera()
    cv2.destroyAllWindows()
    print("摄像头已停止")


if __name__ == '__main__':
    main()