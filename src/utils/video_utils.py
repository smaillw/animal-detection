#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
视频处理工具模块
Video Processing Utilities Module
"""

# pyright配置指令
# pyright: reportMissingImports=false
# pyright: reportExplicitAny=false
# pyright: reportUnknownMemberType=false

import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Generator, Tuple, Any, Union
import logging

logger = logging.getLogger(__name__)

class VideoCapture:
    """视频捕获类"""
    
    def __init__(self, source: str | int):
        """
        初始化视频捕获
        
        Args:
            source: 视频文件路径或摄像头索引
        """
        if isinstance(source, str) and source.isdigit():
            source = int(source)
        
        self.cap = cv2.VideoCapture(source)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.current_frame = 0
        
        logger.info(f"打开视频源: {source}, 分辨率: {self.width}x{self.height}, FPS: {self.fps}")
    
    def is_opened(self) -> bool:
        """检查视频是否成功打开"""
        return self.cap.isOpened()
    
    def read(self) -> tuple[bool, np.ndarray[Any, Any] | None]:
        """
        读取下一帧
        
        Returns:
            (是否成功, 图像帧)
        """
        ret, frame = self.cap.read()
        if ret:
            self.current_frame += 1
        return ret, frame
    
    def set_position(self, frame_number: int) -> bool:
        """
        设置视频位置
        
        Args:
            frame_number: 帧号
            
        Returns:
            是否成功
        """
        success = self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        if success:
            self.current_frame = frame_number
        return success
    
    def release(self) -> None:
        """释放视频资源"""
        if self.cap.isOpened():
            self.cap.release()
            logger.info("视频资源已释放")

class VideoWriter:
    """视频写入类"""
    
    def __init__(self, output_path: str, fps: float, size: tuple[int, int], 
                 codec: str = "mp4v"):
        """
        初始化视频写入器
        
        Args:
            output_path: 输出视频路径
            fps: 帧率
            size: 视频大小 (width, height)
            codec: 视频编码器
        """
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        
        fourcc = cv2.VideoWriter_fourcc(*codec)
        self.writer = cv2.VideoWriter(
            str(self.output_path), fourcc, fps, size
        )
        
        self.fps = fps
        self.size = size
        self.frame_count = 0
        
        logger.info(f"创建视频写入器: {output_path}, 分辨率: {size}, FPS: {fps}")
    
    def write(self, frame: np.ndarray[Any, Any]) -> bool:
        """
        写入一帧
        
        Args:
            frame: 图像帧
            
        Returns:
            是否成功
        """
        if frame.shape[1::-1] != self.size:
            # 调整帧大小以匹配输出大小
            frame = cv2.resize(frame, self.size)
        
        self.writer.write(frame)
        self.frame_count += 1
        return True
    
    def release(self) -> None:
        """释放写入器资源"""
        if self.writer.isOpened():
            self.writer.release()
            logger.info(f"视频写入完成: {self.output_path}, 总帧数: {self.frame_count}")

def extract_frames(video_path: str, output_dir: str, 
                 max_frames: int | None = None) -> Generator[tuple[str, np.ndarray[Any, Any]], None, None]:
    """
    提取视频帧
    
    Args:
        video_path: 视频路径
        output_dir: 输出目录
        max_frames: 最大提取帧数
        
    Yields:
        (图像路径, 图像帧)
    """
    cap = VideoCapture(video_path)
    
    if not cap.is_opened():
        logger.error(f"无法打开视频: {video_path}")
        return
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    frame_count = 0
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # 如果设置了最大帧数，达到后停止
            if max_frames and frame_count > max_frames:
                break
            
            # 每隔一定帧数保存一帧（例如每10帧保存一帧）
            if frame_count % 10 == 0:
                frame_filename = f"frame_{frame_count:06d}.jpg"
                frame_path = output_path / frame_filename
                
                cv2.imwrite(str(frame_path), frame)
                yield str(frame_path), frame
        
    finally:
        cap.release()
    
    logger.info(f"提取完成，总帧数: {frame_count}")

def create_video_from_frames(frame_dir: str, output_path: str, 
                           fps: float = 30.0) -> bool:
    """
    从图像帧创建视频
    
    Args:
        frame_dir: 图像帧目录
        output_path: 输出视频路径
        fps: 帧率
        
    Returns:
        是否成功
    """
    # 获取所有图像文件
    frame_dir_path = Path(frame_dir)
    frame_files = sorted(frame_dir_path.glob("*.jpg"))
    
    if not frame_files:
        logger.error(f"目录中没有找到图像文件: {frame_dir}")
        return False
    
    # 读取第一帧获取大小
    first_frame = cv2.imread(str(frame_files[0]))
    if first_frame is None:
        logger.error(f"无法读取图像: {frame_files[0]}")
        return False
    
    height, width = first_frame.shape[:2]
    size = (width, height)
    
    # 创建视频写入器
    writer = VideoWriter(output_path, fps, size)
    
    try:
        # 写入所有帧
        for frame_file in frame_files:
            frame = cv2.imread(str(frame_file))
            if frame is not None:
                writer.write(frame)
            else:
                logger.warning(f"无法读取图像: {frame_file}")
        
        return True
    finally:
        writer.release()

def resize_video(input_path: str, output_path: str, 
               target_size: tuple[int, int]) -> bool:
    """
    调整视频大小
    
    Args:
        input_path: 输入视频路径
        output_path: 输出视频路径
        target_size: 目标大小 (width, height)
        
    Returns:
        是否成功
    """
    cap = VideoCapture(input_path)
    
    if not cap.is_opened():
        logger.error(f"无法打开视频: {input_path}")
        return False
    
    writer = VideoWriter(output_path, cap.fps, target_size)
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # 调整帧大小
            resized_frame = cv2.resize(frame, target_size)
            writer.write(resized_frame)
        
        return True
    finally:
        cap.release()
        writer.release()

def get_video_info(video_path: str) -> dict[str, Any]:
    """
    获取视频信息
    
    Args:
        video_path: 视频路径
        
    Returns:
        视频信息字典
    """
    cap = VideoCapture(video_path)
    
    if not cap.is_opened():
        logger.error(f"无法打开视频: {video_path}")
        return {}
    
    try:
        info = {
            "path": video_path,
            "fps": cap.fps,
            "width": cap.width,
            "height": cap.height,
            "total_frames": cap.total_frames,
            "duration": cap.total_frames / cap.fps if cap.fps > 0 else 0
        }
        
        return info
    finally:
        cap.release()


def main():
    """主函数 - 视频工具测试"""
    import argparse
    import sys
    from pathlib import Path
    import cv2
    import numpy as np
    
    # 添加项目根目录到Python路径
    project_root = Path(__file__).resolve().parent.parent.parent
    sys.path.insert(0, str(project_root))
    
    parser = argparse.ArgumentParser(description='视频工具测试')
    parser.add_argument('--video', type=str, help='测试视频路径')
    parser.add_argument('--info', action='store_true', help='显示视频信息')
    parser.add_argument('--extract-frames', type=str, help='提取帧到指定目录')
    parser.add_argument('--interval', type=int, default=1, help='提取帧间隔')
    parser.add_argument('--max-frames', type=int, help='最大提取帧数')
    
    args = parser.parse_args()
    
    if args.video:
        video_info = get_video_info(args.video)
        
        if args.info:
            print("视频信息:")
            print(f"路径: {video_info.get('path', 'Unknown')}")
            print(f"帧率: {video_info.get('fps', 'Unknown'):.2f}")
            print(f"分辨率: {video_info.get('width', 0)}x{video_info.get('height', 0)}")
            print(f"总帧数: {video_info.get('total_frames', 0)}")
            print(f"时长: {video_info.get('duration', 0):.2f}秒")
        
        if args.extract_frames:
            print(f"提取帧到目录: {args.extract_frames}")
            frames = list(extract_frames(args.video, args.extract_frames, 
                               args.max_frames))
            print(f"成功提取 {len(frames)} 帧")
            for i, frame_path in enumerate(frames):
                print(f"  帧 {i+1}: {frame_path}")
    else:
        print("视频工具已创建")
        print("使用 --video 指定视频文件")
        print("使用 --info 显示视频信息")
        print("使用 --extract-frames <dir> 提取帧")
        print("使用 --interval <n> 设置提取间隔")
        print("使用 --max-frames <n> 设置最大提取帧数")


if __name__ == '__main__':
    main()