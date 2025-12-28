#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
日志管理模块
Logger Management Module
"""

# pyright配置指令
# pyright: reportMissingImports=false
# pyright: reportExplicitAny=false
# pyright: reportUnknownMemberType=false

import logging
import sys
import os
from pathlib import Path
from datetime import datetime
from typing import Optional

def setup_logger(name: str | None = None, level: int = logging.INFO, 
                log_file: str | None = None, console: bool = True) -> logging.Logger:
    """
    设置日志记录器
    
    Args:
        name: 日志记录器名称
        level: 日志级别
        log_file: 日志文件路径
        console: 是否输出到控制台
        
    Returns:
        日志记录器
    """
    # 创建日志目录
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    
    # 设置日志记录器
    logger_name = name if name else __name__
    logger = logging.getLogger(logger_name)
    logger.setLevel(level)
    
    # 清除现有处理器
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
    
    # 设置日志格式
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # 控制台输出
    if console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
    
    # 文件输出
    if not log_file:
        log_file = f"{datetime.now().strftime('%Y%m%d')}.log"
    
    log_path = log_dir / log_file
    file_handler = logging.FileHandler(log_path, encoding='utf-8')
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    return logger

# 创建全局日志记录器
global_logger = setup_logger('animal_recognition')


def main():
    """主函数 - 日志系统测试"""
    import argparse
    import sys
    from pathlib import Path
    
    # 添加项目根目录到Python路径
    project_root = Path(__file__).resolve().parent.parent.parent
    sys.path.insert(0, str(project_root))
    
    parser = argparse.ArgumentParser(description='日志系统测试')
    parser.add_argument('--name', type=str, default='test_logger', help='日志记录器名称')
    parser.add_argument('--level', type=str, default='INFO', 
                       choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'], help='日志级别')
    parser.add_argument('--message', type=str, help='测试消息')
    parser.add_argument('--log-file', type=str, help='日志文件路径')
    parser.add_argument('--console', action='store_true', help='同时输出到控制台')
    
    args = parser.parse_args()
    
    # 创建日志记录器
    logger = setup_logger(args.name, args.level, args.log_file, args.console)
    
    if args.message:
        print(f"写入测试日志: {args.message}")
        logger.info(args.message)
        logger.warning("这是一个警告消息")
        logger.error("这是一个错误消息")
        print("日志写入完成")
    else:
        print("日志系统已创建")
        print(f"日志记录器名称: {args.name}")
        print(f"日志级别: {args.level}")
        print(f"日志文件: {args.log_file or '自动生成'}")
        print(f"控制台输出: {args.console}")
        print("使用 --message 写入测试日志")


if __name__ == '__main__':
    main()