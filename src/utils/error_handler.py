#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
全局错误处理器和日志记录器
Global Error Handler and Logger
"""

# pyright配置指令
# pyright: reportMissingImports=false
# pyright: reportExplicitAny=false
# pyright: reportUnknownParameterType=false
# pyright: reportMissingParameterType=false

import logging
import traceback
import sys
from pathlib import Path
from datetime import datetime
from typing import Any, Callable, TypeVar, cast
from functools import wraps

# 类型变量定义
F = TypeVar('F', bound=Callable[..., Any])

class CustomLogger:
    """自定义日志记录器"""
    
    def __init__(self, name: str, log_dir: Path | None = None):
        """
        初始化日志记录器
        
        Args:
            name: 日志记录器名称
            log_dir: 日志目录，默认为项目根目录下的logs文件夹
        """
        self.name: str = name
        self.logger: logging.Logger = logging.getLogger(name)
        
        # 设置日志目录
        if log_dir is None:
            project_root = Path(__file__).resolve().parent.parent.parent
            log_dir = project_root / 'logs'
        
        log_dir.mkdir(exist_ok=True)
        
        # 设置日志级别
        self.logger.setLevel(logging.INFO)
        
        # 清除现有处理器
        self.logger.handlers.clear()
        
        # 创建文件处理器
        log_file = log_dir / f'{name}.log'
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.INFO)
        
        # 创建控制台处理器
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO)
        
        # 创建错误文件处理器
        error_log_file = log_dir / f'{name}_errors.log'
        error_file_handler = logging.FileHandler(error_log_file)
        error_file_handler.setLevel(logging.ERROR)
        
        # 设置日志格式
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)
        error_file_handler.setFormatter(formatter)
        
        # 添加处理器
        self.logger.addHandler(file_handler)
        self.logger.addHandler(console_handler)
        self.logger.addHandler(error_file_handler)
    
    def info(self, message: str, **kwargs: Any) -> None:
        """记录信息日志"""
        self.logger.info(message, extra=kwargs)
    
    def warning(self, message: str, **kwargs: Any) -> None:
        """记录警告日志"""
        self.logger.warning(message, extra=kwargs)
    
    def error(self, message: str, exc_info: bool = True, **kwargs: Any) -> None:
        """记录错误日志"""
        if exc_info:
            self.logger.error(message, exc_info=True, extra=kwargs)
        else:
            self.logger.error(message, extra=kwargs)
    
    def debug(self, message: str, **kwargs: Any) -> None:
        """记录调试日志"""
        self.logger.debug(message, extra=kwargs)
    
    def critical(self, message: str, **kwargs: object) -> None:
        """记录严重错误日志"""
        self.logger.critical(message, extra=kwargs)

def get_logger(name: str) -> CustomLogger:
    """
    获取自定义日志记录器
    
    Args:
        name: 日志记录器名称
        
    Returns:
        CustomLogger实例
    """
    return CustomLogger(name)

class ErrorHandler:
    """全局错误处理器"""
    
    @staticmethod
    def handle_exception(error_message: str = "函数执行失败") -> Callable[[F], F]:
        """
        装饰器：自动处理函数异常
        
        Args:
            error_message: 自定义错误消息
            
        Returns:
            装饰器函数
        """
        def decorator(func: F) -> F:
            @wraps(func)
            def wrapper(*args: object, **kwargs: object) -> object:
                logger = get_logger(func.__module__)
                
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    logger.error(
                        f"{error_message}: {func.__name__} - {str(e)}",
                        exc_info=True
                    )
                    
                    # 创建错误响应
                    error_response = {
                        "success": False,
                        "error": f"{error_message}: {str(e)}",
                        "error_type": type(e).__name__,
                        "timestamp": datetime.now().isoformat()
                    }
                    
                    # 在开发环境中添加详细错误信息
                    if sys.flags.debug:
                        error_response["traceback"] = traceback.format_exc()
                    
                    # 根据原函数的返回类型返回合适的类型
                    return error_response
            
            return cast(F, wrapper)
        return decorator
    
    @staticmethod
    def log_function_call(func: F) -> F:
        """
        装饰器：记录函数调用
        
        Args:
            func: 要包装的函数
            
        Returns:
            包装后的函数
        """
        @wraps(func)
        def wrapper(*args: object, **kwargs: object) -> object:
            logger = get_logger(func.__module__)
            func_name = f"{func.__module__}.{func.__name__}"
            
            # 记录函数调用
            logger.debug(f"调用函数: {func_name}")
            
            try:
                result = func(*args, **kwargs)
                logger.debug(f"函数 {func_name} 执行成功")
                return result
            except Exception as e:
                logger.error(f"函数 {func_name} 执行失败: {str(e)}")
                raise
        
        return cast(F, wrapper)
    
    @staticmethod
    def validate_input(validation_func: Callable[..., bool], error_message: str = "输入验证失败") -> Callable[[F], F]:
        """
        装饰器：验证输入参数
        
        Args:
            validation_func: 验证函数，接收函数参数，返回布尔值
            error_message: 验证失败时的错误消息
            
        Returns:
            装饰器
        """
        def decorator(func: F) -> F:
            @wraps(func)
            def wrapper(*args: object, **kwargs: object) -> object:
                if not validation_func(*args, **kwargs):
                    raise ValueError(error_message)
                return func(*args, **kwargs)
            return cast(F, wrapper)
        return decorator

# 创建全局日志记录器实例
system_logger = get_logger('system')
api_logger = get_logger('api')
download_logger = get_logger('download')


def main():
    """主函数 - 错误处理器测试"""
    import argparse
    import sys
    from pathlib import Path
    
    # 添加项目根目录到Python路径
    project_root = Path(__file__).resolve().parent.parent.parent
    sys.path.insert(0, str(project_root))
    
    parser = argparse.ArgumentParser(description='错误处理器测试')
    parser.add_argument('--test-logging', action='store_true', help='测试日志记录')
    parser.add_argument('--test-decorators', action='store_true', help='测试装饰器')
    parser.add_argument('--log-level', type=str, default='INFO', 
                       choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'], help='日志级别')
    
    args = parser.parse_args()
    
    # 设置日志级别
    import logging
    log_level = getattr(logging, args.log_level)
    logging.basicConfig(level=log_level)
    
    if args.test_logging:
        print("测试日志记录...")
        
        # 测试不同级别的日志
        debug_logger = get_logger('debug_test')
        info_logger = get_logger('info_test')
        warning_logger = get_logger('warning_test')
        error_logger = get_logger('error_test')
        
        debug_logger.debug("这是调试信息")
        info_logger.info("这是信息")
        warning_logger.warning("这是警告")
        error_logger.error("这是错误")
        
        print("日志记录测试完成")
    
    if args.test_decorators:
        print("测试装饰器...")
        
        @ErrorHandler.handle_exception("函数执行失败")
        def test_function():
            print("执行可能失败的函数...")
            # 模拟一个异常
            raise ValueError("这是一个测试异常")
        
        @ErrorHandler.validate_input(lambda x: x > 0, "参数必须大于0")
        def test_validation(x):
            print(f"验证参数: {x}")
            return x * 2
        
        # 测试异常处理
        try:
            test_function()
        except Exception as e:
            print(f"捕获异常: {e}")
        
        # 测试参数验证
        try:
            result = test_validation(5)
            print(f"验证成功，结果: {result}")
            
            test_validation(-1)  # 这会失败
        except ValueError as e:
            print(f"验证失败: {e}")
        
        print("装饰器测试完成")
    
    if not any([args.test_logging, args.test_decorators]):
        print("错误处理器已创建")
        print("使用 --test-logging 测试日志记录")
        print("使用 --test-decorators 测试装饰器")
        print("使用 --log-level 设置日志级别")


if __name__ == '__main__':
    main()
recognition_logger = get_logger('recognition')