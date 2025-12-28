"""
类型声明文件，用于Pyright类型检查
Type declaration file for Pyright type checking
"""

# pyright: reportMissingImports=false
from typing import Any, Union

# 声明外部模块的类型
class MockModule:
    """模拟模块类型"""
    def __init__(self):
        self._attributes: dict[str, object] = {}
    
    def __getattr__(self, name: str) -> object | None:
        """获取属性"""
        if name in self._attributes:
            return self._attributes[name]
        return None
    
    def __setattr__(self, name: str, value: object) -> None:
        """设置属性"""
        if name.startswith('_'):
            super().__setattr__(name, value)
        else:
            if not hasattr(self, '_attributes'):
                super().__setattr__('_attributes', {})
            self._attributes[name] = value
    
    def __call__(self, *args: object, **kwargs: object) -> object:
        """让 MockModule 可调用"""
        return self
    
    def __getitem__(self, key: object) -> object:
        """让 MockModule 支持索引访问"""
        return self
    
    def __len__(self) -> int:
        """让 MockModule 支持 len()"""
        return 0
    
    def to(self, device: str | int) -> 'MockModule':
        """模拟设备转移"""
        return self

# 简化的类型别名，避免循环依赖
import_success = False
_yolo_instance = None

# 使用更明确的导入处理方式
try:
    # 如果模块可用，导入真实模块
    import torch  # type: ignore
    from ultralytics import YOLO as _YOLO  # type: ignore
    _yolo_instance = _YOLO
    import_success = True
except (ImportError, ModuleNotFoundError):
    # 如果模块不可用，使用模拟模块
    torch = MockModule()  # type: ignore
    from .yolo_stubs import YOLO as _YOLO  # type: ignore
    _yolo_instance = _YOLO
    import_success = False

# 导出为全局常量（只定义一次）
TORCH_AVAILABLE = import_success
YOLO_AVAILABLE = import_success
YOLO = _yolo_instance

# 为模型管理器提供的类型
DetectionModel: type = object
ClassificationModel: type[dict[str, object]] = dict
ModelInfo: type[dict[str, object]] = dict

__all__ = [
    'torch',
    'YOLO',
    'DetectionModel', 
    'ClassificationModel',
    'ModelInfo'
]