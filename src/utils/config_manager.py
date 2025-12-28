#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
智能配置管理器 - 支持热重载和自动验证
Smart Config Manager - Supports hot reload and automatic validation
"""

import os
import yaml
import time
import hashlib
import threading
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Callable, List

logger = logging.getLogger(__name__)

class SmartConfigManager:
    """智能配置管理器类"""
    
    def __init__(self, config_path: str = "config.yaml", project_root: str = "."):
        """
        初始化智能配置管理器
        
        Args:
            config_path: 配置文件路径
            project_root: 项目根目录
        """
        self.project_root = Path(project_root)
        self.config_path = self.project_root / config_path
        self._config: Dict[str, Any] = {}
        self._last_modified = 0
        self._config_hash = ""
        self._callbacks: List[Callable[[Dict[str, Any], Dict[str, Any]], None]] = []
        self._monitor_thread: Optional[threading.Thread] = None
        self._stop_monitoring = False
        
        # 立即加载并验证配置
        self._load_and_validate_config()
    
    def _load_and_validate_config(self) -> bool:
        """加载并验证配置文件"""
        try:
            # 检查配置文件是否存在
            if not self.config_path.exists():
                logger.warning(f"配置文件不存在，创建默认配置: {self.config_path}")
                self._create_default_config()
                return True
            
            # 检查文件是否被修改
            current_mtime = self.config_path.stat().st_mtime
            if current_mtime == self._last_modified:
                return True
            
            # 计算文件哈希
            with open(self.config_path, 'rb') as f:
                content = f.read()
            current_hash = hashlib.md5(content).hexdigest()
            
            if current_hash == self._config_hash:
                self._last_modified = current_mtime
                return True
            
            # 加载新配置
            with open(self.config_path, 'r', encoding='utf-8') as f:
                new_config = yaml.safe_load(f) or {}
            
            # 验证配置格式
            if not self._validate_config(new_config):
                logger.error("配置文件格式验证失败，使用默认配置")
                self._create_default_config()
                return False
            
            # 验证模型文件是否存在
            if not self._validate_model_paths(new_config):
                logger.warning("部分模型文件不存在，请检查配置文件")
                return False
            
            # 更新配置
            old_config = self._config.copy()
            self._config = new_config
            self._last_modified = current_mtime
            self._config_hash = current_hash
            
            logger.info(f"配置文件已重新加载并验证: {self.config_path}")
            
            # 触发回调
            self._trigger_callbacks(old_config, new_config)
            
            return True
            
        except Exception as e:
            logger.error(f"加载配置文件失败: {e}")
            self._create_default_config()
            return False
    
    def _validate_config(self, config: Dict[str, Any]) -> bool:
        """验证配置格式"""
        try:
            # 检查必需字段
            required_sections = ['model']
            for section in required_sections:
                if section not in config:
                    logger.error(f"缺少必需配置段: {section}")
                    return False
            
            # 验证模型配置
            model_config = config.get('model', {})
            for model_type in ['detection', 'behavior']:
                if model_type in model_config:
                    model_conf = model_config[model_type]
                    if 'model_path' not in model_conf:
                        logger.error(f"{model_type}配置缺少model_path")
                        return False
                    if 'confidence_threshold' not in model_conf:
                        logger.warning(f"{model_type}配置缺少confidence_threshold，使用默认值")
            
            return True
        except Exception as e:
            logger.error(f"配置验证失败: {e}")
            return False
    
    def _validate_model_paths(self, config: Dict[str, Any]) -> bool:
        """验证模型文件路径是否存在"""
        try:
            model_config = config.get('model', {})
            all_valid = True
            
            for model_type, model_conf in model_config.items():
                if isinstance(model_conf, dict) and 'model_path' in model_conf:
                    model_path = model_conf['model_path']
                    full_path = self.project_root / model_path
                    
                    if not full_path.exists():
                        logger.error(f"模型文件不存在: {full_path}")
                        all_valid = False
                    else:
                        logger.info(f"模型文件验证通过: {full_path}")
            
            return all_valid
        except Exception as e:
            logger.error(f"模型路径验证失败: {e}")
            return False
    
    def _create_default_config(self) -> None:
        """创建默认配置"""
        try:
            # 读取现有的配置文件（如果存在）
            if self.config_path.exists():
                with open(self.config_path, 'r', encoding='utf-8') as f:
                    existing_config = yaml.safe_load(f) or {}
            else:
                existing_config = {}
            
            # 使用配置文件中的值，如果没有则使用默认值
            default_config = {
                "model": {
                    "detection": {
                        "model_path": existing_config.get('model', {}).get('detection', {}).get('model_path', "./yolo11n.pt"),
                        "confidence_threshold": existing_config.get('model', {}).get('detection', {}).get('confidence_threshold', 0.2),
                        "nms_threshold": existing_config.get('model', {}).get('detection', {}).get('nms_threshold', 0.4)
                    },
                    "behavior": {
                        "model_path": existing_config.get('model', {}).get('behavior', {}).get('model_path', "./best.pt"),
                        "confidence_threshold": existing_config.get('model', {}).get('behavior', {}).get('confidence_threshold', 0.4)
                    },
                    "tracking": {
                        "max_disappeared": existing_config.get('model', {}).get('tracking', {}).get('max_disappeared', 30),
                        "max_distance": existing_config.get('model', {}).get('tracking', {}).get('max_distance', 50)
                    }
                },
                "app": {
                    "api": {
                        "host": existing_config.get('app', {}).get('api', {}).get('host', "0.0.0.0"),
                        "port": existing_config.get('app', {}).get('api', {}).get('port', 8000)
                    },
                    "gui": {
                        "fps": existing_config.get('app', {}).get('gui', {}).get('fps', 30),
                        "window_size": existing_config.get('app', {}).get('gui', {}).get('window_size', [1280, 720])
                    }
                }
            }
            
            # 合并animal_classes和behavior_classes（如果存在）
            if 'animal_classes' in existing_config:
                default_config['animal_classes'] = existing_config['animal_classes']
            
            if 'behavior_classes' in existing_config:
                default_config['behavior_classes'] = existing_config['behavior_classes']
            
            # 保存默认配置
            with open(self.config_path, 'w', encoding='utf-8') as f:
                yaml.dump(default_config, f, default_flow_style=False, allow_unicode=True, indent=2)
            
            self._config = default_config
            logger.info(f"已创建默认配置文件: {self.config_path}")
            
        except Exception as e:
            logger.error(f"创建默认配置失败: {e}")
            # 使用硬编码的默认值
            self._config = {
                "model": {
                    "detection": {
                        "model_path": "./yolo11n.pt",
                        "confidence_threshold": 0.2
                    },
                    "behavior": {
                        "model_path": "./best.pt", 
                        "confidence_threshold": 0.4
                    }
                }
            }
    
    def get(self, key_path: str, default: Any = None) -> Any:
        """获取配置值"""
        keys = key_path.split('.')
        current = self._config
        
        for key in keys:
            if isinstance(current, dict) and key in current:
                current = current[key]
            else:
                return default
        
        return current
    
    def get_detection_config(self) -> Dict[str, Any]:
        """获取检测配置"""
        detection_config = self.get('model.detection', {})
        return {
            'model_path': str(self.project_root / detection_config.get('model_path', 'models/yolo11n.pt')),
            'confidence_threshold': detection_config.get('confidence_threshold', 0.01),
            'nms_threshold': detection_config.get('nms_threshold', 0.4)
        }
    
    def get_behavior_config(self) -> Dict[str, Any]:
        """获取行为分析配置"""
        behavior_config = self.get('model.behavior', {})
        return {
            'model_path': str(self.project_root / behavior_config.get('model_path', 'models/best.pt')),
            'confidence_threshold': behavior_config.get('confidence_threshold', 0.4)
        }
    
    def update_config(self, updates: Dict[str, Any]) -> bool:
        """更新配置"""
        try:
            # 深度合并配置
            self._deep_merge(self._config, updates)
            
            # 保存到文件
            with open(self.config_path, 'w', encoding='utf-8') as f:
                yaml.dump(self._config, f, default_flow_style=False, allow_unicode=True, indent=2)
            
            logger.info("配置已更新并保存")
            return True
            
        except Exception as e:
            logger.error(f"更新配置失败: {e}")
            return False
    
    def _deep_merge(self, target: Dict[str, Any], source: Dict[str, Any]) -> None:
        """深度合并字典"""
        for key, value in source.items():
            if (key in target and isinstance(target[key], dict) and 
                isinstance(value, dict)):
                self._deep_merge(target[key], value)
            else:
                target[key] = value
    
    def register_callback(self, callback: Callable[[Dict[str, Any], Dict[str, Any]], None]) -> None:
        """注册配置变化回调"""
        if callable(callback):
            self._callbacks.append(callback)
    
    def _trigger_callbacks(self, old_config: Dict[str, Any], new_config: Dict[str, Any]) -> None:
        """触发配置变化回调"""
        for callback in self._callbacks:
            try:
                callback(old_config, new_config)
            except Exception as e:
                logger.error(f"配置回调执行失败: {e}")
    
    def start_monitoring(self, interval: int = 5) -> None:
        """启动配置文件监控"""
        if self._monitor_thread and self._monitor_thread.is_alive():
            logger.warning("配置监控已启动")
            return
        
        self._stop_monitoring = False
        
        def monitor():
            while not self._stop_monitoring:
                try:
                    self._load_and_validate_config()
                    time.sleep(interval)
                except Exception as e:
                    logger.error(f"配置监控错误: {e}")
                    time.sleep(interval)
        
        self._monitor_thread = threading.Thread(target=monitor, daemon=True)
        self._monitor_thread.start()
        logger.info(f"配置文件监控已启动，检查间隔: {interval}秒")
    
    def stop_monitoring(self) -> None:
        """停止配置文件监控"""
        self._stop_monitoring = True
        if self._monitor_thread:
            self._monitor_thread.join(timeout=5)
        logger.info("配置文件监控已停止")


# 全局配置管理器实例
_global_config_manager: Optional[SmartConfigManager] = None

def get_config_manager(config_path: str = "config.yaml") -> SmartConfigManager:
    """获取全局配置管理器实例"""
    global _global_config_manager
    
    if _global_config_manager is None:
        project_root = Path(__file__).resolve().parent.parent.parent
        _global_config_manager = SmartConfigManager(config_path, str(project_root))
        # 自动启动监控
        _global_config_manager.start_monitoring()
    
    return _global_config_manager


def main():
    """测试配置管理器"""
    manager = get_config_manager()
    
    print("智能配置管理器测试:")
    print(f"检测配置: {manager.get_detection_config()}")
    print(f"行为配置: {manager.get_behavior_config()}")
    
    # 测试配置更新
    updates = {
        "model": {
            "detection": {
                "confidence_threshold": 0.05
            }
        }
    }
    
    if manager.update_config(updates):
        print("配置更新成功")
        print(f"新的检测置信度: {manager.get_detection_config()['confidence_threshold']}")


if __name__ == "__main__":
    main()