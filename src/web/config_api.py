#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
配置管理API - 提供Web界面配置管理功能
Config Management API - Provides Web interface configuration management
"""

import sys
import json
from pathlib import Path
from flask import Blueprint, request, jsonify
from typing import Any, Dict

# 项目根目录
project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

from src.utils.config_manager import get_config_manager

bp = Blueprint('config_api', __name__)

def get_config_manager_instance():
    """获取配置管理器实例"""
    return get_config_manager()

@bp.route('/config', methods=['GET'])
def get_config():
    """获取当前配置"""
    try:
        manager = get_config_manager_instance()
        
        # 返回完整的配置信息
        config_data = {
            'detection': {
                'model_path': manager.get('model.detection.model_path'),
                'confidence_threshold': manager.get('model.detection.confidence_threshold'),
                'nms_threshold': manager.get('model.detection.nms_threshold', 0.4)
            },
            'behavior': {
                'model_path': manager.get('model.behavior.model_path'),
                'confidence_threshold': manager.get('model.behavior.confidence_threshold')
            },
            'tracking': {
                'max_disappeared': manager.get('model.tracking.max_disappeared', 30),
                'max_distance': manager.get('model.tracking.max_distance', 50)
            },
            'app': {
                'api': {
                    'host': manager.get('app.api.host', '0.0.0.0'),
                    'port': manager.get('app.api.port', 8000)
                },
                'gui': {
                    'fps': manager.get('app.gui.fps', 30),
                    'window_size': manager.get('app.gui.window_size', [1280, 720])
                }
            }
        }
        
        return jsonify({
            'success': True,
            'config': config_data
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'获取配置失败: {str(e)}'
        }), 500

@bp.route('/config', methods=['POST'])
def update_config():
    """更新配置"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({
                'success': False,
                'error': '请求数据为空'
            }), 400
        
        manager = get_config_manager_instance()
        
        # 构建更新数据
        updates = {}
        
        # 检测配置
        if 'detection' in data:
            detection = data['detection']
            if 'confidence_threshold' in detection:
                updates['model.detection.confidence_threshold'] = float(detection['confidence_threshold'])
            if 'nms_threshold' in detection:
                updates['model.detection.nms_threshold'] = float(detection['nms_threshold'])
        
        # 行为分析配置
        if 'behavior' in data:
            behavior = data['behavior']
            if 'confidence_threshold' in behavior:
                updates['model.behavior.confidence_threshold'] = float(behavior['confidence_threshold'])
        
        # 跟踪配置
        if 'tracking' in data:
            tracking = data['tracking']
            if 'max_disappeared' in tracking:
                updates['model.tracking.max_disappeared'] = int(tracking['max_disappeared'])
            if 'max_distance' in tracking:
                updates['model.tracking.max_distance'] = int(tracking['max_distance'])
        
        # 应用配置
        if 'app' in data:
            app_config = data['app']
            if 'gui' in app_config:
                gui = app_config['gui']
                if 'fps' in gui:
                    updates['app.gui.fps'] = int(gui['fps'])
                if 'window_size' in gui:
                    updates['app.gui.window_size'] = gui['window_size']
        
        # 转换为嵌套结构
        nested_updates = {}
        for key_path, value in updates.items():
            keys = key_path.split('.')
            current = nested_updates
            for key in keys[:-1]:
                if key not in current:
                    current[key] = {}
                current = current[key]
            current[keys[-1]] = value
        
        # 更新配置
        success = manager.update_config(nested_updates)
        
        if success:
            return jsonify({
                'success': True,
                'message': '配置更新成功',
                'updates': updates
            })
        else:
            return jsonify({
                'success': False,
                'error': '配置更新失败'
            }), 500
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'更新配置失败: {str(e)}'
        }), 500

@bp.route('/config/reset', methods=['POST'])
def reset_config():
    """重置为默认配置"""
    try:
        manager = get_config_manager_instance()
        
        # 重新创建默认配置
        manager._create_default_config()
        
        return jsonify({
            'success': True,
            'message': '配置已重置为默认值'
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'重置配置失败: {str(e)}'
        }), 500

@bp.route('/config/available-models', methods=['GET'])
def get_available_models():
    """获取可用的模型文件列表"""
    try:
        manager = get_config_manager_instance()
        
        # 扫描可用模型
        manager._scan_available_models()
        
        return jsonify({
            'success': True,
            'models': manager._available_models
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'获取模型列表失败: {str(e)}'
        }), 500

@bp.route('/config/validate', methods=['POST'])
def validate_config():
    """验证配置有效性"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({
                'success': False,
                'error': '请求数据为空'
            }), 400
        
        manager = get_config_manager_instance()
        
        # 构建临时配置进行验证
        temp_config = manager._config.copy()
        
        # 应用更新到临时配置
        if 'detection' in data:
            detection = data['detection']
            if 'confidence_threshold' in detection:
                temp_config['model']['detection']['confidence_threshold'] = float(detection['confidence_threshold'])
        
        if 'behavior' in data:
            behavior = data['behavior']
            if 'confidence_threshold' in behavior:
                temp_config['model']['behavior']['confidence_threshold'] = float(behavior['confidence_threshold'])
        
        # 验证配置
        is_valid = manager._validate_config(temp_config)
        
        # 验证模型文件
        models_valid = manager._validate_model_paths(temp_config)
        
        return jsonify({
            'success': True,
            'config_valid': is_valid,
            'models_valid': models_valid,
            'valid': is_valid and models_valid
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'配置验证失败: {str(e)}'
        }), 500

def init_config_api(app):
    """初始化配置API"""
    app.register_blueprint(bp, url_prefix='/api')
    return bp