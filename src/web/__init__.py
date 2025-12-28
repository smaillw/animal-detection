#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
应用工厂模式实现
Application Factory Implementation
"""

# pyright配置指令
# pyright: reportMissingImports=false
# pyright: reportExplicitAny=false
# pyright: reportUnknownMemberType=false
# pyright: reportUnknownParameterType=false
# pyright: reportUnusedImport=false

import os
import logging
from pathlib import Path
from flask import Flask, send_from_directory
import tempfile
import sys
from typing import Any

# 项目根目录
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

def create_app(config_name: str = 'default') -> Flask:
    """创建Flask应用实例"""
    # 获取当前文件的目录，用于设置模板和静态文件路径
    current_dir = os.path.dirname(os.path.abspath(__file__))
    template_dir = os.path.join(current_dir, 'templates')
    static_dir = os.path.join(current_dir, '..', '..', 'static')
    
    app = Flask(__name__, template_folder=template_dir, static_folder=static_dir)
    
    # 配置应用
    configure_app(app, config_name)
    
    # 注册蓝图
    register_blueprints(app)
    
    # 注册错误处理器
    register_error_handlers(app)
    
    # 初始化应用组件
    init_app_components(app)
    
    return app

def configure_app(app: Flask, config_name: str = 'default') -> None:
    """配置应用"""
    # 加载配置
    from src.utils.config_manager import get_config_manager
    config_manager = get_config_manager()
    # 使用get方法获取配置，或者直接使用配置管理器的_config属性
    app.config.update(config_manager._config)
    
    # 上传文件夹
    UPLOAD_FOLDER = tempfile.mkdtemp()
    app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
    app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 最大上传50MB
    app.config['DEBUG'] = True  # 启用调试模式
    app.config['PROVIDE_AUTOMATIC_OPTIONS'] = True  # 启用自动OPTIONS方法
    
    # 确保static目录存在
    static_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'static')
    if not os.path.exists(static_dir):
        os.makedirs(static_dir)
    
    # 设置日志
    logging.basicConfig(level=logging.DEBUG)
    app.logger.info(f"应用 {app.name} 已创建")

def register_blueprints(app: Flask) -> None:
    """注册蓝图"""
    from .main import bp as main_blueprint
    app.register_blueprint(main_blueprint)
    
    # 使用简化的API蓝图
    from .api_simple import bp as api_blueprint
    app.register_blueprint(api_blueprint, url_prefix='/api')
    
    # 注册配置管理API
    from .config_api import bp as config_blueprint
    app.register_blueprint(config_blueprint, url_prefix='/api')

def register_error_handlers(app: Flask) -> None:
    """注册错误处理器"""
    from werkzeug.exceptions import BadRequest, Unauthorized, Forbidden, NotFound, InternalServerError
    
    @app.errorhandler(400)
    def bad_request(error: BadRequest) -> tuple[dict[str, Any], int]:
        app.logger.warning(f"错误的请求: {error}")
        return {"success": False, "error": "请求参数错误", "details": str(error)}, 400
    
    @app.errorhandler(401)
    def unauthorized(error: Unauthorized) -> tuple[dict[str, Any], int]:
        app.logger.warning(f"未授权访问: {error}")
        return {"success": False, "error": "未授权访问"}, 401
    
    @app.errorhandler(403)
    def forbidden(error: Forbidden) -> tuple[dict[str, Any], int]:
        app.logger.warning(f"禁止访问: {error}")
        return {"success": False, "error": "禁止访问"}, 403
    
    @app.errorhandler(404)
    def not_found_error(error: NotFound) -> tuple[dict[str, Any], int]:
        app.logger.warning(f"页面未找到: {error}")
        return {"success": False, "error": "页面未找到"}, 404
    
    @app.errorhandler(500)
    def internal_error(error: InternalServerError) -> tuple[dict[str, Any], int]:
        app.logger.error(f"服务器内部错误: {error}")
        return {"success": False, "error": "服务器内部错误"}, 500
    
    @app.errorhandler(Exception)
    def handle_exception(error: Exception) -> tuple[dict[str, Any], int]:
        app.logger.error(f"未处理的异常: {error}", exc_info=True)
        return {"success": False, "error": "服务器发生未知错误"}, 500

def init_app_components(app: Flask) -> None:
    """初始化应用组件"""
    # 安全地设置全局变量
    setattr(app, 'detector', None)
    setattr(app, 'tracker', None)
    setattr(app, 'behavior_analyzer', None)
    
    # 不再需要模型下载器，直接使用现有模型
    app.logger.info("应用组件初始化完成 - 使用现有模型")
    
    # 静态文件路由 - 修复路径问题
    @app.route('/static/<path:filename>')
    def static_files(filename: str) -> Any:
        # 使用项目根目录下的static目录
        static_dir = os.path.join(project_root, 'static')
        return send_from_directory(static_dir, filename)
    
    # 文件下载路由
    @app.route('/download/<filename>')
    def download_file(filename: str) -> Any:
        try:
            import tempfile
            temp_dir = tempfile.gettempdir()
            return send_from_directory(temp_dir, filename, as_attachment=True)
        except Exception as e:
            app.logger.error(f"文件下载错误: {str(e)}")
            return {"success": False, "error": f'文件下载失败: {str(e)}'}, 404
    
    # 确保静态目录存在
    static_dir = os.path.join(project_root, 'static')
    if not os.path.exists(static_dir):
        os.makedirs(static_dir)
        app.logger.warning(f"创建静态目录: {static_dir}")
    
    # 确保images子目录存在
    images_dir = os.path.join(static_dir, 'images')
    if not os.path.exists(images_dir):
        os.makedirs(images_dir)
        app.logger.warning(f"创建图片目录: {images_dir}")