#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
统一应用入口 - 动物识别与行为分析系统
Unified Application Entry - Animal Recognition and Behavior Analysis System
"""

import sys

from pathlib import Path

def setup_environment():
    """设置Python环境路径"""
    # 获取项目根目录
    project_root = Path(__file__).resolve().parent
    
    # 添加项目根目录到Python路径
    sys.path.insert(0, str(project_root))
    
    # 添加src目录到Python路径
    src_path = project_root / 'src'
    sys.path.insert(0, str(src_path))
    
    # 检查必要的目录是否存在
    required_dirs = ['data', 'models', 'logs']
    for dir_name in required_dirs:
        dir_path = project_root / dir_name
        if not dir_path.exists():
            dir_path.mkdir(exist_ok=True)
            print(f"创建目录: {dir_path}")

def get_available_app():
    """获取可用的应用实例"""
    # 只使用蓝图架构
    try:
        from src.web import create_app
        app = create_app()
        print("✓ 成功使用蓝图架构创建应用")
        
        # 初始化应用
        try:
            # 无需手动初始化，create_app函数已经处理
            print("✓ 应用初始化成功")
        except Exception as e:
            print(f"⚠ 应用初始化警告: {e}")
            print("⚠ 将使用简化模式运行")
        
        return app
    except ImportError as e:
        print(f"❌ 导入蓝图架构失败: {e}")
        return None

def main():
    """主函数"""
    print("=" * 60)
    print("动物识别与行为分析系统 - 统一应用入口")
    print("=" * 60)
    
    # 设置环境
    setup_environment()
    
    # 获取应用实例
    app = get_available_app()
    if app is None:
        print("❌ 无法启动任何应用，请检查依赖关系")
        sys.exit(1)
    
    # 启动应用
    print("=" * 60)
    print("启动动物识别与行为分析系统Web界面...")
    print("访问地址: http://127.0.0.1:8000")
    print("按 Ctrl+C 停止服务")
    print("=" * 60)
    
    try:
        app.run(
            host='0.0.0.0',
            port=8000,
            debug=False,  # 关闭调试模式，避免热重载
            threaded=True
        )
    except KeyboardInterrupt:
        print("\n服务已停止")
    except Exception as e:
        print(f"应用启动失败: {e}")

if __name__ == '__main__':
    main()