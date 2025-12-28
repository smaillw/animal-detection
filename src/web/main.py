#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
主蓝图 - 处理主要页面路由
Main Blueprint - Handle Main Page Routes
"""

# pyright配置指令
# pyright: reportMissingImports=false
# pyright: reportExplicitAny=false
# pyright: reportUnknownMemberType=false
# pyright: reportUnusedImport=false

import os
import sys
from pathlib import Path
from flask import Blueprint, render_template, Response
import logging
from typing import Any, cast

# 项目根目录
project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

bp = Blueprint('main', __name__)

logger = logging.getLogger(__name__)

@bp.route('/favicon.ico')
def favicon():
    """处理favicon.ico请求"""
    try:
        favicon_path = os.path.join(project_root, 'src', 'static', 'favicon.ico')
        if os.path.exists(favicon_path):
            return send_from_directory(os.path.dirname(favicon_path), 'favicon.ico')
        else:
            # 返回空的响应，避免404错误
            return '', 204
    except Exception as e:
        logger.warning(f"favicon处理失败: {e}")
        return '', 204

@bp.route('/')
def index() -> str:
    """首页"""
    try:
        # 检查是否有模板文件
        template_path = os.path.join(project_root, 'src', 'web', 'templates', 'index.html')
        if os.path.exists(template_path):
            return render_template('index.html')
        else:
            # 如果没有模板文件，返回简单的HTML
            return """
            <!DOCTYPE html>
            <html>
            <head>
                <title>动物识别与行为分析系统</title>
                <meta charset="utf-8">
                <meta name="viewport" content="width=device-width, initial-scale=1">
                <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/bootstrap@5.1.3/dist/css/bootstrap.min.css">
                <style>
                    body { padding-top: 20px; }
                    .upload-area { 
                        border: 2px dashed #ccc; 
                        padding: 20px; 
                        text-align: center; 
                        margin: 20px 0; 
                    }
                    .result-card { 
                        margin: 10px 0; 
                        padding: 15px; 
                        border: 1px solid #ddd; 
                        border-radius: 5px; 
                    }
                </style>
            </head>
            <body>
                <div class="container">
                    <h1 class="text-center mb-4">动物识别与行为分析系统</h1>
                    
                    <div class="row">
                        <div class="col-md-6">
                            <div class="card">
                                <div class="card-header">
                                    <h3>图像分析</h3>
                                </div>
                                <div class="card-body">
                                    <div class="upload-area" id="image-upload-area">
                                        <p>点击或拖拽上传图片</p>
                                        <input type="file" id="image-input" accept="image/*" style="display: none;">
                                    </div>
                                    <div id="image-preview" style="margin-top: 10px;"></div>
                                    <button id="analyze-image-btn" class="btn btn-primary mt-2" disabled>分析图片</button>
                                </div>
                            </div>
                        </div>
                        
                        <div class="col-md-6">
                            <div class="card">
                                <div class="card-header">
                                    <h3>分析结果</h3>
                                </div>
                                <div class="card-body">
                                    <div id="results-container">
                                        <p>上传图片后分析结果将显示在这里</p>
                                    </div>
                                </div>
                            </div>
                        </div>
                    </div>
                    
                    <div class="row mt-4">
                        <div class="col-md-12">
                            <div class="card">
                                <div class="card-header">
                                    <h3>系统状态</h3>
                                </div>
                                <div class="card-body">
                                    <button id="check-status-btn" class="btn btn-info">检查系统状态</button>
                                    <div id="status-container" class="mt-3"></div>
                                </div>
                            </div>
                        </div>
                    </div>
                </div>
                
                <script>
                    // 图片上传功能
                    const imageUploadArea = document.getElementById('image-upload-area');
                    const imageInput = document.getElementById('image-input');
                    const imagePreview = document.getElementById('image-preview');
                    const analyzeImageBtn = document.getElementById('analyze-image-btn');
                    const resultsContainer = document.getElementById('results-container');
                    const checkStatusBtn = document.getElementById('check-status-btn');
                    const statusContainer = document.getElementById('status-container');
                    
                    // 上传区域点击事件
                    imageUploadArea.addEventListener('click', () => {
                        imageInput.click();
                    });
                    
                    // 文件选择事件
                    imageInput.addEventListener('change', (e) => {
                        const file = e.target.files[0];
                        if (file) {
                            const reader = new FileReader();
                            reader.onload = (e) => {
                                imagePreview.innerHTML = `<img src="${e.target.result}" style="max-width: 100%; max-height: 300px;">`;
                                analyzeImageBtn.disabled = false;
                            };
                            reader.readAsDataURL(file);
                        }
                    });
                    
                    // 分析图片按钮事件
                    analyzeImageBtn.addEventListener('click', () => {
                        const file = imageInput.files[0];
                        if (file) {
                            const formData = new FormData();
                            formData.append('file', file);
                            
                            // 显示加载状态
                            resultsContainer.innerHTML = '<p>正在分析图片，请稍候...</p>';
                            
                            fetch('/api/upload', {
                                method: 'POST',
                                body: formData
                            })
                            .then(response => response.json())
                            .then(data => {
                                if (data.success) {
                                    displayResults(data);
                                } else {
                                    resultsContainer.innerHTML = `<div class="alert alert-danger">分析失败: ${data.error}</div>`;
                                }
                            })
                            .catch(error => {
                                resultsContainer.innerHTML = `<div class="alert alert-danger">请求错误: ${error}</div>`;
                            });
                        }
                    });
                    
                    // 显示分析结果
                    function displayResults(data) {
                        let html = '';
                        
                        // 显示检测结果
                        if (data.detections && data.detections.length > 0) {
                            html += '<h4>检测结果:</h4><ul>';
                            data.detections.forEach(detection => {
                                html += `<li>${detection.class} (置信度: ${(detection.confidence * 100).toFixed(2)}%)</li>`;
                            });
                            html += '</ul>';
                        } else {
                            html += '<p>未检测到动物</p>';
                        }
                        
                        // 显示行为分析结果
                        if (data.behaviors && data.behaviors.length > 0) {
                            html += '<h4>行为分析:</h4><ul>';
                            data.behaviors.forEach(behavior => {
                                html += `<li>${behavior.class} (置信度: ${(behavior.confidence * 100).toFixed(2)}%)</li>`;
                            });
                            html += '</ul>';
                        }
                        
                        resultsContainer.innerHTML = html;
                    }
                    
                    // 检查系统状态
                    checkStatusBtn.addEventListener('click', () => {
                        statusContainer.innerHTML = '<p>正在获取系统状态...</p>';
                        
                        fetch('/api/status')
                        .then(response => response.json())
                        .then(data => {
                            if (data.success) {
                                let statusHtml = '<div class="row">';
                                
                                // 检测器状态
                                statusHtml += `<div class="col-md-3">检测器: ${data.status.detector ? '<span class="badge bg-success">已就绪</span>' : '<span class="badge bg-danger">未就绪</span>'}</div>`;
                                
                                // 跟踪器状态
                                statusHtml += `<div class="col-md-3">跟踪器: ${data.status.tracker ? '<span class="badge bg-success">已就绪</span>' : '<span class="badge bg-danger">未就绪</span>'}</div>`;
                                
                                // 行为分析器状态
                                statusHtml += `<div class="col-md-3">行为分析器: ${data.status.behavior_analyzer ? '<span class="badge bg-success">已就绪</span>' : '<span class="badge bg-danger">未就绪</span>'}</div>`;
                                
                                // 模型管理器状态
                                statusHtml += `<div class="col-md-3">模型管理器: ${data.status.model_manager ? '<span class="badge bg-success">已就绪</span>' : '<span class="badge bg-danger">未就绪</span>'}</div>`;
                                
                                statusHtml += '</div>';
                                
                                statusContainer.innerHTML = statusHtml;
                            } else {
                                statusContainer.innerHTML = `<div class="alert alert-danger">获取状态失败: ${data.error}</div>`;
                            }
                        })
                        .catch(error => {
                            statusContainer.innerHTML = `<div class="alert alert-danger">请求错误: ${error}</div>`;
                        });
                    });
                    
                    // 拖拽上传功能
                    imageUploadArea.addEventListener('dragover', (e) => {
                        e.preventDefault();
                        imageUploadArea.classList.add('bg-light');
                    });
                    
                    imageUploadArea.addEventListener('dragleave', (e) => {
                        e.preventDefault();
                        imageUploadArea.classList.remove('bg-light');
                    });
                    
                    imageUploadArea.addEventListener('drop', (e) => {
                        e.preventDefault();
                        imageUploadArea.classList.remove('bg-light');
                        
                        const files = e.dataTransfer.files;
                        if (files.length > 0 && files[0].type.startsWith('image/')) {
                            imageInput.files = files;
                            const event = new Event('change', { bubbles: true });
                            imageInput.dispatchEvent(event);
                        }
                    });
                </script>
            </body>
            </html>
            """
    except Exception as e:
        logger.error(f"首页加载错误: {e}")
        return f"首页加载错误: {e}"

@bp.route('/about')
def about() -> str:
    """关于页面"""
    return "<h1>关于页面</h1><p>动物识别与行为分析系统</p>"

@bp.route('/contact')
def contact() -> str:
    """联系页面"""
    return "<h1>联系页面</h1><p>联系我们</p>"

