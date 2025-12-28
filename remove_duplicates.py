#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
简单图片去重脚本
"""

import os
import hashlib
from pathlib import Path

def get_file_hash(file_path):
    """计算文件MD5哈希"""
    hash_md5 = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()

def remove_duplicates(folder_path):
    """去除重复图片"""
    folder = Path(folder_path)
    
    # 查找所有图片文件
    images = list(folder.rglob("*.jpg")) + list(folder.rglob("*.png"))
    print(f"找到 {len(images)} 张图片")
    
    # 计算哈希值并去重
    seen_hashes = set()
    duplicates = []
    
    for img in images:
        file_hash = get_file_hash(img)
        if file_hash in seen_hashes:
            duplicates.append(img)
        else:
            seen_hashes.add(file_hash)
    
    # 删除重复文件
    for dup in duplicates:
        print(f"删除重复: {dup.name}")
        os.remove(dup)
    
    print(f"删除完成! 删除了 {len(duplicates)} 张重复图片")
    print(f"剩余 {len(images) - len(duplicates)} 张图片")

if __name__ == "__main__":
    # 使用当前目录下的图片文件夹
    remove_duplicates("model_train/crawled_data")