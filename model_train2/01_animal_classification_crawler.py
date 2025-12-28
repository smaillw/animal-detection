#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
动物分类数据爬虫脚本
按照16种动物种类创建文件夹结构
"""

import os
import requests
import time
import json
from pathlib import Path
from tqdm import tqdm
import urllib3
from PIL import Image
import io

# 禁用SSL警告
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

class AnimalClassificationCrawler:
    def __init__(self, output_dir="model_train2/crawled_data"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # 16种动物种类
        self.animals = [
            "dog", "cat", "bird", "horse", "cow",
            "sheep", "bear", "lion", "tiger", "elephant",
            "giraffe", "zebra", "kangaroo", "panda", "rabbit", "monkey"
        ]
        
        # 动物中文名称映射
        self.animal_names = {
            "dog": "狗", "cat": "猫", "bird": "鸟", "horse": "马", "cow": "牛",
            "sheep": "羊", "bear": "熊", "lion": "狮子", "tiger": "老虎", "elephant": "大象",
            "giraffe": "长颈鹿", "zebra": "斑马", "kangaroo": "袋鼠", "panda": "熊猫", 
            "rabbit": "兔子", "monkey": "猴子"
        }
        
        # 请求头
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
            'Accept': 'image/webp,image/*,*/*;q=0.8',
            'Accept-Language': 'zh-CN,zh;q=0.9,en;q=0.8'
        }
        
        # 创建会话
        self.session = requests.Session()
        self.session.headers.update(self.headers)
        
        # Pixabay API配置
        self.pixabay_api_key = "25540812-faf2b76d586c1787d2dd02736"
        self.pixabay_base_url = "https://pixabay.com/api/"
    
    def download_image(self, url, filename, max_retries=3):
        """下载单张图片"""
        for attempt in range(max_retries):
            try:
                response = self.session.get(url, timeout=10, verify=False)
                
                if response.status_code == 200:
                    # 验证图片
                    try:
                        img = Image.open(io.BytesIO(response.content))
                        img.verify()
                        
                        # 保存图片
                        with open(filename, 'wb') as f:
                            f.write(response.content)
                        
                        # 检查文件大小
                        if os.path.getsize(filename) > 10 * 1024:
                            return True
                        else:
                            os.remove(filename)
                            return False
                            
                    except Exception:
                        return False
                        
            except Exception:
                pass
            
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
        
        return False
    
    def crawl_pixabay_images(self, animal, search_terms, count_per_term=200):
        """从Pixabay API爬取指定动物的图片"""
        print(f"正在爬取: {animal} ({self.animal_names[animal]})")
        
        downloaded = []
        # 创建动物分类文件夹
        animal_dir = self.output_dir / animal
        animal_dir.mkdir(exist_ok=True)
        
        # 检查已有文件数量
        existing_files = list(animal_dir.glob("*.jpg"))
        start_index = len(existing_files) + 1
        
        for term_index, search_term in enumerate(search_terms):
            print(f"  使用搜索词: {search_term}")
            
            # 构建API参数
            params = {
                'key': self.pixabay_api_key,
                'q': search_term,
                'image_type': 'photo',
                'category': 'animals',
                'per_page': min(count_per_term, 200),
                'safesearch': 'true'
            }
            
            try:
                response = self.session.get(self.pixabay_base_url, params=params, timeout=10)
                
                if response.status_code == 200:
                    data = response.json()
                    
                    if 'hits' in data and len(data['hits']) > 0:
                        print(f"    找到 {len(data['hits'])} 张图片")
                        
                        # 下载图片
                        for i, hit in enumerate(data['hits'][:count_per_term]):
                            if len(downloaded) >= count_per_term * len(search_terms):
                                break
                                
                            img_url = hit['largeImageURL']
                            filename = animal_dir / f"{animal}_{start_index + len(downloaded):04d}.jpg"
                            
                            if self.download_image(img_url, filename):
                                downloaded.append(str(filename))
                            
                            time.sleep(0.5)  # 避免请求过快
                        
                        print(f"    成功下载: {len(downloaded)} 张图片")
                    else:
                        print(f"    未找到相关图片: {search_term}")
                        
            except Exception as e:
                print(f"    爬取失败: {e}")
            
            # 不同搜索词之间间隔
            if term_index < len(search_terms) - 1:
                time.sleep(2)
        
        return downloaded
    
    def crawl_animal(self, animal, target_count=1000):
        """爬取单个动物类别的图片"""
        print(f"\n[动物] 开始爬取: {animal} ({self.animal_names[animal]})")
        
        # 为每个动物定义多种搜索词，避免重复数据
        search_terms_map = {
            "dog": ["dog", "puppy", "dog animal", "canine", "dog portrait", "dog in nature", "dog family"],
            "cat": ["cat", "kitten", "cat animal", "feline", "cat portrait", "cat in garden", "cat family"],
            "bird": ["bird", "bird animal", "wild bird", "bird species", "bird flying", "bird on branch", "bird nest"],
            "horse": ["horse", "horse animal", "equine", "wild horse", "horse running", "horse in field", "horse portrait"],
            "cow": ["cow", "cow animal", "bovine", "dairy cow", "cow grazing", "cow in pasture", "cow family"],
            "sheep": ["sheep", "sheep animal", "ovine", "lamb", "sheep grazing", "sheep flock", "sheep in field"],
            "bear": ["bear", "bear animal", "ursine", "wild bear", "bear in forest", "bear fishing", "bear family"],
            "lion": ["lion", "lion animal", "lion king", "wild lion", "lion pride", "lion hunting", "lion cub"],
            "tiger": ["tiger", "tiger animal", "wild tiger", "tiger species", "tiger in jungle", "tiger hunting", "tiger cub"],
            "elephant": ["elephant", "elephant animal", "wild elephant", "elephant species", "elephant herd", "elephant bathing", "elephant calf"],
            "giraffe": ["giraffe", "giraffe animal", "wild giraffe", "giraffe species", "giraffe herd", "giraffe eating", "giraffe portrait"],
            "zebra": ["zebra", "zebra animal", "wild zebra", "zebra species", "zebra herd", "zebra stripes", "zebra in savanna"],
            "kangaroo": ["kangaroo", "kangaroo animal", "wild kangaroo", "marsupial", "kangaroo hopping", "kangaroo joey", "kangaroo family"],
            "panda": ["panda", "panda bear", "giant panda", "panda animal", "panda eating bamboo", "panda cub", "panda in forest"],
            "rabbit": ["rabbit", "rabbit animal", "bunny", "wild rabbit", "rabbit in garden", "rabbit eating", "rabbit family"],
            "monkey": ["monkey", "monkey animal", "primate", "wild monkey", "monkey climbing", "monkey family", "monkey in trees"]
        }
        
        search_terms = search_terms_map.get(animal, [animal])
        
        # 每个搜索词爬取200张，总共爬取5次（1000张）
        downloaded = self.crawl_pixabay_images(animal, search_terms, 200)
        
        print(f"  [完成] {animal}: {len(downloaded)}/{target_count} 张图片")
        return len(downloaded)
    
    def crawl_all_animals(self, images_per_animal=1000):
        """爬取所有动物类别的数据"""
        print("=== 动物分类数据爬取开始 ===")
        print(f"目标: 每种动物 {images_per_animal} 张图片")
        print(f"动物类别: {len(self.animals)} 类")
        print(f"预计总计: {len(self.animals) * images_per_animal} 张")
        print("=" * 50)
        
        total_downloaded = 0
        animal_stats = {}
        
        for animal in self.animals:
            count = self.crawl_animal(animal, images_per_animal)
            total_downloaded += count
            animal_stats[animal] = count
            
            # 动物之间间隔3秒
            time.sleep(3)
        
        # 输出详细统计
        print(f"\n{'='*50}")
        print("数据爬取完成!")
        print("详细统计:")
        for animal, count in animal_stats.items():
            status = "✓" if count >= images_per_animal else "⚠"
            print(f"  {status} {animal} ({self.animal_names[animal]}): {count}/{images_per_animal} 张")
        
        print(f"\n总计下载: {total_downloaded} 张图片")
        print(f"数据位置: {self.output_dir}")
        
        return total_downloaded, animal_stats

def main():
    """主函数"""
    import sys
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except:
            pass
    
    print("[启动] 动物分类数据爬取脚本")
    
    crawler = AnimalClassificationCrawler()
    
    # 爬取数据（每类动物1000张）
    total_images, stats = crawler.crawl_all_animals(images_per_animal=1000)
    
    print(f"\n[完成] 总计爬取: {total_images} 张图片")
    print("[下一步] 运行数据预处理脚本")

if __name__ == "__main__":
    main()