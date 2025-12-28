#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
简化的动物行为数据获取脚本
使用免费图片API获取按行为分类的动物图片
"""

import os
import requests
import time
import json
from pathlib import Path
from PIL import Image
import io
import hashlib
import sqlite3
import sys
import socket
import re
import urllib
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from bs4 import BeautifulSoup

class SeleniumImageScraper:
    def __init__(self, driver_path=r"C:\chromedriver.exe", headless=False):
        """Selenium图片爬虫"""
        self.driver_path = driver_path
        self.headless = headless
        self.driver = None
        self.setup_driver()

    def setup_driver(self):
        """设置浏览器驱动（修复Selenium 4.x驱动问题）"""
        print(f"使用ChromeDriver路径: {self.driver_path}")

        if not os.path.exists(self.driver_path):
            print(f"错误: 找不到ChromeDriver文件: {self.driver_path}")
            return False

        try:
            chrome_options = Options()

            if self.headless:
                # 无头模式配置
                chrome_options.add_argument('--headless')
                chrome_options.add_argument('--disable-gpu')
                chrome_options.add_argument('--no-sandbox')
                chrome_options.add_argument('--disable-dev-shm-usage')

            # 基本配置
            chrome_options.add_argument('--window-size=1920,1080')
            chrome_options.add_argument('--disable-blink-features=AutomationControlled')

            # 用户代理
            chrome_options.add_argument(
                'user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36')

            # 隐藏自动化特征
            chrome_options.add_experimental_option("excludeSwitches", ["enable-automation"])
            chrome_options.add_experimental_option('useAutomationExtension', False)

            print("正在启动Chrome浏览器...")

            # 修复Selenium 4.x驱动问题
            try:
                # 方法1：使用Service类指定驱动路径
                from selenium.webdriver.chrome.service import Service
                service = Service(executable_path=self.driver_path)
                self.driver = webdriver.Chrome(service=service, options=chrome_options)
                print("✓ 使用Service类成功启动")
                
            except Exception as e1:
                print(f"方法1失败: {e1}")
                
                # 方法2：设置环境变量
                os.environ["webdriver.chrome.driver"] = self.driver_path
                
                try:
                    self.driver = webdriver.Chrome(options=chrome_options)
                    print("✓ 使用环境变量成功启动")
                except Exception as e2:
                    print(f"方法2失败: {e2}")
                    
                    # 方法3：使用webdriver_manager自动管理驱动
                    try:
                        from webdriver_manager.chrome import ChromeDriverManager
                        from selenium.webdriver.chrome.service import Service
                        service = Service(ChromeDriverManager().install())
                        self.driver = webdriver.Chrome(service=service, options=chrome_options)
                        print("✓ 使用webdriver_manager成功启动")
                    except Exception as e3:
                        print(f"方法3失败: {e3}")
                        
                        # 方法4：最后尝试直接启动
                        try:
                            self.driver = webdriver.Chrome()
                            print("✓ 使用默认配置成功启动")
                        except Exception as e4:
                            print(f"所有方法都失败: {e4}")
                            return False

            # 执行JavaScript隐藏webdriver特征
            self.driver.execute_cdp_cmd('Page.addScriptToEvaluateOnNewDocument', {
                'source': '''
                    Object.defineProperty(navigator, 'webdriver', {
                        get: () => undefined
                    });
                '''
            })

            print("✓ Chrome浏览器启动成功")
            return True

        except Exception as e:
            print(f"✗ 浏览器启动失败: {e}")
            return False

    def scrape_search_results(self, keyword, max_scroll=3, wait_time=2):
        """爬取搜索结果的图片"""
        if not self.driver:
            print("浏览器未启动，无法爬取")
            return []

        try:
            # 编码搜索关键词
            encoded_keyword = urllib.parse.quote(keyword)

            # 构建搜索URL
            search_url = f"https://image.so.com/i?q={encoded_keyword}&src=tab_www&inact=0&qtag"

            print(f"正在访问: {search_url}")
            self.driver.get(search_url)

            # 等待页面加载
            time.sleep(wait_time)

            all_images = []

            for scroll_count in range(max_scroll):
                print(f"\n[第 {scroll_count + 1} 次滚动]")

                # 获取当前页面的图片
                current_images = self.extract_current_page_images()
                print(f"本页找到 {len(current_images)} 张图片")

                # 去重并添加到总列表 - 增强去重逻辑
                for img in current_images:
                    # 多维度去重检查
                    is_duplicate = False
                    
                    # 检查URL重复
                    if any(i['url'] == img['url'] for i in all_images):
                        is_duplicate = True
                    
                    # 检查URL相似度（防止同一图片不同URL）
                    if not is_duplicate:
                        for existing_img in all_images:
                            # 如果URL相似度很高，认为是重复
                            if self.is_similar_url(img['url'], existing_img['url']):
                                is_duplicate = True
                                break
                    
                    if not is_duplicate:
                        all_images.append(img)

                # 如果不是最后一次滚动，滚动加载更多
                if scroll_count < max_scroll - 1:
                    print("正在滚动加载更多图片...")
                    self.driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
                    time.sleep(wait_time)

            print(f"\n✓ 爬取完成，总计找到 {len(all_images)} 张不重复图片")
            return all_images

        except Exception as e:
            print(f"爬取过程中出错: {e}")
            return []

    def extract_current_page_images(self):
        """从当前页面提取图片信息，增强广告过滤"""
        images = []

        try:
            # 获取页面源码
            html = self.driver.page_source

            # 使用BeautifulSoup解析
            soup = BeautifulSoup(html, 'html.parser')

            # 方法1：查找所有img标签
            img_tags = soup.find_all('img', src=True)
            print(f"    找到 {len(img_tags)} 个img标签")

            for img in img_tags:
                src = img.get('src', '')
                
                # 调试信息：显示所有找到的图片
                if src and 'http' in src:
                    print(f"      发现图片: {src[:80]}...")

                # 筛选目标图片
                if self.is_target_image(src):
                    print(f"      ✓ 目标图片: {src[:80]}...")
                    # 检查是否为广告图片
                    if self.is_ad_element(img):
                        print(f"    跳过广告图片: {src[:50]}...")
                        continue
                        
                    image_info = {
                        'url': self.fix_image_url(src),
                        'alt': img.get('alt', ''),
                        'title': img.get('title', ''),
                        'element': str(img)[:100],
                    }

                    # 尝试从父元素获取更好的标题
                    parent = img.find_parent(['a', 'div', 'li'])
                    if parent:
                        # 查找标题元素
                        title_elements = parent.find_all(['span', 'div', 'p'])
                        for elem in title_elements:
                            if elem.text.strip():
                                image_info['title'] = elem.text.strip()[:100]
                                break

                    images.append(image_info)

            # 方法2：查找data-src属性（懒加载图片）
            lazy_imgs = soup.find_all(attrs={'data-src': True})
            for tag in lazy_imgs:
                src = tag.get('data-src', '')
                if self.is_target_image(src):
                    # 检查是否为广告元素
                    if self.is_ad_element(tag):
                        print(f"    跳过广告图片(懒加载): {src[:50]}...")
                        continue
                        
                    image_info = {
                        'url': self.fix_image_url(src),
                        'alt': tag.get('alt', ''),
                        'title': tag.get('title', ''),
                        'element': 'lazy',
                    }

                    if not any(i['url'] == image_info['url'] for i in images):
                        images.append(image_info)

            # 方法3：查找JavaScript数据中的图片
            js_images = self.extract_images_from_javascript(html)
            for js_img in js_images:
                if not any(i['url'] == js_img for i in images):
                    images.append({
                        'url': js_img,
                        'alt': 'JS图片',
                        'title': '',
                        'element': 'javascript',
                    })

            # 过滤掉可能的广告图片
            images = [img for img in images if not self.is_ad_url(img['url'])]

        except Exception as e:
            print(f"提取图片时出错: {e}")

        return images
    
    def is_ad_element(self, element):
        """判断HTML元素是否为广告"""
        try:
            # 检查元素类名和ID中的广告关键词
            class_attr = element.get('class', [])
            if isinstance(class_attr, list):
                class_str = ' '.join(class_attr).lower()
            else:
                class_str = str(class_attr).lower()
                
            id_attr = element.get('id', '').lower()
            
            ad_keywords = ['ad', 'ads', 'advert', 'banner', 'promo', 'sponsor',
                          '推广', '广告', '横幅', '赞助', '优惠', '促销',
                          'sale', 'offer', 'deal', 'coupon', 'discount']
            
            # 检查类名和ID
            for keyword in ad_keywords:
                if keyword in class_str or keyword in id_attr:
                    return True
            
            # 检查父元素是否为广告容器
            parent = element.find_parent()
            if parent:
                parent_class = parent.get('class', [])
                if isinstance(parent_class, list):
                    parent_class_str = ' '.join(parent_class).lower()
                else:
                    parent_class_str = str(parent_class).lower()
                
                parent_id = parent.get('id', '').lower()
                
                for keyword in ad_keywords:
                    if keyword in parent_class_str or keyword in parent_id:
                        return True
            
            return False
            
        except Exception:
            return False
    
    def is_ad_url(self, url):
        """判断URL是否为广告链接"""
        url_lower = url.lower()
        
        # 广告相关的路径和参数
        ad_patterns = [
            '/ads/', '/ad/', '/banner/', '/promo/', '/sponsor/',
            '/推广/', '/广告/', '/横幅/', '/赞助/',
            '?ad=', '&ad=', '?banner=', '&banner=',
            'utm_source=', 'utm_medium=', 'utm_campaign=',
            'clickid=', 'affiliate=', 'partner='
        ]
        
        for pattern in ad_patterns:
            if pattern in url_lower:
                return True
        
        return False
    
    def is_similar_url(self, url1, url2):
        """判断两个URL是否相似"""
        try:
            # 移除查询参数，比较基础URL
            base_url1 = url1.split('?')[0].split('#')[0]
            base_url2 = url2.split('?')[0].split('#')[0]
            
            # 如果基础URL相同，认为是相同图片
            if base_url1 == base_url2:
                return True
            
            # 检查文件名是否相似
            import urllib.parse
            path1 = urllib.parse.urlparse(url1).path
            path2 = urllib.parse.urlparse(url2).path
            
            # 如果文件名相同但域名不同，可能是CDN镜像
            if path1 and path2 and path1 == path2:
                return True
                
            return False
        except:
            return False
    
    def is_target_image(self, url):
        """判断是否为目标图片（放宽限制）"""
        if not url or 'http' not in url:
            return False

        url_lower = url.lower()
        
        # 放宽格式限制：允许更多图片源
        # 检查是否是图片文件
        if not any(ext in url_lower for ext in ['.jpg', '.jpeg', '.png', '.webp', '.bmp', '.gif']):
            # 如果不是标准图片格式，检查是否是图片搜索结果
            if not any(domain in url_lower for domain in ['qhimgs', 'image.so.com', 'so.com', '360.com', 'baidu.com', 'sogou.com']):
                return False

        # 简化排除关键词，只保留明显的广告关键词
        exclude_keywords = [
            'icon', 'logo', 'svg', 'spinner', 'loading', 'avatar',
            'banner', 'ad', 'ads', 'advert', 'promotion', '推广', '广告',
            'button', 'btn', 'nav', 'menu', 'header', 'footer',
            'thumb', 'thumbnail', 'preview', 'placeholder',
            'background', 'bg', 'pattern', 'texture',
            'border', 'shadow', 'gradient', 'overlay',
            'stamp', 'badge', 'label', 'tag',
            'arrow', 'pointer', 'cursor',
            'close', 'cancel', 'delete',
            'play', 'pause', 'stop',
            'volume', 'sound', 'music',
            'download', 'upload', 'share',
            'like', 'favorite', 'star',
            'cart', 'basket', 'shop', 'store',
            'sale', 'discount', 'offer', 'deal',
            'price', 'cost', 'fee', 'charge'
        ]
        
        # 只有当关键词出现在URL的特定位置时才排除
        for keyword in exclude_keywords:
            if keyword in url_lower:
                # 检查是否是文件名的一部分（正常图片）
                if '.jpg' in url_lower or '.jpeg' in url_lower or '.png' in url_lower:
                    # 如果是图片文件，检查关键词是否在路径中（可能是正常图片）
                    path_parts = url_lower.split('/')
                    filename = path_parts[-1] if path_parts else ''
                    if keyword not in filename:
                        continue  # 关键词不在文件名中，可能是正常图片
                return False

        # 排除明显的广告相关域名
        ad_domains = [
            'doubleclick', 'googleadservices', 'googlesyndication', 
            'amazon-adsystem', 'facebook.com/ads', 'twitter.com/ads',
            'baidu.com/cpro', 'sogou.com/ads', '360.com/ads', 'qq.com/ads'
        ]
        
        if any(domain in url_lower for domain in ad_domains):
            return False

        # 放宽尺寸限制：允许较小的图片
        size_patterns = [r'(\d+)x(\d+)', r'_(\d+)x(\d+)', r'-(\d+)x(\d+)']
        for pattern in size_patterns:
            import re
            match = re.search(pattern, url_lower)
            if match:
                width, height = int(match.group(1)), int(match.group(2))
                # 降低尺寸要求：100x100以上即可
                if width < 100 or height < 100:  # 小于100x100的可能是图标
                    return False

        # 必须是图片格式（已在上方检查）
        return True

    def fix_image_url(self, url):
        """修复图片URL"""
        if url.startswith('//'):
            return 'https:' + url
        elif url.startswith('/'):
            return 'https://image.so.com' + url
        return url

    def extract_images_from_javascript(self, html):
        """从JavaScript中提取图片URL"""
        images = []

        # 查找图片URL模式
        patterns = [
            r'"img":"([^"]+)"',
            r'"url":"([^"]+)"',
            r'"src":"([^"]+)"',
            r'"thumb":"([^"]+)"',
            r'data-original=["\']([^"\']+)["\']',
        ]

        for pattern in patterns:
            matches = re.findall(pattern, html, re.IGNORECASE)
            for match in matches:
                url = match.replace('\\/', '/')
                if self.is_target_image(url):
                    fixed_url = self.fix_image_url(url)
                    if fixed_url not in images:
                        images.append(fixed_url)

        return images

    def download_images(self, images, save_dir='scraped_images', delay=0.1):
        """下载图片到本地"""
        if not images:
            print("没有图片可下载")
            return 0

        if not os.path.exists(save_dir):
            os.makedirs(save_dir)

        downloaded = 0

        print(f"\n开始下载 {len(images)} 张图片到目录 '{save_dir}'...")
        print("-" * 50)

        for i, img_info in enumerate(images, 1):
            try:
                img_url = img_info['url']
                title = img_info.get('title', f'图片_{i}')

                # 生成安全文件名
                safe_title = re.sub(r'[<>:"/\\|?*]', '_', title)[:50]
                safe_title = safe_title.replace(' ', '_').strip('_')

                # 获取文件扩展名
                ext = '.jpg'
                url_lower = img_url.lower()
                for img_ext in ['.jpg', '.jpeg', '.png', '.gif', '.webp']:
                    if img_ext in url_lower:
                        ext = img_ext
                        break

                filename = f"{i:04d}_{safe_title}{ext}"
                save_path = os.path.join(save_dir, filename)

                # 显示下载进度
                print(f"[{i:4d}/{len(images)}] 下载: {safe_title}")

                # 设置请求头
                headers = {
                    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
                    'Referer': 'https://image.so.com/',
                }

                # 下载图片
                response = requests.get(img_url, headers=headers, timeout=15, stream=True)

                if response.status_code == 200:
                    with open(save_path, 'wb') as f:
                        for chunk in response.iter_content(chunk_size=8192):
                            if chunk:
                                f.write(chunk)

                    # 验证文件大小
                    file_size = os.path.getsize(save_path)
                    if file_size > 1024:  # 大于1KB
                        downloaded += 1
                        file_size_kb = file_size // 1024
                        print(f"      ✓ 下载成功 ({file_size_kb} KB)")
                    else:
                        print(f"      ✗ 文件太小，可能无效")
                        if os.path.exists(save_path):
                            os.remove(save_path)
                else:
                    print(f"      ✗ HTTP错误: {response.status_code}")

                # 延迟，避免请求过快
                time.sleep(delay)

            except Exception as e:
                print(f"      ✗ 下载失败: {str(e)[:50]}")

        print("-" * 50)
        print(f"下载完成: {downloaded} 成功, {len(images) - downloaded} 失败")
        return downloaded

    def close(self):
        """关闭浏览器"""
        if self.driver:
            self.driver.quit()
            print("浏览器已关闭")


class AnimalBehaviorDataCollector:
    def __init__(self, output_dir="model_train/crawled_data"):
        # 将数据保存到model训练目录下
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # 进度条相关变量
        self.total_target = 0
        self.current_progress = 0
        self.start_time = None
        
        # 定义要获取的行为类别（4类明显行为）
        self.behaviors = [
            "running",       # 跑
            "standing",      # 站立
            "eating",        # 吃
            "sleeping"       # 睡
        ]
        
        # 中型动物（避免与猫狗重复）
        self.animals = [
            # 中型哺乳动物
           "老虎", "狮子", "熊", "狼", "麋鹿"
        ]
        
        # 行为关键词映射（优化版，基于搜索引擎优化和动物行为学）
        self.behavior_keywords = {
            "running": [
                # 运动学描述类
                "奔跑", "跑步", "跑动", "飞奔", "疾驰", "冲刺", "追赶", "追逐",
                # 动作分解类  
                "奔跑姿态", "奔跑动作", "奔跑瞬间", "奔跑抓拍", "奔跑特写",
                # 专业术语类
                "快速移动", "高速运动", "动态奔跑", "奔跑过程", "奔跑状态",
                # 场景描述类
                "野外奔跑", "草原奔跑", "奔跑捕食", "奔跑追逐", "奔跑运动"
            ],
            "standing": [
                # 基础姿态类
                "站立", "站姿", "伫立", "静立", "直立",
                # 专业描述类
                "站立姿态", "站立姿势", "站立状态", "静止站立", "站立不动",
                # 场景描述类
                "警戒站立", "观察站立", "休息站立", "等待站立", "站立注视",
                # 动作细分类
                "站立瞬间", "站立特写", "站立抓拍", "标准站姿", "自然站立"
            ],
            "eating": [
                # 基础行为类
                "进食", "吃食", "捕食", "觅食", "啃食", "吞食",
                # 专业描述类
                "进食过程", "进食姿态", "捕食动作", "进食行为", "觅食过程",
                # 动作细分类
                "进食瞬间", "捕食瞬间", "进食特写", "啃食动作", "吞食动作",
                # 场景描述类
                "野外进食", "捕食猎物", "进食猎物", "群体进食", "单独进食"
            ],
            "sleeping": [
                # 基础状态类
                "睡觉", "睡眠", "休息", "打盹", "小憩", "酣睡",
                # 专业描述类
                "睡眠状态", "睡觉姿势", "休息姿态", "睡眠过程", "睡眠行为",
                # 动作细分类
                "睡觉瞬间", "睡眠特写", "休息抓拍", "睡觉姿态", "睡眠姿势",
                # 场景描述类
                "野外休息", "安全睡眠", "群体睡眠", "单独睡觉", "自然睡眠"
            ]
        }
        
        # Selenium爬虫配置
        self.driver_path = r"C:\chromedriver.exe"
        self.headless = True  # 无头模式
        
        # 请求间隔控制（秒）
        self.delay = 2
        
        # 初始化图片元数据数据库
        self.init_metadata_db()
    
    def init_metadata_db(self):
        """初始化图片元数据数据库"""
        self.metadata_db_path = self.output_dir / "image_metadata.db"
        conn = sqlite3.connect(self.metadata_db_path)
        cursor = conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS images (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_hash TEXT UNIQUE,
                file_path TEXT,
                source_url TEXT,
                behavior TEXT,
                animal TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        conn.commit()
        conn.close()
    
    def calculate_file_hash(self, file_path):
        """计算文件哈希值用于去重"""
        hash_md5 = hashlib.md5()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()
    
    def is_url_already_downloaded(self, url):
        """检查URL是否已经下载过"""
        try:
            conn = sqlite3.connect(self.metadata_db_path)
            cursor = conn.cursor()
            cursor.execute('SELECT id FROM images WHERE source_url = ?', (url,))
            result = cursor.fetchone()
            conn.close()
            return result is not None
        except:
            return False
    
    def is_duplicate_image(self, file_path):
        """检查图片是否重复 - 增强版"""
        try:
            # 检查文件是否存在
            if not os.path.exists(file_path):
                return False
                
            # 计算文件哈希
            file_hash = self.calculate_file_hash(file_path)
            
            # 检查数据库中的重复
            conn = sqlite3.connect(self.metadata_db_path)
            cursor = conn.cursor()
            
            # 检查哈希值重复
            cursor.execute('SELECT id FROM images WHERE file_hash = ?', (file_hash,))
            hash_result = cursor.fetchone()
            
            # 检查文件名重复（防止同一图片被多次下载）
            filename = os.path.basename(file_path)
            cursor.execute('SELECT id FROM images WHERE file_path LIKE ?', (f'%{filename}',))
            filename_result = cursor.fetchone()
            
            conn.close()
            
            # 如果哈希或文件名重复，都认为是重复图片
            return hash_result is not None or filename_result is not None
            
        except Exception as e:
            print(f"去重检查失败: {e}")
            return False
    
    def add_image_metadata(self, file_path, source_url, behavior, animal):
        """添加图片元数据到数据库"""
        try:
            file_hash = self.calculate_file_hash(file_path)
            conn = sqlite3.connect(self.metadata_db_path)
            cursor = conn.cursor()
            cursor.execute('''
                INSERT OR IGNORE INTO images (file_hash, file_path, source_url, behavior, animal)
                VALUES (?, ?, ?, ?, ?)
            ''', (file_hash, str(file_path), source_url, behavior, animal))
            conn.commit()
            conn.close()
            return True
        except Exception as e:
            print(f"添加元数据失败: {e}")
            return False
    
    def validate_image(self, image_path):
        """改进的图片验证，包含广告检测"""
        try:
            # 检查文件大小
            file_size = os.path.getsize(image_path)
            if file_size < 5 * 1024:  # 降低到5KB，避免过滤小但有效的图片
                print(f"    文件过小，可能为广告: {file_size} bytes")
                return False
            
            # 检查文件大小是否过大（可能是广告大图）
            if file_size > 10 * 1024 * 1024:  # 大于10MB
                print(f"    文件过大，可能为广告: {file_size//1024//1024}MB")
                return False
            
            # 打开图片并验证
            img = Image.open(image_path)
            width, height = img.size
            
            # 检查图片尺寸
            if width < 200 or height < 200:
                print(f"    图片尺寸过小，可能为广告: {width}x{height}")
                return False
            
            # 检查图片比例（广告通常有特定比例）
            aspect_ratio = width / height
            # 常见的广告比例：1:1（方形），16:9（横幅），9:16（竖幅）
            common_ad_ratios = [0.9, 1.0, 1.1, 1.77, 1.78, 0.56, 0.57]
            if any(abs(aspect_ratio - ratio) < 0.05 for ratio in common_ad_ratios):
                print(f"    图片比例接近广告比例: {aspect_ratio:.2f}")
                # 不立即拒绝，继续其他检查
            
            # 检查图片格式
            if img.format not in ['JPEG', 'PNG', 'WEBP']:
                print(f"    非标准图片格式: {img.format}")
                return False
            
            # 验证图片完整性
            img.verify()
            
            # 重置图片指针以便后续使用
            img = Image.open(image_path)
            
            # 广告检测：检查颜色分布和内容特征
            if self.detect_advertisement(image_path, img):
                print(f"    检测到广告特征")
                return False
            
            return True
        except Exception as e:
            print(f"    图片验证异常: {e}")
            return False
    
    def detect_advertisement(self, image_path, img):
        """检测广告图片特征"""
        try:
            width, height = img.size
            
            # 方法1：检查文件名中的广告关键词
            filename = os.path.basename(image_path).lower()
            ad_keywords = ['ad', 'ads', 'advert', 'banner', 'promo', 'sponsor', 
                          '推广', '广告', '横幅', '赞助', '优惠', '促销', '打折',
                          'sale', 'offer', 'deal', 'coupon', 'discount', 'free']
            
            if any(keyword in filename for keyword in ad_keywords):
                return True
            
            # 方法2：检查图片尺寸特征
            # 广告常见的尺寸：300x250, 728x90, 970x250, 320x50 等
            common_ad_sizes = [(300, 250), (728, 90), (970, 250), (320, 50),
                             (160, 600), (300, 600), (970, 90), (250, 250)]
            
            for ad_w, ad_h in common_ad_sizes:
                if abs(width - ad_w) <= 10 and abs(height - ad_h) <= 10:
                    return True
            
            # 方法3：检查颜色特征（广告通常颜色鲜艳或对比度高）
            if width > 100 and height > 100:  # 确保图片足够大
                # 转换为RGB（如果是RGBA）
                if img.mode != 'RGB':
                    img_rgb = img.convert('RGB')
                else:
                    img_rgb = img
                
                # 采样检查像素
                pixels = list(img_rgb.getdata())
                sample_size = min(100, len(pixels))
                sample_pixels = pixels[:sample_size]
                
                # 计算平均亮度和对比度
                brightness_sum = 0
                for r, g, b in sample_pixels:
                    brightness_sum += (r + g + b) / 3
                avg_brightness = brightness_sum / sample_size
                
                # 广告通常亮度较高或对比度强烈
                if avg_brightness > 200:  # 非常亮
                    return True
                
                # 检查是否有大面积纯色区域（广告特征）
                color_counts = {}
                for pixel in sample_pixels:
                    color_key = tuple(pixel)
                    color_counts[color_key] = color_counts.get(color_key, 0) + 1
                
                # 如果有单一颜色占比较大，可能是广告
                max_count = max(color_counts.values())
                if max_count > sample_size * 0.3:  # 30%以上为同一颜色
                    return True
            
            return False
            
        except Exception as e:
            # 如果检测失败，不标记为广告
            return False
    

    
    def download_image(self, url, filename, behavior=None, animal=None):
        """下载图片并验证"""
        try:
            # 在下载前清理URL
            clean_url = url.replace('\\/', '/')
            clean_url = clean_url.replace('\\u0026', '&').replace('\\u003d', '=')
            
            # 验证URL格式
            if not clean_url.startswith('http'):
                print(f"    无效的URL格式: {clean_url}")
                return False
            
            # 检查域名是否可解析，但不要直接拒绝
            if not self.is_domain_resolvable(clean_url):
                print(f"    ⚠️ 域名可能无法解析: {clean_url}")
                print(f"    仍然尝试下载...")
                # 继续尝试下载
                
            # 简单的请求重试机制
            response = None
            for attempt in range(3):
                try:
                    headers = {
                        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
                        'Referer': 'https://image.so.com/',
                    }
                    response = requests.get(clean_url, headers=headers, timeout=10)
                    if response.status_code == 200:
                        break
                except Exception as e:
                    if attempt < 2:  # 不是最后一次尝试
                        time.sleep(1)
                        continue
                    else:
                        print(f"    请求失败: {e}")
                        return False
            
            if response is None:
                return False
                
            if response.status_code == 200:
                # 验证内容类型
                content_type = response.headers.get('content-type', '').lower()
                if not any(img_type in content_type for img_type in ['image/jpeg', 'image/png', 'image/webp', 'image/jpg']):
                    print(f"    无效的内容类型: {content_type}")
                    return False
                
                # 保存图片
                with open(filename, 'wb') as f:
                    f.write(response.content)
                
                # 验证图片质量
                if not self.validate_image(filename):
                    os.remove(filename)
                    print(f"    图片验证失败")
                    return False
                
                # 检查是否重复
                if self.is_duplicate_image(filename):
                    os.remove(filename)
                    print(f"    跳过重复图片")
                    return False
                
                # 添加元数据到数据库
                if self.add_image_metadata(filename, url, behavior, animal):
                    # 更新进度条
                    self._update_progress()
                    return True
                else:
                    os.remove(filename)
                    return False
                    
        except Exception as e:
            print(f"    下载异常: {e}")
            if os.path.exists(filename):
                os.remove(filename)
            return False
        
        return False
    
    def _update_progress(self, increment=1):
        """更新进度条"""
        self.current_progress += increment
        if self.total_target > 0:
            percentage = (self.current_progress / self.total_target) * 100
            bar_length = 40
            filled_length = int(bar_length * self.current_progress // self.total_target)
            bar = '█' * filled_length + '░' * (bar_length - filled_length)
            
            # 计算剩余时间
            if self.start_time:
                elapsed_time = time.time() - self.start_time
                if self.current_progress > 0:
                    estimated_total = elapsed_time * self.total_target / self.current_progress
                    remaining_time = estimated_total - elapsed_time
                    time_str = f"ETA: {int(remaining_time//60)}:{int(remaining_time%60):02d}"
                else:
                    time_str = "ETA: --:--"
            else:
                time_str = ""
            
            sys.stdout.write(f'\r[{bar}] {self.current_progress}/{self.total_target} ({percentage:.1f}%) {time_str}')
            sys.stdout.flush()
    
    def _start_progress(self, total_target):
        """开始进度条"""
        self.total_target = total_target
        self.current_progress = 0
        self.start_time = time.time()
        print(f"目标总数: {total_target}")
    
    def _finish_progress(self):
        """完成进度条"""
        if self.total_target > 0:
            elapsed_time = time.time() - self.start_time
            sys.stdout.write(f'\r[{"█" * 40}] {self.total_target}/{self.total_target} (100.0%) 完成! 耗时: {int(elapsed_time//60)}:{int(elapsed_time%60):02d}\n')
            sys.stdout.flush()
    
    def crawl_images(self, behavior, animal, keywords, count=100):
        """使用Selenium爬取指定行为类别的图片"""
        print(f"正在搜索: {animal} 的 {behavior} 行为")
        print(f"目标数量: {count} 张")
        
        downloaded = []
        behavior_dir = self.output_dir / behavior
        behavior_dir.mkdir(exist_ok=True)
        
        # 创建Selenium爬虫实例
        scraper = SeleniumImageScraper(self.driver_path, self.headless)
        
        if not scraper.driver:
            print("✗ Selenium爬虫初始化失败")
            return downloaded
        
        try:
            # 构建搜索关键词组合 - 使用所有关键词进行组合
            search_queries = []
            for keyword in keywords:
                search_queries.append(f"{animal} {keyword}")
            
            # 显示所有组合的关键词
            print(f"    将使用以下 {len(search_queries)} 个关键词组合:")
            for i, query in enumerate(search_queries, 1):
                print(f"      {i}. {query}")
            
            # 在开始搜索前，先检查已下载的文件数量，避免覆盖
            existing_files = list(behavior_dir.glob("*.jpg"))
            
            # 按顺序使用所有关键词组合进行搜索
            for search_query in search_queries:
                if len(downloaded) >= count:
                    break
                    
                print(f"    搜索关键词: {search_query}")
                
                # 使用Selenium爬虫搜索图片
                images = scraper.scrape_search_results(
                    keyword=search_query,
                    max_scroll=3,  # 增加滚动次数获取更多图片
                    wait_time=2
                )
                
                if images:
                    print(f"      找到 {len(images)} 张图片，开始下载...")
                    
                    # 下载图片
                    for img_info in images:
                        if len(downloaded) >= count:
                            break
                        
                        # 检查数据库是否已有相同URL的图片
                        if self.is_url_already_downloaded(img_info['url']):
                            print(f"      ⚠ URL已下载过，跳过")
                            continue
                        
                        # 每次生成唯一文件名，使用时间戳和随机数避免重复
                        import time as time_module
                        import random
                        timestamp = int(time_module.time() * 1000)
                        random_suffix = random.randint(1000, 9999)
                        filename = behavior_dir / f"{behavior}_{timestamp}_{random_suffix}.jpg"
                        
                        # 使用Selenium的下载方法
                        if self.download_image_selenium(img_info, filename, behavior, animal):
                            # 下载成功后添加到数据库
                            self.add_image_metadata(filename, img_info['url'], behavior, animal)
                            downloaded.append(str(filename))
                            print(f"      ✓ 下载成功: {filename.name}")
                        else:
                            # 下载失败时，确保文件名不会被重复使用
                            print(f"      ✗ 下载失败")
                        
                        # 下载延迟
                        time.sleep(self.delay)
                else:
                    print(f"      ✗ 未找到相关图片")
                
                # 关键词之间暂停
                time.sleep(1)
        
        except Exception as e:
            print(f"      爬取失败: {e}")
        
        finally:
            # 关闭浏览器
            scraper.close()
        
        print(f"  [完成] 总计下载: {len(downloaded)}/{count} 张图片")
        return downloaded
    
    def download_image_selenium(self, img_info, filename, behavior, animal):
        """使用Selenium方式下载图片"""
        try:
            img_url = img_info['url']
            
            # 验证URL格式
            if not img_url.startswith('http'):
                print(f"    无效的URL格式: {img_url}")
                return False
            
            # 设置请求头
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
                'Referer': 'https://image.so.com/',
            }
            
            # 下载图片
            response = requests.get(img_url, headers=headers, timeout=15, stream=True)
            
            if response.status_code == 200:
                # 验证内容类型
                content_type = response.headers.get('content-type', '').lower()
                if not any(img_type in content_type for img_type in ['image/jpeg', 'image/png', 'image/webp', 'image/jpg']):
                    print(f"    无效的内容类型: {content_type}")
                    return False
                
                # 保存图片
                with open(filename, 'wb') as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        if chunk:
                            f.write(chunk)
                
                # 验证图片质量
                if not self.validate_image(filename):
                    os.remove(filename)
                    print(f"    图片验证失败")
                    return False
                
                # 检查是否重复
                if self.is_duplicate_image(filename):
                    os.remove(filename)
                    print(f"    跳过重复图片")
                    return False
                
                # 添加元数据到数据库
                if self.add_image_metadata(filename, img_url, behavior, animal):
                    # 更新进度条
                    self._update_progress()
                    return True
                else:
                    os.remove(filename)
                    return False
            else:
                print(f"    ✗ HTTP错误: {response.status_code}")
                return False
                
        except Exception as e:
            print(f"    下载异常: {e}")
            if os.path.exists(filename):
                os.remove(filename)
            return False
    


    
    def crawl_behavior(self, behavior, target_count=100):
        """爬取单个行为类别的图片"""
        print(f"\n[行为] 开始爬取: {behavior}")
        print(f"目标数量: {target_count} 张")
        
        behavior_downloaded = 0
        
        # 获取该行为的关键词列表
        keywords = self.behavior_keywords.get(behavior, [behavior])
        
        for animal in self.animals:
            if behavior_downloaded >= target_count:
                break
            
            # 每个动物最多爬取20张
            animal_target = min(20, target_count - behavior_downloaded)
            
            print(f"  [动物] {animal} - 目标: {animal_target} 张")
            
            try:
                downloaded = self.crawl_images(behavior, animal, keywords, animal_target)
                behavior_downloaded += len(downloaded)
                
                print(f"    完成: {len(downloaded)} 张")
                print(f"    进度: {behavior}: {behavior_downloaded}/{target_count}")
                
                # 动物之间暂停
                time.sleep(1)
                
            except Exception as e:
                print(f"    失败: {e}")
        
        print(f"  [完成] {behavior}: {behavior_downloaded}/{target_count} 张图片")
        return behavior_downloaded
    
    def crawl_all_behaviors(self, images_per_behavior=100):
        """爬取所有行为类别的数据 - 确保每种动物都有所有行为"""
        print("=== 动物行为数据爬取开始 ===")
        print(f"目标: 每种行为 {images_per_behavior} 张图片")
        print(f"行为类别: {len(self.behaviors)} 类")
        print(f"动物种类: {len(self.animals)} 种")
        print(f"总组合数: {len(self.behaviors)} 行为 × {len(self.animals)} 动物")
        
        total_downloaded = 0
        
        # 确保每种动物都有所有行为
        for animal in self.animals:
            print(f"\n[动物] 开始处理: {animal}")
            animal_downloaded = 0
            
            for behavior in self.behaviors:
                # 计算该动物该行为需要下载的数量
                behavior_target = max(1, images_per_behavior // len(self.animals))
                print(f"  [行为] {behavior} - 目标: {behavior_target} 张")
                
                keywords = self.behavior_keywords.get(behavior, [behavior])
                
                try:
                    downloaded = self.crawl_images(behavior, animal, keywords, behavior_target)
                    animal_downloaded += len(downloaded)
                    print(f"    完成: {len(downloaded)} 张")
                    
                    # 行为之间暂停
                    time.sleep(1)
                    
                except Exception as e:
                    print(f"    失败: {e}")
            
            print(f"  [完成] {animal}: {animal_downloaded} 张图片")
            total_downloaded += animal_downloaded
            
            # 动物之间暂停
            time.sleep(2)
        
        print(f"\n{'='*50}")
        print(f"数据爬取完成!")
        print(f"总计下载: {total_downloaded} 张图片")
        print(f"数据位置: {self.output_dir}")
        
        return total_downloaded
    
    def count_existing_images(self):
        """统计现有图片数量"""
        image_count = 0
        if self.output_dir.exists():
            for file_path in self.output_dir.rglob('*.jpg'):
                if file_path.is_file():
                    image_count += 1
        return image_count
    
    def count_existing_images_by_behavior(self):
        """按行为统计现有图片数量"""
        behavior_counts = {behavior: 0 for behavior in self.behaviors}
        if self.output_dir.exists():
            for file_path in self.output_dir.rglob('*.jpg'):
                if file_path.is_file():
                    # 从文件路径中提取行为类别
                    for behavior in self.behaviors:
                        if behavior in str(file_path):
                            behavior_counts[behavior] += 1
                            break
        return behavior_counts
    
    def count_existing_images_by_animal_behavior(self):
        """按动物和行为统计现有图片数量 - 直接从数据库查询"""
        animal_behavior_counts = {}
        
        try:
            conn = sqlite3.connect(self.metadata_db_path)
            cursor = conn.cursor()
            
            # 从数据库直接查询每个动物和行为的数量
            for animal in self.animals:
                animal_behavior_counts[animal] = {behavior: 0 for behavior in self.behaviors}
                
                for behavior in self.behaviors:
                    cursor.execute('SELECT COUNT(*) FROM images WHERE animal = ? AND behavior = ?', (animal, behavior))
                    result = cursor.fetchone()
                    if result:
                        animal_behavior_counts[animal][behavior] = result[0]
            
            conn.close()
        except Exception as e:
            print(f"数据库查询失败: {e}")
            # 如果数据库查询失败，返回空统计
            for animal in self.animals:
                animal_behavior_counts[animal] = {behavior: 0 for behavior in self.behaviors}
        
        return animal_behavior_counts
    
    def collect_data(self, target_per_behavior=1000):
        """主数据收集方法 - 只按行为类别收集数据"""
        print("=== 动物行为数据收集开始 ===")
        print(f"目标: 每类行为 {target_per_behavior} 张图片")
        print(f"行为类别: {len(self.behaviors)} 类")
        total_target = target_per_behavior * len(self.behaviors)
        print(f"总目标: {total_target} 张图片")
        print("数据源: 国内可访问的图片网站")
        
        # 统计现有图片数量（按行为类别）
        behavior_counts = self.count_existing_images_by_behavior()
        
        # 计算需要爬取的总数
        total_needed = 0
        
        # 计算每类行为还需要多少张
        print("\n[当前数据统计]")
        for behavior in self.behaviors:
            current_count = behavior_counts.get(behavior, 0)
            needed = max(0, target_per_behavior - current_count)
            print(f"{behavior}: {current_count}/{target_per_behavior} (还需{needed}张)")
            total_needed += needed
        
        print(f"\n总计需要爬取: {total_needed} 张图片")
        
        # 启动进度条
        if total_needed > 0:
            self._start_progress(total_needed)
        
        # 爬取数据 - 只按行为类别收集
        total_new_images = 0
        
        for behavior in self.behaviors:
            current_count = behavior_counts.get(behavior, 0)
            needed = max(0, target_per_behavior - current_count)
            
            if needed > 0:
                print(f"\n[行为] 开始处理: {behavior}")
                print(f"目标: {needed} 张")
                
                # 使用动物列表中的第一个动物作为默认搜索对象
                animal = self.animals[0] if self.animals else "动物"
                keywords = self.behavior_keywords.get(behavior, [behavior])
                
                try:
                    downloaded = self.crawl_images(behavior, animal, keywords, needed)
                    total_new_images += len(downloaded)
                    print(f"完成: {len(downloaded)} 张")
                    
                    # 行为之间暂停
                    time.sleep(1)
                    
                except Exception as e:
                    print(f"失败: {e}")
        
        # 完成进度条
        if total_needed > 0:
            self._finish_progress()
        
        # 最终统计
        final_counts = self.count_existing_images_by_behavior()
        final_total = sum(final_counts.values())
        
        print(f"\n✓ 爬虫获取完成: 新增 {total_new_images} 张图片")
        print(f"✓ 最终各行为数量:")
        for behavior in self.behaviors:
            print(f"  {behavior}: {final_counts[behavior]}/{target_per_behavior} 张")
        print(f"✓ 最终图片总数: {final_total}/{total_target}")
        
        # 检查是否所有行为都达到目标
        all_completed = all(final_counts[behavior] >= target_per_behavior for behavior in self.behaviors)
        return all_completed

def main():
    """主函数"""
    import sys
    
    print("[启动] 动物行为数据收集脚本")
    print("行为分类: 跑(running), 站立(standing), 吃(eating), 睡(sleeping)")
    print("数据源: 国内可访问的图片网站")
    
    collector = AnimalBehaviorDataCollector()
    
    # 收集数据 - 每类1000张
    success = collector.collect_data(target_per_behavior=1000)
    
    if success:
        print(f"\n[完成] 数据收集成功")
        print(f"数据位置: {collector.output_dir}")
        
        # 显示统计信息
        try:
            import sqlite3
            conn = sqlite3.connect(collector.metadata_db_path)
            cursor = conn.cursor()
            cursor.execute('SELECT COUNT(*) FROM images')
            total_images = cursor.fetchone()[0]
            cursor.execute('SELECT behavior, COUNT(*) FROM images GROUP BY behavior')
            behavior_stats = cursor.fetchall()
            conn.close()
            
            print(f"\n[统计] 数据库中共有 {total_images} 张图片")
            for behavior, count in behavior_stats:
                print(f"  {behavior}: {count} 张")
                
        except Exception as e:
            print(f"[统计] 无法获取统计信息: {e}")
    else:
        print(f"\n[失败] 数据收集失败")
    
    print("[下一步] 运行数据预处理脚本或模型训练")

if __name__ == "__main__":
    main()