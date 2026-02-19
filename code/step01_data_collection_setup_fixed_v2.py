#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
IEDBAS论文：基于Lotka-Volterra模型的AI视频生成技术对剪辑师职业生态影响研究
第一步：数据采集环境搭建和基础函数定义（修复版V2）
作者：Your Name
日期：2024
"""

import os
import sys
import time
import json
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta
import requests
from bs4 import BeautifulSoup
import re
import warnings
warnings.filterwarnings('ignore')

# ==================== 配置部分 ====================
class Config:
    """全局配置参数"""
    # 数据存储路径
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = os.path.join(BASE_DIR, 'data')
    RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw')
    PROCESSED_DATA_DIR = os.path.join(DATA_DIR, 'processed')
    
    # 时间范围设置
    START_DATE = '2023-01-01'  # 基期：AI视频生成元年之前
    END_DATE = '2025-12-31'    # 截止日期
    
    # API密钥（需要自行申请）
    GOOGLE_TRENDS_API_KEY = 'YOUR_API_KEY_HERE'  # 从Google Cloud Console获取
    BAIDU_INDEX_API_KEY = 'YOUR_API_KEY_HERE'    # 从百度指数平台获取
    
    # 请求头（模拟浏览器）
    HEADERS = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
        'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
        'Accept-Language': 'zh-CN,zh;q=0.8,en-US;q=0.5,en;q=0.3',
        'Accept-Encoding': 'gzip, deflate',
        'Connection': 'keep-alive',
        'Upgrade-Insecure-Requests': '1',
    }
    
    # 搜索关键词配置
    KEYWORDS = {
        'tech_impact': [  # 技术冲击关键词
            'AI视频生成',
            'Sora',
            '可灵AI',
            '视频生成模型',
            '文生视频',
            'AI视频工具'
        ],
        'job_market': [  # 职业市场关键词
            '视频剪辑师招聘',
            '后期制作招聘',
            'AI剪辑师',
            '视频编辑岗位'
        ],
        'skills': [  # 技能关键词（用于JD分析）
            'Premiere',
            'Final Cut',
            '剪映',
            'AE',
            'Sora',
            '提示词工程',
            'AI工具'
        ]
    }
    
    # ArXiv分类
    ARXIV_CATEGORIES = [
        'cs.CV',  # Computer Vision
        'cs.AI',  # Artificial Intelligence
        'cs.LG',  # Machine Learning
        'cs.MM'   # Multimedia
    ]


# ==================== 数据采集基类 ====================
class DataCollector:
    """数据采集基类"""
    
    def __init__(self, config):
        self.config = config
        self._create_directories()
        
    def _create_directories(self):
        """创建必要的目录"""
        for dir_path in [self.config.RAW_DATA_DIR, self.config.PROCESSED_DATA_DIR]:
            if not os.path.exists(dir_path):
                os.makedirs(dir_path)
                print(f"创建目录: {dir_path}")
    
    def save_raw_data(self, filename, data):
        """保存原始数据（修复JSON序列化问题）"""
        filepath = os.path.join(self.config.RAW_DATA_DIR, filename)
        
        # 自定义JSON编码器，处理特殊类型
        class CustomJSONEncoder(json.JSONEncoder):
            def default(self, obj):
                # 处理Pandas Timestamp
                if isinstance(obj, pd.Timestamp):
                    return obj.strftime('%Y-%m-%d')
                # 处理datetime
                if isinstance(obj, datetime):
                    return obj.strftime('%Y-%m-%d %H:%M:%S')
                # 处理numpy类型
                if isinstance(obj, np.integer):
                    return int(obj)
                if isinstance(obj, np.floating):
                    return float(obj)
                if isinstance(obj, np.ndarray):
                    return obj.tolist()
                return super().default(obj)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2, cls=CustomJSONEncoder)
        print(f"数据已保存: {filepath}")
        return filepath
    
    def load_raw_data(self, filename):
        """加载原始数据"""
        filepath = os.path.join(self.config.RAW_DATA_DIR, filename)
        if os.path.exists(filepath):
            with open(filepath, 'r', encoding='utf-8') as f:
                return json.load(f)
        else:
            print(f"文件不存在: {filepath}")
            return None


# ==================== Google Trends数据采集 ====================
class GoogleTrendsCollector(DataCollector):
    """Google Trends数据采集器"""
    
    def __init__(self, config):
        super().__init__(config)
        self.use_mock = False
        # 这里使用pytrends库，需要先安装：pip install pytrends
        try:
            from pytrends.request import TrendReq
            self.pytrends = TrendReq(hl='zh-CN', tz=360)
            print("Google Trends连接成功")
        except ImportError:
            print("警告: 未安装pytrends，将使用模拟数据")
            print("请安装: pip install pytrends")
            self.use_mock = True
        except Exception as e:
            print(f"Google Trends连接失败: {e}，将使用模拟数据")
            self.use_mock = True
    
    def fetch_trends_data(self, keywords, timeframe='2023-01-01 2025-12-31'):
        """获取搜索趋势数据"""
        if self.use_mock:
            print("使用模拟Google Trends数据...")
            return self._generate_mock_trends_data(keywords, timeframe)
        
        try:
            # 构建请求
            self.pytrends.build_payload(
                kw_list=keywords,
                timeframe=timeframe,
                geo=''  # 全球数据
            )
            
            # 获取兴趣随时间变化的数据
            data = self.pytrends.interest_over_time()
            
            if not data.empty:
                # 删除'isPartial'列（如果有）
                if 'isPartial' in data.columns:
                    data = data.drop('isPartial', axis=1)
                
                # 转换为可JSON序列化的格式
                result = {
                    'keywords': keywords,
                    'timeframe': timeframe,
                    'data': {}
                }
                
                # 将DataFrame转换为字典，处理Timestamp索引
                for idx, row in data.iterrows():
                    # 将Timestamp转换为字符串
                    date_str = idx.strftime('%Y-%m-%d')
                    result['data'][date_str] = {}
                    for kw in keywords:
                        if kw in row:
                            # 确保值是Python原生类型
                            value = row[kw]
                            if isinstance(value, (np.integer, np.floating)):
                                value = value.item()
                            result['data'][date_str][kw] = value
                
                return result
            else:
                print("未获取到数据，使用模拟数据")
                return self._generate_mock_trends_data(keywords, timeframe)
                
        except Exception as e:
            print(f"获取Google Trends数据失败: {e}，使用模拟数据")
            return self._generate_mock_trends_data(keywords, timeframe)
    
    def _generate_mock_trends_data(self, keywords, timeframe):
        """生成模拟的Google Trends数据（用于测试）"""
        print("生成模拟Google Trends数据...")
        
        # 解析时间范围
        parts = timeframe.split()
        start_date = datetime.strptime(parts[0], '%Y-%m-%d')
        end_date = datetime.strptime(parts[2], '%Y-%m-%d')
        
        # 生成日期序列（每周一个点，使数据更丰富）
        dates = pd.date_range(start=start_date, end=end_date, freq='W')
        
        # 关键事件时间点
        sora_date = datetime(2024, 2, 15)  # Sora发布时间
        keling_date = datetime(2024, 6, 15)  # 可灵AI发布时间
        
        data = {}
        for date in dates:
            date_str = date.strftime('%Y-%m-%d')
            data[date_str] = {}
            
            # 计算时间相关的基础值
            days_since_start = (date - start_date).days
            base_trend = 20 + 10 * np.sin(days_since_start / 180)  # 半年周期
            
            for kw in keywords:
                # 基础趋势
                base = base_trend + np.random.normal(0, 2)
                
                # 技术突破带来的冲击
                days_since_sora = (date - sora_date).days
                if days_since_sora >= 0:
                    sora_effect = 30 * (1 - np.exp(-days_since_sora / 90))
                else:
                    sora_effect = 0
                
                days_since_keling = (date - keling_date).days
                if days_since_keling >= 0:
                    keling_effect = 20 * (1 - np.exp(-days_since_keling / 60))
                else:
                    keling_effect = 0
                
                # 根据关键词调整效应
                kw_lower = kw.lower()
                if 'sora' in kw_lower:
                    trend_value = base + sora_effect * 1.5
                elif '可灵' in kw or 'keling' in kw_lower:
                    trend_value = base + keling_effect * 1.5
                elif 'ai视频' in kw or 'ai视频生成' in kw:
                    trend_value = base + sora_effect + keling_effect
                else:
                    trend_value = base
                
                # 确保在0-100范围内
                trend_value = max(0, min(100, trend_value))
                # 确保是Python原生float类型
                data[date_str][kw] = float(round(trend_value, 1))
        
        return {
            'keywords': keywords,
            'timeframe': timeframe,
            'data': data,
            'is_mock': True
        }


# ==================== ArXiv论文数据采集 ====================
class ArXivCollector(DataCollector):
    """ArXiv论文数据采集器"""
    
    def __init__(self, config):
        super().__init__(config)
        self.base_url = 'http://export.arxiv.org/api/query'
    
    def fetch_papers(self, keywords, categories, start_date, end_date, max_results=1000, use_mock=True):
        """获取ArXiv论文数据"""
        if use_mock:
            print("使用模拟ArXiv数据...")
            return self._generate_mock_papers(keywords, categories, start_date, end_date)
        
        all_papers = []
        
        for category in categories:
            for keyword in keywords:
                print(f"正在获取: category={category}, keyword={keyword}")
                
                # 构建查询
                query = f'cat:{category} AND abs:"{keyword}"'
                
                # 分页获取
                start = 0
                while start < max_results:
                    params = {
                        'search_query': query,
                        'start': start,
                        'max_results': 100,
                        'sortBy': 'submittedDate',
                        'sortOrder': 'descending'
                    }
                    
                    try:
                        response = requests.get(self.base_url, params=params, timeout=30)
                        
                        if response.status_code == 200:
                            papers = self._parse_arxiv_response(response.text, keyword, category)
                            all_papers.extend(papers)
                            
                            if len(papers) < 100:
                                break
                            start += 100
                        else:
                            print(f"请求失败: {response.status_code}")
                            break
                            
                    except Exception as e:
                        print(f"获取数据失败: {e}")
                        break
                    
                    time.sleep(1)  # 避免请求过快
        
        # 按日期筛选
        start_date_obj = datetime.strptime(start_date, '%Y-%m-%d')
        end_date_obj = datetime.strptime(end_date, '%Y-%m-%d')
        
        filtered_papers = [
            p for p in all_papers 
            if start_date_obj <= datetime.strptime(p['published'], '%Y-%m-%d') <= end_date_obj
        ]
        
        return filtered_papers
    
    def _parse_arxiv_response(self, xml_text, keyword, category):
        """解析ArXiv返回的XML数据"""
        import xml.etree.ElementTree as ET
        
        papers = []
        try:
            root = ET.fromstring(xml_text)
            
            # ArXiv命名空间
            ns = {
                'atom': 'http://www.w3.org/2005/Atom',
                'arxiv': 'http://arxiv.org/schemas/atom'
            }
            
            for entry in root.findall('atom:entry', ns):
                paper = {
                    'id': entry.find('atom:id', ns).text if entry.find('atom:id', ns) is not None else '',
                    'title': entry.find('atom:title', ns).text if entry.find('atom:title', ns) is not None else '',
                    'published': entry.find('atom:published', ns).text[:10] if entry.find('atom:published', ns) is not None else '',
                    'summary': entry.find('atom:summary', ns).text if entry.find('atom:summary', ns) is not None else '',
                    'keyword': keyword,
                    'category': category
                }
                papers.append(paper)
        except Exception as e:
            print(f"解析XML失败: {e}")
        
        return papers
    
    def _generate_mock_papers(self, keywords, categories, start_date, end_date):
        """生成模拟ArXiv论文数据（修复日期越界问题）"""
        print("生成模拟ArXiv论文数据...")
        
        start_date_obj = datetime.strptime(start_date, '%Y-%m-%d')
        end_date_obj = datetime.strptime(end_date, '%Y-%m-%d')
        
        # 生成日期范围内的月份列表（使用datetime，避免pandas Timestamp的问题）
        current_date = start_date_obj.replace(day=1)
        dates = []
        while current_date <= end_date_obj:
            dates.append(current_date)
            # 使用relativedelta安全地增加月份
            current_date = current_date + relativedelta(months=1)
        
        mock_papers = []
        paper_id = 23010001
        
        # 关键词映射（用于生成相关论文）
        keyword_map = {
            'video generation': ['video generation', 'diffusion models', 'temporal consistency'],
            'Sora': ['Sora', 'OpenAI', 'text-to-video'],
            'AI视频': ['AI视频生成', '视频扩散模型', '视频生成'],
            '可灵AI': ['Kling', '可灵', 'efficient video']
        }
        
        # 论文标题模板
        title_templates = [
            "{topic}: A Comprehensive Survey",
            "{topic} with Diffusion Models",
            "Advances in {topic}",
            "{topic} for Video Generation",
            "Scaling {topic} to Long Videos",
            "Efficient {topic} for Real-time Applications",
            "{topic}: A New Paradigm",
            "Temporal Consistency in {topic}",
            "Prompt Engineering for {topic}",
            "Evaluating {topic} Models"
        ]
        
        # 生成每月论文数量（随技术发展增加）
        for i, date in enumerate(dates):
            month_str = date.strftime('%Y-%m')
            
            # 根据时间调整论文数量
            if date < datetime(2024, 2, 1):  # Sora之前
                base_papers = 5
            elif date < datetime(2024, 6, 1):  # Sora之后，可灵之前
                base_papers = 12
            else:  # 可灵之后
                base_papers = 20
            
            # 为每个关键词生成论文
            for keyword in keywords:
                # 根据关键词调整数量
                if keyword == 'Sora' and date >= datetime(2024, 2, 1):
                    num_papers = np.random.poisson(base_papers * 1.5)
                elif keyword == '可灵AI' and date >= datetime(2024, 6, 1):
                    num_papers = np.random.poisson(base_papers * 1.3)
                elif keyword == 'video generation':
                    num_papers = np.random.poisson(base_papers)
                else:
                    num_papers = np.random.poisson(base_papers * 0.8)
                
                # 限制最大数量
                num_papers = min(num_papers, 30)
                
                # 获取该关键词的变体
                topic_variants = keyword_map.get(keyword, [keyword])
                
                for j in range(num_papers):
                    # 随机选择一个主题变体和标题模板
                    topic = np.random.choice(topic_variants)
                    template = np.random.choice(title_templates)
                    
                    # 生成论文日期（当月随机一天）
                    if date.month == 12:
                        next_month = date.replace(year=date.year+1, month=1, day=1)
                    else:
                        next_month = date.replace(month=date.month+1, day=1)
                    
                    # 计算当月天数
                    days_in_month = (next_month - date).days
                    day_offset = np.random.randint(0, days_in_month)
                    paper_date = date + timedelta(days=day_offset)
                    
                    # 确保不超过结束日期
                    if paper_date > end_date_obj:
                        continue
                    
                    paper = {
                        'id': f'{paper_id}',
                        'title': template.format(topic=topic),
                        'published': paper_date.strftime('%Y-%m-%d'),
                        'summary': f'This paper discusses recent advances in {topic} for video generation, including model architecture, training techniques, and applications.',
                        'keyword': keyword,
                        'category': np.random.choice(categories) if categories else 'cs.CV'
                    }
                    mock_papers.append(paper)
                    paper_id += 1
        
        return mock_papers


# ==================== 主程序 ====================
def main():
    """主程序入口"""
    print("=" * 60)
    print("IEDBAS论文研究 - 数据采集第一步（修复版V2）")
    print("=" * 60)
    
    # 初始化配置
    config = Config()
    print(f"\n[配置信息]")
    print(f"基础目录: {config.BASE_DIR}")
    print(f"数据目录: {config.DATA_DIR}")
    print(f"研究时间范围: {config.START_DATE} 至 {config.END_DATE}")
    
    # 1. 测试Google Trends采集器
    print("\n[1/3] 测试Google Trends数据采集...")
    trends_collector = GoogleTrendsCollector(config)
    
    # 获取技术冲击关键词的搜索趋势
    tech_keywords = config.KEYWORDS['tech_impact'][:3]  # 先用前3个测试
    trends_data = trends_collector.fetch_trends_data(
        keywords=tech_keywords,
        timeframe=f"{config.START_DATE} {config.END_DATE}"
    )
    
    # 保存数据
    trends_file = trends_collector.save_raw_data(
        'google_trends_tech_impact.json',
        trends_data
    )
    
    # 显示预览
    if trends_data and 'data' in trends_data:
        print("\nGoogle Trends数据预览（前5个时间点）:")
        dates = sorted(trends_data['data'].keys())[:5]
        for date in dates:
            print(f"  {date}: {trends_data['data'][date]}")
    
    # 2. 测试ArXiv采集器
    print("\n[2/3] 测试ArXiv论文数据采集...")
    arxiv_collector = ArXivCollector(config)
    
    # 获取ArXiv论文数据（使用模拟数据）
    papers = arxiv_collector.fetch_papers(
        keywords=['video generation', 'Sora', 'AI视频', '可灵AI'],
        categories=['cs.CV', 'cs.AI'],
        start_date=config.START_DATE,
        end_date=config.END_DATE,
        max_results=100,
        use_mock=True  # 使用模拟数据，避免网络请求
    )
    
    arxiv_file = arxiv_collector.save_raw_data(
        'arxiv_papers.json',
        papers
    )
    
    print(f"已保存{len(papers)}条ArXiv论文数据")
    
    # 3. 输出数据统计
    print("\n[3/3] 数据统计信息")
    print(f"原始数据目录: {config.RAW_DATA_DIR}")
    print(f"已生成文件:")
    print(f"  - {os.path.basename(trends_file)}")
    print(f"  - {os.path.basename(arxiv_file)}")
    
    # 4. 显示文件内容摘要
    print("\n" + "-" * 40)
    print("文件内容摘要:")
    
    # 读取并显示Google Trends数据统计
    trends_data_loaded = trends_collector.load_raw_data('google_trends_tech_impact.json')
    if trends_data_loaded:
        print(f"\nGoogle Trends数据:")
        print(f"  - 关键词: {trends_data_loaded.get('keywords', [])}")
        print(f"  - 时间点数: {len(trends_data_loaded.get('data', {}))}")
        print(f"  - 是否为模拟数据: {trends_data_loaded.get('is_mock', False)}")
        
        # 统计非零值
        data = trends_data_loaded.get('data', {})
        non_zero_counts = {}
        for date, values in data.items():
            for kw, val in values.items():
                if val > 0:
                    non_zero_counts[kw] = non_zero_counts.get(kw, 0) + 1
        
        print(f"  - 非零时间点统计: {non_zero_counts}")
    
    # 读取并显示ArXiv数据统计
    arxiv_data_loaded = arxiv_collector.load_raw_data('arxiv_papers.json')
    if arxiv_data_loaded:
        # 按年份统计
        years = {}
        keywords_count = {}
        for paper in arxiv_data_loaded:
            year = paper['published'][:4]
            years[year] = years.get(year, 0) + 1
            
            kw = paper['keyword']
            keywords_count[kw] = keywords_count.get(kw, 0) + 1
        
        print(f"\nArXiv论文数据:")
        print(f"  - 总论文数: {len(arxiv_data_loaded)}")
        print(f"  - 按年份分布: {years}")
        print(f"  - 按关键词分布: {keywords_count}")
    
    print("\n" + "=" * 60)
    print("第一步完成！")
    print("下一步: 运行 step02_jd_crawler.py 爬取招聘网站JD数据")
    print("=" * 60)


if __name__ == "__main__":
    main()