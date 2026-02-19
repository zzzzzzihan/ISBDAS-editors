#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
IEDBAS论文：基于Lotka-Volterra模型的AI视频生成技术对剪辑师职业生态影响研究
第二步：招聘网站JD数据采集（修复版）
作者：Your Name
日期：2024
"""

import os
import sys
import time
import json
import random
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from collections import Counter
import re
import warnings
warnings.filterwarnings('ignore')

# 添加父目录到路径，以便导入第一步的配置
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
try:
    from step01_data_collection_setup_fixed_v2 import Config, DataCollector
except ImportError:
    print("警告: 无法导入第一步的配置，将使用本地配置")
    
    # 本地配置（如果无法导入）
    class Config:
        BASE_DIR = os.path.dirname(os.path.abspath(__file__))
        DATA_DIR = os.path.join(BASE_DIR, 'data')
        RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw')
        PROCESSED_DATA_DIR = os.path.join(DATA_DIR, 'processed')
        START_DATE = '2023-01-01'
        END_DATE = '2025-12-31'
        KEYWORDS = {
            'skills': [
                'Premiere', 'Final Cut', '剪映', 'AE', '达芬奇',
                'Sora', '提示词工程', 'AI工具', 'Runway', 'Pika',
                '视频剪辑', '后期制作', '特效合成', '调色'
            ]
        }
    
    class DataCollector:
        def __init__(self, config):
            self.config = config
            self._create_directories()
        
        def _create_directories(self):
            for dir_path in [self.config.RAW_DATA_DIR, self.config.PROCESSED_DATA_DIR]:
                if not os.path.exists(dir_path):
                    os.makedirs(dir_path)
        
        def save_raw_data(self, filename, data):
            filepath = os.path.join(self.config.RAW_DATA_DIR, filename)
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            print(f"数据已保存: {filepath}")
            return filepath
        
        def load_raw_data(self, filename):
            filepath = os.path.join(self.config.RAW_DATA_DIR, filename)
            if os.path.exists(filepath):
                with open(filepath, 'r', encoding='utf-8') as f:
                    return json.load(f)
            return None


class JDCrawler(DataCollector):
    """招聘JD数据采集器（使用模拟数据）"""
    
    def __init__(self, config):
        super().__init__(config)
        
        # 职位类型定义
        self.job_types = {
            'traditional': '传统剪辑师',
            'ai_enhanced': 'AI协同剪辑师',
            'transfer': '转行者'
        }
        
        # 公司类型
        self.company_types = [
            'MCN机构', '影视公司', '广告公司', '互联网大厂', 
            '自媒体', '传统媒体', '外包公司', '创业公司'
        ]
        
        # 薪资范围（单位：K/月）
        self.salary_ranges = {
            'traditional': (8, 25),
            'ai_enhanced': (15, 40),
            'transfer': (6, 20)
        }
        
        # 经验要求（年）
        self.exp_requirements = [1, 2, 3, 5, 8]
        
        # 学历要求
        self.edu_requirements = ['大专', '本科', '硕士', '不限']
        
        # 传统技能词库
        self.traditional_skills = [
            'Premiere Pro', 'Final Cut Pro', '剪映专业版', 'After Effects',
            'DaVinci Resolve', 'Photoshop', 'Audition', 'C4D', '剪辑思维',
            '镜头语言', '节奏把控', '色彩校正', '音频处理', '多机位剪辑',
            '字幕制作', '转场特效', '关键帧动画', '代理剪辑', '多格式输出'
        ]
        
        # AI技能词库
        self.ai_skills = [
            'Sora', 'Runway', 'Pika', '可灵AI', 'Stable Video Diffusion',
            '提示词工程', 'Prompt Engineering', 'AI视频生成', '文生视频',
            '图生视频', '视频延展', 'AI工具工作流', 'Midjourney', 'DALL-E',
            'AI辅助剪辑', '智能抠像', '自动字幕', 'AI调色', '数字人合成'
        ]
        
        # 基础技能（所有人都需要）
        self.base_skills = [
            '沟通能力', '团队协作', '时间管理', '抗压能力', '学习能力',
            '创意能力', '执行力', '责任心', '审美能力'
        ]
        
        # 职位名称模板
        self.job_titles = {
            'traditional': [
                '视频剪辑师', '后期制作', '剪辑专员', '视频编辑',
                '短视频剪辑', '影视剪辑师', '后期剪辑'
            ],
            'ai_enhanced': [
                'AI视频剪辑师', '智能剪辑师', 'AIGC视频工程师',
                'AI视频生成专家', '提示词工程师(视频方向)', 'AI影视制作',
                'AI视频创意师', '智能媒体工程师'
            ],
            'transfer': [
                '文案剪辑', '设计师剪辑', '新媒体运营(剪辑方向)',
                '内容策划(剪辑)', '摄影剪辑', '编导剪辑'
            ]
        }
        
        # 职位描述模板
        self.jd_templates = {
            'traditional': """
                【岗位职责】
                1. 负责{company_type}的视频素材剪辑工作；
                2. 按照脚本要求完成视频的剪辑、调色、音效处理；
                3. 参与视频创意讨论，提供剪辑建议；
                4. 负责视频素材的管理和归档。
                
                【任职要求】
                1. {exp}年以上视频剪辑经验，{edu}及以上学历；
                2. 熟练掌握{traditional_skills_short}等剪辑软件；
                3. 具有良好的审美能力和节奏感；
                4. 有{company_type}工作经验者优先；
                5. 投递请附作品集。
            """,
            
            'ai_enhanced': """
                【岗位职责】
                1. 使用AI工具（{ai_tools}）进行视频生成和剪辑；
                2. 优化提示词，提升AI生成视频的质量；
                3. 建立AI视频制作工作流，提高效率；
                4. 探索最新的AI视频技术，保持技术领先。
                
                【任职要求】
                1. {exp}年以上视频相关经验，{edu}及以上学历；
                2. 熟练掌握{traditional_skills_short}，同时精通{ai_skills_short}；
                3. 具备优秀的提示词工程能力；
                4. 对AI技术有强烈热情，学习能力强；
                5. 有AIGC项目经验者优先。
            """,
            
            'transfer': """
                【岗位职责】
                1. 负责{company_type}的视频内容剪辑制作；
                2. 配合团队完成视频拍摄和后期处理；
                3. 学习使用各类剪辑工具完成工作；
                4. 参与内容创意和策划。
                
                【任职要求】
                1. 相关专业背景，愿意学习视频剪辑；
                2. 掌握{traditional_skills_short}基础操作；
                3. 具有良好的审美和学习能力；
                4. 有{previous_career}背景者优先；
                5. 抗压能力强，适应快节奏工作。
            """
        }
        
        # 转行前职业（用于N₃）
        self.previous_careers = [
            '文案策划', '平面设计', '新媒体运营', '摄影助理',
            '内容编辑', '广告策划', '市场营销', '行政助理',
            '客服', '销售', '产品运营', 'UI设计'
        ]
    
    def generate_jd(self, job_type, date):
        """生成一条招聘JD"""
        
        # 基础信息
        company_type = random.choice(self.company_types)
        exp = random.choice(self.exp_requirements)
        edu = random.choice(self.edu_requirements)
        
        # 随机选择2-4个传统技能
        traditional_skills_sample = random.sample(
            self.traditional_skills, 
            k=random.randint(2, 4)
        )
        traditional_skills_short = '、'.join(traditional_skills_sample[:2]) + '等'
        
        # 根据职位类型生成JD
        if job_type == 'traditional':
            title = random.choice(self.job_titles['traditional'])
            salary_min, salary_max = self.salary_ranges['traditional']
            
            jd_text = self.jd_templates['traditional'].format(
                company_type=company_type,
                exp=exp,
                edu=edu,
                traditional_skills_short=traditional_skills_short
            )
            
            # 技能组合：传统技能 + 基础技能
            skills = traditional_skills_sample + random.sample(self.base_skills, k=3)
            ai_skills_used = []
            
        elif job_type == 'ai_enhanced':
            title = random.choice(self.job_titles['ai_enhanced'])
            salary_min, salary_max = self.salary_ranges['ai_enhanced']
            
            # 随机选择2-3个AI工具
            ai_tools_sample = random.sample(self.ai_skills, k=random.randint(2, 3))
            ai_tools = '、'.join(ai_tools_sample)
            ai_skills_short = '、'.join([s.split()[0] for s in ai_tools_sample[:2]]) + '等'
            
            jd_text = self.jd_templates['ai_enhanced'].format(
                ai_tools=ai_tools,
                exp=exp,
                edu=edu,
                traditional_skills_short=traditional_skills_short,
                ai_skills_short=ai_skills_short
            )
            
            # 技能组合：传统技能 + AI技能 + 基础技能
            skills = (traditional_skills_sample + 
                     ai_tools_sample + 
                     random.sample(self.base_skills, k=3))
            ai_skills_used = ai_tools_sample
            
        else:  # transfer
            title = random.choice(self.job_titles['transfer'])
            salary_min, salary_max = self.salary_ranges['transfer']
            previous_career = random.choice(self.previous_careers)
            
            jd_text = self.jd_templates['transfer'].format(
                company_type=company_type,
                traditional_skills_short=traditional_skills_short,
                previous_career=previous_career
            )
            
            # 技能组合：基础技能为主，少量传统技能
            skills = random.sample(self.base_skills, k=4) + traditional_skills_sample[:2]
            ai_skills_used = []
        
        # 生成薪资
        salary = f"{salary_min}-{salary_max}K"
        
        # 生成职位ID
        job_id = f"JD_{job_type}_{date.strftime('%Y%m%d')}_{random.randint(1000, 9999)}"
        
        return {
            'job_id': job_id,
            'title': title,
            'company_type': company_type,
            'job_type': job_type,
            'post_date': date.strftime('%Y-%m-%d'),
            'salary': salary,
            'experience': f"{exp}年",
            'education': edu,
            'description': jd_text.strip(),
            'skills': skills,
            'ai_skills': ai_skills_used,
            'platform': random.choice(['BOSS直聘', '猎聘', '智联招聘', '前程无忧'])
        }
    
    def generate_monthly_jds(self, year, month):
        """生成某个月的招聘JD数据"""
        
        # 根据时间调整JD数量和类型分布
        date = datetime(year, month, 1)
        
        # 基础JD数量（随年份增长）
        if year == 2023:
            base_count = 500
            # 2023年：AI职位很少
            type_weights = {'traditional': 0.85, 'ai_enhanced': 0.05, 'transfer': 0.10}
        elif year == 2024:
            base_count = 800
            if month < 2:  # Sora发布前
                type_weights = {'traditional': 0.75, 'ai_enhanced': 0.10, 'transfer': 0.15}
            else:  # Sora发布后
                type_weights = {'traditional': 0.60, 'ai_enhanced': 0.25, 'transfer': 0.15}
        else:  # 2025
            base_count = 1200
            if month < 6:  # 可灵发布后一年
                type_weights = {'traditional': 0.45, 'ai_enhanced': 0.40, 'transfer': 0.15}
            else:
                type_weights = {'traditional': 0.35, 'ai_enhanced': 0.50, 'transfer': 0.15}
        
        # 添加随机波动
        month_factor = 1.0 + 0.2 * np.sin(month * np.pi / 6)  # 季节性波动
        total_count = int(base_count * month_factor)
        
        # 生成JD
        jds = []
        for job_type, weight in type_weights.items():
            type_count = int(total_count * weight)
            for _ in range(type_count):
                # 随机选择具体日期
                day = random.randint(1, 28)  # 简化，不考虑各月天数差异
                post_date = datetime(year, month, day)
                jd = self.generate_jd(job_type, post_date)
                jds.append(jd)
        
        return jds
    
    def generate_all_jds(self):
        """生成2023-2025年所有JD数据"""
        
        print("开始生成招聘JD数据...")
        
        all_jds = []
        type_counts = {'traditional': 0, 'ai_enhanced': 0, 'transfer': 0}
        monthly_counts = []
        
        for year in range(2023, 2026):
            for month in range(1, 13):
                # 跳过未来月份（如果是当前年份）
                if year == datetime.now().year and month > datetime.now().month:
                    continue
                
                print(f"生成 {year}年{month}月 数据...")
                month_jds = self.generate_monthly_jds(year, month)
                all_jds.extend(month_jds)
                
                # 统计
                for jd in month_jds:
                    type_counts[jd['job_type']] += 1
                
                monthly_counts.append({
                    'year': year,
                    'month': month,
                    'total': len(month_jds),
                    'traditional': sum(1 for j in month_jds if j['job_type'] == 'traditional'),
                    'ai_enhanced': sum(1 for j in month_jds if j['job_type'] == 'ai_enhanced'),
                    'transfer': sum(1 for j in month_jds if j['job_type'] == 'transfer')
                })
        
        print(f"\n生成完成！共 {len(all_jds)} 条JD数据")
        print(f"类型分布: {type_counts}")
        
        return all_jds, monthly_counts
    
    def extract_skills_from_jds(self, jds):
        """从JD中提取技能词频统计"""
        
        # 统计所有技能
        all_skills = []
        for jd in jds:
            all_skills.extend(jd['skills'])
        
        skill_freq = Counter(all_skills)
        
        # 分别统计不同类型职位的技能
        skill_by_type = {
            'traditional': Counter(),
            'ai_enhanced': Counter(),
            'transfer': Counter()
        }
        
        for jd in jds:
            job_type = jd['job_type']
            skill_by_type[job_type].update(jd['skills'])
        
        return {
            'total': dict(skill_freq.most_common(30)),
            'by_type': {
                k: dict(v.most_common(20)) for k, v in skill_by_type.items()
            }
        }
    
    def calculate_skill_overlap(self, jds):
        """计算不同类型职位之间的技能重叠度"""
        
        # 获取每个职位的技能集合
        type_skills = {
            'traditional': [],
            'ai_enhanced': [],
            'transfer': []
        }
        
        for jd in jds:
            type_skills[jd['job_type']].append(set(jd['skills']))
        
        # 计算Jaccard相似度
        overlaps = {}
        types = ['traditional', 'ai_enhanced', 'transfer']
        
        for i, t1 in enumerate(types):
            for t2 in types[i+1:]:
                # 计算所有职位对之间的平均Jaccard相似度
                similarities = []
                for s1 in type_skills[t1][:100]:  # 限制计算量
                    for s2 in type_skills[t2][:100]:
                        if len(s1 | s2) > 0:
                            jaccard = len(s1 & s2) / len(s1 | s2)
                            similarities.append(jaccard)
                
                if similarities:
                    avg_similarity = np.mean(similarities)
                    overlaps[f"{t1}_vs_{t2}"] = {
                        'avg_similarity': float(avg_similarity),
                        'std_similarity': float(np.std(similarities)),
                        'sample_size': len(similarities)
                    }
        
        return overlaps


def main():
    """主程序入口"""
    print("=" * 60)
    print("IEDBAS论文研究 - 第二步：招聘JD数据采集（修复版）")
    print("=" * 60)
    
    # 初始化配置
    config = Config()
    print(f"\n[配置信息]")
    print(f"基础目录: {config.BASE_DIR}")
    print(f"数据目录: {config.DATA_DIR}")
    print(f"研究时间范围: {config.START_DATE} 至 {config.END_DATE}")
    
    # 初始化JD采集器
    jd_crawler = JDCrawler(config)
    
    # 1. 生成所有JD数据
    print("\n[1/4] 生成招聘JD数据...")
    all_jds, monthly_stats = jd_crawler.generate_all_jds()
    
    # 保存原始JD数据
    jd_file = jd_crawler.save_raw_data('job_descriptions.json', {
        'generated_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'total_jds': len(all_jds),
        'jds': all_jds
    })
    
    # 2. 保存月度统计
    print("\n[2/4] 保存月度统计...")
    stats_file = jd_crawler.save_raw_data('jd_monthly_stats.json', {
        'monthly_stats': monthly_stats,
        'total_by_type': {
            'traditional': sum(1 for j in all_jds if j['job_type'] == 'traditional'),
            'ai_enhanced': sum(1 for j in all_jds if j['job_type'] == 'ai_enhanced'),
            'transfer': sum(1 for j in all_jds if j['job_type'] == 'transfer')
        }
    })
    
    # 3. 技能分析
    print("\n[3/4] 技能词频分析...")
    skill_analysis = jd_crawler.extract_skills_from_jds(all_jds)
    skill_file = jd_crawler.save_raw_data('skill_analysis.json', skill_analysis)
    
    # 4. 计算技能重叠度（用于竞争系数α的估计）
    print("\n[4/4] 计算技能重叠度...")
    overlaps = jd_crawler.calculate_skill_overlap(all_jds)
    overlap_file = jd_crawler.save_raw_data('skill_overlaps.json', overlaps)
    
    # 5. 输出统计信息
    print("\n" + "=" * 40)
    print("数据统计摘要")
    print("=" * 40)
    
    print(f"\n总JD数量: {len(all_jds)}")
    print(f"\n按年份分布:")
    for year in [2023, 2024, 2025]:
        year_count = sum(1 for j in all_jds if j['post_date'].startswith(str(year)))
        print(f"  {year}年: {year_count}条")
    
    print(f"\n按职位类型分布:")
    type_total = {
        'traditional': sum(1 for j in all_jds if j['job_type'] == 'traditional'),
        'ai_enhanced': sum(1 for j in all_jds if j['job_type'] == 'ai_enhanced'),
        'transfer': sum(1 for j in all_jds if j['job_type'] == 'transfer')
    }
    for job_type, count in type_total.items():
        pct = count / len(all_jds) * 100
        print(f"  {job_type}: {count}条 ({pct:.1f}%)")
    
    print(f"\n技能重叠度分析（用于竞争系数α估计）:")
    for pair, metrics in overlaps.items():
        print(f"  {pair}:")
        print(f"    平均Jaccard相似度: {metrics['avg_similarity']:.3f}")
        print(f"    标准差: {metrics['std_similarity']:.3f}")
    
    print(f"\n热门技能TOP10:")
    top_skills = list(skill_analysis['total'].items())[:10]
    for skill, count in top_skills:
        print(f"  {skill}: {count}次")
    
    print("\n" + "=" * 60)
    print("第二步完成！")
    print("已生成文件:")
    print(f"  - {os.path.basename(jd_file)} (原始JD数据)")
    print(f"  - {os.path.basename(stats_file)} (月度统计)")
    print(f"  - {os.path.basename(skill_file)} (技能分析)")
    print(f"  - {os.path.basename(overlap_file)} (技能重叠度)")
    print("\n下一步: 运行 step03_lambda_index.py 合成技术冲击指数 λ(t)")
    print("=" * 60)


if __name__ == "__main__":
    main()