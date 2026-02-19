#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
IEDBAS论文：基于Lotka-Volterra模型的AI视频生成技术对剪辑师职业生态影响研究
第三步：合成技术冲击指数 λ(t)（修复版）
作者：Your Name
日期：2024
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from scipy import stats, optimize
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# 添加父目录到路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
try:
    from step01_data_collection_setup_fixed_v2 import Config, DataCollector
except ImportError:
    class Config:
        BASE_DIR = os.path.dirname(os.path.abspath(__file__))
        DATA_DIR = os.path.join(BASE_DIR, 'data')
        RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw')
        PROCESSED_DATA_DIR = os.path.join(DATA_DIR, 'processed')
        START_DATE = '2023-01-01'
        END_DATE = '2025-12-31'
    
    class DataCollector:
        def __init__(self, config):
            self.config = config
            self._create_directories()
        
        def _create_directories(self):
            for dir_path in [self.config.RAW_DATA_DIR, self.config.PROCESSED_DATA_DIR]:
                if not os.path.exists(dir_path):
                    os.makedirs(dir_path)
        
        def save_raw_data(self, filename, data):
            filepath = os.path.join(self.config.PROCESSED_DATA_DIR, filename)
            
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
                    # 处理函数对象（不保存）
                    if callable(obj):
                        return None
                    return super().default(obj)
            
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2, cls=CustomJSONEncoder)
            print(f"数据已保存: {filepath}")
            return filepath
        
        def load_raw_data(self, filename):
            filepath = os.path.join(self.config.RAW_DATA_DIR, filename)
            if os.path.exists(filepath):
                with open(filepath, 'r', encoding='utf-8') as f:
                    return json.load(f)
            return None


class LambdaIndexCalculator(DataCollector):
    """技术冲击指数 λ(t) 计算器"""
    
    def __init__(self, config):
        super().__init__(config)
        
        # 关键事件时间点
        self.key_events = [
            {
                'name': 'Sora发布',
                'date': '2024-02-15',
                'impact': 1.0,  # 基准冲击强度
                'category': 'major'
            },
            {
                'name': '可灵AI发布',
                'date': '2024-06-15',
                'impact': 0.8,
                'category': 'major'
            },
            {
                'name': 'Runway Gen-2发布',
                'date': '2023-03-20',
                'impact': 0.4,
                'category': 'minor'
            },
            {
                'name': 'Pika 1.0发布',
                'date': '2023-11-29',
                'impact': 0.5,
                'category': 'minor'
            },
            {
                'name': 'Stable Video Diffusion发布',
                'date': '2023-11-21',
                'impact': 0.5,
                'category': 'minor'
            },
            {
                'name': 'OpenAI发布Sora技术报告',
                'date': '2024-02-16',
                'impact': 0.6,
                'category': 'follow_up'
            },
            {
                'name': '可灵AI开放公测',
                'date': '2024-07-15',
                'impact': 0.5,
                'category': 'follow_up'
            },
            {
                'name': 'Sora开放API',
                'date': '2024-09-15',
                'impact': 0.7,
                'category': 'major'
            },
            {
                'name': '国内大厂跟进视频生成',
                'date': '2024-08-01',
                'impact': 0.4,
                'category': 'trend'
            },
            {
                'name': 'AI视频生成成本大幅下降',
                'date': '2025-03-15',
                'impact': 0.6,
                'category': 'trend'
            }
        ]
        
        # 各指标的权重
        self.weights = {
            'google_trends': 0.35,      # 公众关注度
            'arxiv_papers': 0.30,        # 学术研究热度
            'news_coverage': 0.20,        # 媒体报道
            'event_impact': 0.15          # 关键事件
        }
    
    def load_google_trends(self):
        """加载Google Trends数据"""
        trends_file = os.path.join(self.config.RAW_DATA_DIR, 'google_trends_tech_impact.json')
        if not os.path.exists(trends_file):
            print("警告: Google Trends数据不存在，使用模拟数据")
            return self._generate_mock_trends()
        
        with open(trends_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 转换为DataFrame
        df = pd.DataFrame(data['data']).T
        df.index = pd.to_datetime(df.index)
        df = df.sort_index()
        
        # 计算综合趋势（多个关键词的加权平均）
        keywords = data['keywords']
        # 为不同关键词分配权重
        kw_weights = {}
        for kw in keywords:
            if 'Sora' in kw:
                kw_weights[kw] = 0.5
            elif '可灵' in kw:
                kw_weights[kw] = 0.3
            elif 'AI视频' in kw:
                kw_weights[kw] = 0.2
            else:
                kw_weights[kw] = 0.1
        
        # 归一化权重
        total_weight = sum(kw_weights.values())
        if total_weight > 0:
            kw_weights = {k: v/total_weight for k, v in kw_weights.items()}
        
        # 计算加权平均
        df['composite'] = 0
        for kw in keywords:
            if kw in df.columns:
                df['composite'] += df[kw] * kw_weights.get(kw, 0)
        
        # 重采样为月度数据
        monthly = df['composite'].resample('M').mean()
        
        return monthly
    
    def _generate_mock_trends(self):
        """生成模拟趋势数据（如果没有真实数据）"""
        print("生成模拟Google Trends数据...")
        
        start_date = datetime.strptime(self.config.START_DATE, '%Y-%m-%d')
        end_date = datetime.strptime(self.config.END_DATE, '%Y-%m-%d')
        
        # 生成月度日期
        dates = pd.date_range(start=start_date, end=end_date, freq='M')
        
        # 基础趋势
        t = np.arange(len(dates))
        
        # Sora效应（2024年2月后指数增长）
        sora_date = datetime(2024, 2, 15)
        sora_idx = max(0, (sora_date.year - start_date.year) * 12 + sora_date.month - start_date.month)
        
        trends = np.zeros(len(dates))
        for i, date in enumerate(dates):
            # 基础值
            base = 20 + 5 * np.sin(i / 6)
            
            # Sora效应
            if i >= sora_idx:
                days_since = (date - sora_date).days
                sora_effect = 40 * (1 - np.exp(-days_since / 180))
            else:
                sora_effect = 0
            
            # 可灵效应
            keling_date = datetime(2024, 6, 15)
            keling_idx = max(0, (keling_date.year - start_date.year) * 12 + keling_date.month - start_date.month)
            if i >= keling_idx:
                days_since = (date - keling_date).days
                keling_effect = 25 * (1 - np.exp(-days_since / 150))
            else:
                keling_effect = 0
            
            trends[i] = base + sora_effect + keling_effect + np.random.normal(0, 3)
        
        # 确保在0-100范围
        trends = np.clip(trends, 0, 100)
        
        return pd.Series(trends, index=dates, name='composite')
    
    def load_arxiv_data(self):
        """加载ArXiv论文数据"""
        arxiv_file = os.path.join(self.config.RAW_DATA_DIR, 'arxiv_papers.json')
        if not os.path.exists(arxiv_file):
            print("警告: ArXiv数据不存在，使用模拟数据")
            return self._generate_mock_arxiv()
        
        with open(arxiv_file, 'r', encoding='utf-8') as f:
            papers = json.load(f)
        
        # 转换为DataFrame
        df = pd.DataFrame(papers)
        df['published'] = pd.to_datetime(df['published'])
        
        # 按月份统计论文数量
        monthly_counts = df.set_index('published').resample('M').size()
        
        # 按关键词加权
        kw_weights = {
            'Sora': 1.5,
            'video generation': 1.0,
            'AI视频': 1.2,
            '可灵AI': 1.3
        }
        
        weighted_counts = pd.Series(0, index=monthly_counts.index)
        for kw, weight in kw_weights.items():
            kw_papers = df[df['keyword'] == kw]
            kw_monthly = kw_papers.set_index('published').resample('M').size()
            weighted_counts = weighted_counts.add(kw_monthly * weight, fill_value=0)
        
        return weighted_counts
    
    def _generate_mock_arxiv(self):
        """生成模拟ArXiv数据"""
        print("生成模拟ArXiv论文数据...")
        
        start_date = datetime.strptime(self.config.START_DATE, '%Y-%m-%d')
        end_date = datetime.strptime(self.config.END_DATE, '%Y-%m-%d')
        
        dates = pd.date_range(start=start_date, end=end_date, freq='M')
        
        # 论文数量：指数增长 + 事件冲击
        t = np.arange(len(dates))
        
        # 基础增长
        base = 5 + 0.5 * t
        
        # Sora冲击
        sora_idx = 14  # 2024年2月
        sora_effect = np.zeros(len(dates))
        if sora_idx < len(dates):
            sora_effect[sora_idx:] = 15 * (1 - np.exp(-np.arange(len(dates)-sora_idx) / 3))
        
        # 可灵冲击
        keling_idx = 18  # 2024年6月
        keling_effect = np.zeros(len(dates))
        if keling_idx < len(dates):
            keling_effect[keling_idx:] = 10 * (1 - np.exp(-np.arange(len(dates)-keling_idx) / 4))
        
        counts = base + sora_effect + keling_effect + np.random.poisson(2, len(dates))
        counts = np.maximum(0, counts).astype(int)
        
        return pd.Series(counts, index=dates)
    
    def load_news_data(self):
        """生成模拟媒体报道数据"""
        print("生成模拟媒体报道数据...")
        
        start_date = datetime.strptime(self.config.START_DATE, '%Y-%m-%d')
        end_date = datetime.strptime(self.config.END_DATE, '%Y-%m-%d')
        
        dates = pd.date_range(start=start_date, end=end_date, freq='M')
        
        # 媒体报道量
        t = np.arange(len(dates))
        
        # 基础媒体报道
        base = 10 + 2 * t
        
        # 事件冲击
        news_counts = base.copy()
        
        # 为每个关键事件添加冲击
        for event in self.key_events:
            event_date = datetime.strptime(event['date'], '%Y-%m-%d')
            if event_date < start_date or event_date > end_date:
                continue
            
            # 找到最近的月份索引
            month_idx = (event_date.year - start_date.year) * 12 + event_date.month - start_date.month
            if 0 <= month_idx < len(dates):
                # 事件当月增加报道
                news_counts[month_idx] += 30 * event['impact']
                # 后续1-2个月仍有影响
                if month_idx + 1 < len(dates):
                    news_counts[month_idx + 1] += 15 * event['impact']
                if month_idx + 2 < len(dates):
                    news_counts[month_idx + 2] += 5 * event['impact']
        
        # 添加随机噪声
        news_counts += np.random.poisson(5, len(dates))
        
        return pd.Series(news_counts, index=dates)
    
    def calculate_event_impact(self, dates):
        """计算关键事件冲击"""
        impact_series = pd.Series(0, index=dates)
        
        for event in self.key_events:
            event_date = datetime.strptime(event['date'], '%Y-%m-%d')
            
            # 计算事件后的衰减影响
            for i, date in enumerate(dates):
                days_diff = (date - event_date).days
                if days_diff >= 0:
                    # 指数衰减
                    decay = np.exp(-days_diff / 90)  # 90天半衰期
                    impact = event['impact'] * decay
                    impact_series.iloc[i] += impact
        
        return impact_series
    
    def normalize_series(self, series):
        """将序列归一化到[0,1]区间"""
        if series.max() == series.min():
            return pd.Series(0.5, index=series.index)
        return (series - series.min()) / (series.max() - series.min())
    
    def calculate_lambda(self, method='weighted'):
        """
        计算技术冲击指数 λ(t)
        
        参数:
        method: 'weighted' - 加权平均
                'pca' - 主成分分析
                'minmax' - 取各指标最大值
        """
        print(f"\n计算技术冲击指数 λ(t) [方法: {method}]...")
        
        # 1. 加载或生成各指标
        print("加载Google Trends数据...")
        trends = self.load_google_trends()
        
        print("加载ArXiv论文数据...")
        arxiv = self.load_arxiv_data()
        
        print("生成媒体报道数据...")
        news = self.load_news_data()
        
        # 确保所有序列有相同的索引
        all_dates = trends.index.union(arxiv.index).union(news.index)
        all_dates = pd.date_range(start=all_dates.min(), end=all_dates.max(), freq='M')
        
        trends = trends.reindex(all_dates, fill_value=0)
        arxiv = arxiv.reindex(all_dates, fill_value=0)
        news = news.reindex(all_dates, fill_value=0)
        
        # 2. 计算事件冲击
        event_impact = self.calculate_event_impact(all_dates)
        
        # 3. 归一化各指标
        trends_norm = self.normalize_series(trends)
        arxiv_norm = self.normalize_series(arxiv)
        news_norm = self.normalize_series(news)
        event_norm = self.normalize_series(event_impact)
        
        # 4. 合成λ(t)
        if method == 'weighted':
            # 加权平均
            lambda_t = (
                self.weights['google_trends'] * trends_norm +
                self.weights['arxiv_papers'] * arxiv_norm +
                self.weights['news_coverage'] * news_norm +
                self.weights['event_impact'] * event_norm
            )
        elif method == 'pca':
            # 主成分分析
            from sklearn.decomposition import PCA
            
            X = np.column_stack([trends_norm, arxiv_norm, news_norm, event_norm])
            pca = PCA(n_components=1)
            lambda_t = pca.fit_transform(X).flatten()
            lambda_t = pd.Series(lambda_t, index=all_dates)
            lambda_t = self.normalize_series(lambda_t)
            
            print(f"PCA第一主成分方差解释率: {pca.explained_variance_ratio_[0]:.3f}")
            
        else:  # minmax
            # 取各指标最大值
            max_df = pd.DataFrame({
                'trends': trends_norm,
                'arxiv': arxiv_norm,
                'news': news_norm,
                'event': event_norm
            })
            lambda_t = max_df.max(axis=1)
        
        # 5. 创建结果DataFrame
        result_df = pd.DataFrame({
            'date': all_dates.strftime('%Y-%m-%d'),
            'google_trends': trends.values.tolist(),
            'google_trends_norm': trends_norm.values.tolist(),
            'arxiv_papers': arxiv.values.tolist(),
            'arxiv_papers_norm': arxiv_norm.values.tolist(),
            'news_coverage': news.values.tolist(),
            'news_coverage_norm': news_norm.values.tolist(),
            'event_impact': event_impact.values.tolist(),
            'event_impact_norm': event_norm.values.tolist(),
            'lambda': lambda_t.values.tolist()
        })
        
        # 添加事件标记
        result_df['is_event_month'] = False
        for event in self.key_events:
            event_date = datetime.strptime(event['date'], '%Y-%m-%d')
            event_month = event_date.strftime('%Y-%m')
            result_df.loc[result_df['date'].str.startswith(event_month), 'is_event_month'] = True
        
        return result_df
    
    def fit_lambda_function(self, lambda_series):
        """拟合λ(t)的函数形式（返回可序列化的结果）"""
        # 将日期转换为数值（从起始日期开始的天数）
        start_date = lambda_series.index[0]
        t = np.array([(date - start_date).days for date in lambda_series.index])
        y = lambda_series.values
        
        # 归一化t到[0,1]范围
        t_norm = t / t.max()
        
        results = {}
        
        # 1. 线性拟合
        try:
            coeffs = np.polyfit(t_norm, y, 1)
            y_pred = np.polyval(coeffs, t_norm)
            ss_res = np.sum((y - y_pred) ** 2)
            ss_tot = np.sum((y - np.mean(y)) ** 2)
            r2 = 1 - (ss_res / ss_tot)
            
            results['linear'] = {
                'params': coeffs.tolist(),
                'r2': float(r2),
                'equation': f"λ(t) = {coeffs[0]:.4f} * t + {coeffs[1]:.4f}"
            }
        except Exception as e:
            print(f"线性拟合失败: {e}")
        
        # 2. 指数拟合
        try:
            from scipy.optimize import curve_fit
            def exp_func(t, a, b, c):
                return a + b * np.exp(c * t)
            
            popt, _ = curve_fit(exp_func, t_norm, y, p0=[0, 0.1, 5], maxfev=5000)
            y_pred = exp_func(t_norm, *popt)
            ss_res = np.sum((y - y_pred) ** 2)
            ss_tot = np.sum((y - np.mean(y)) ** 2)
            r2 = 1 - (ss_res / ss_tot)
            
            results['exponential'] = {
                'params': popt.tolist(),
                'r2': float(r2),
                'equation': f"λ(t) = {popt[0]:.4f} + {popt[1]:.4f} * exp({popt[2]:.4f} * t)"
            }
        except Exception as e:
            print(f"指数拟合失败: {e}")
        
        # 3. 逻辑斯蒂拟合
        try:
            def logistic_func(t, a, b, c, d):
                return a / (1 + np.exp(-b * (t - c))) + d
            
            popt, _ = curve_fit(logistic_func, t_norm, y, p0=[1, 10, 0.5, 0], maxfev=5000)
            y_pred = logistic_func(t_norm, *popt)
            ss_res = np.sum((y - y_pred) ** 2)
            ss_tot = np.sum((y - np.mean(y)) ** 2)
            r2 = 1 - (ss_res / ss_tot)
            
            results['logistic'] = {
                'params': popt.tolist(),
                'r2': float(r2),
                'equation': f"λ(t) = {popt[0]:.4f} / (1 + exp(-{popt[1]:.4f} * (t - {popt[2]:.4f}))) + {popt[3]:.4f}"
            }
        except Exception as e:
            print(f"逻辑斯蒂拟合失败: {e}")
        
        # 4. 多项式拟合（3次）
        try:
            coeffs = np.polyfit(t_norm, y, 3)
            y_pred = np.polyval(coeffs, t_norm)
            ss_res = np.sum((y - y_pred) ** 2)
            ss_tot = np.sum((y - np.mean(y)) ** 2)
            r2 = 1 - (ss_res / ss_tot)
            
            results['polynomial'] = {
                'params': coeffs.tolist(),
                'r2': float(r2),
                'equation': f"λ(t) = {coeffs[0]:.4f}*t³ + {coeffs[1]:.4f}*t² + {coeffs[2]:.4f}*t + {coeffs[3]:.4f}"
            }
        except Exception as e:
            print(f"多项式拟合失败: {e}")
        
        return results
    
    def plot_lambda(self, lambda_df, save=True):
        """绘制λ(t)曲线"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 转换日期
        dates = pd.to_datetime(lambda_df['date'])
        
        # 1. λ(t)主图
        ax1 = axes[0, 0]
        ax1.plot(dates, lambda_df['lambda'], 'b-', linewidth=2, label='λ(t)')
        
        # 标记关键事件
        event_dates = dates[lambda_df['is_event_month']]
        for date in event_dates:
            ax1.axvline(x=date, color='r', linestyle='--', alpha=0.3)
        
        ax1.set_xlabel('日期')
        ax1.set_ylabel('λ(t)')
        ax1.set_title('技术冲击指数 λ(t) 演化曲线')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        
        # 2. 各指标贡献
        ax2 = axes[0, 1]
        ax2.stackplot(dates, 
                      lambda_df['google_trends_norm'],
                      lambda_df['arxiv_papers_norm'],
                      lambda_df['news_coverage_norm'],
                      lambda_df['event_impact_norm'],
                      labels=['Google Trends', 'ArXiv论文', '媒体报道', '关键事件'],
                      alpha=0.8)
        ax2.set_xlabel('日期')
        ax2.set_ylabel('归一化值')
        ax2.set_title('各指标对λ(t)的贡献')
        ax2.legend(loc='upper left')
        ax2.grid(True, alpha=0.3)
        
        # 3. 原始指标对比
        ax3 = axes[1, 0]
        ax3.plot(dates, lambda_df['google_trends'], label='Google Trends', alpha=0.7)
        ax3.plot(dates, lambda_df['arxiv_papers'], label='ArXiv论文', alpha=0.7)
        ax3.plot(dates, lambda_df['news_coverage'], label='媒体报道', alpha=0.7)
        ax3.set_xlabel('日期')
        ax3.set_ylabel('原始值')
        ax3.set_title('各指标原始值')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. 分布直方图
        ax4 = axes[1, 1]
        ax4.hist(lambda_df['lambda'], bins=20, edgecolor='black', alpha=0.7)
        ax4.set_xlabel('λ(t)')
        ax4.set_ylabel('频次')
        ax4.set_title('λ(t)分布直方图')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save:
            plot_file = os.path.join(self.config.PROCESSED_DATA_DIR, 'lambda_plot.png')
            plt.savefig(plot_file, dpi=300, bbox_inches='tight')
            print(f"图表已保存: {plot_file}")
        
        plt.show()
        
        return fig


def main():
    """主程序入口"""
    print("=" * 60)
    print("IEDBAS论文研究 - 第三步：技术冲击指数 λ(t) 合成（修复版）")
    print("=" * 60)
    
    # 初始化配置
    config = Config()
    calculator = LambdaIndexCalculator(config)
    
    # 1. 计算λ(t)（使用加权平均方法）
    print("\n[1/4] 计算技术冲击指数...")
    lambda_df = calculator.calculate_lambda(method='weighted')
    
    # 保存结果
    lambda_file = calculator.save_raw_data('lambda_index.json', 
                                           lambda_df.to_dict(orient='records'))
    
    # 2. 拟合函数形式
    print("\n[2/4] 拟合λ(t)函数形式...")
    lambda_series = pd.Series(
        lambda_df['lambda'].values, 
        index=pd.to_datetime(lambda_df['date'])
    )
    fit_results = calculator.fit_lambda_function(lambda_series)
    
    fit_file = calculator.save_raw_data('lambda_fit_results.json', fit_results)
    
    # 3. 绘制图表
    print("\n[3/4] 绘制λ(t)图表...")
    fig = calculator.plot_lambda(lambda_df, save=True)
    
    # 4. 输出统计信息
    print("\n[4/4] λ(t)统计信息")
    print("=" * 40)
    
    print(f"\n时间范围: {lambda_df['date'].min()} 至 {lambda_df['date'].max()}")
    print(f"数据点数: {len(lambda_df)}")
    print(f"\nλ(t)统计:")
    print(f"  均值: {np.mean(lambda_df['lambda']):.3f}")
    print(f"  标准差: {np.std(lambda_df['lambda']):.3f}")
    print(f"  最小值: {np.min(lambda_df['lambda']):.3f}")
    print(f"  最大值: {np.max(lambda_df['lambda']):.3f}")
    
    # 关键事件时刻的λ值
    print(f"\n关键事件时刻λ值:")
    event_months = lambda_df[lambda_df['is_event_month']]
    for _, row in event_months.iterrows():
        print(f"  {row['date']}: λ = {row['lambda']:.3f}")
    
    print(f"\n函数拟合结果 (R²):")
    best_fit = None
    best_r2 = -1
    for name, result in fit_results.items():
        print(f"  {name}: R² = {result['r2']:.4f}  {result.get('equation', '')}")
        if result['r2'] > best_r2:
            best_r2 = result['r2']
            best_fit = name
    
    # 输出用于论文的参数
    print("\n" + "=" * 40)
    print("用于Lotka-Volterra模型的λ(t)参数")
    print("=" * 40)
    
    # 提取关键参数
    lambda_params = {
        'method': 'weighted_average',
        'weights': calculator.weights,
        'base_lambda': float(lambda_df['lambda'].iloc[0]),
        'final_lambda': float(lambda_df['lambda'].iloc[-1]),
        'growth_rate': (lambda_df['lambda'].iloc[-1] - lambda_df['lambda'].iloc[0]) / len(lambda_df),
        'best_fit': best_fit,
        'best_r2': float(best_r2)
    }
    
    print(f"\n基期λ(2023-01): {lambda_params['base_lambda']:.3f}")
    print(f"末期λ(2025-12): {lambda_params['final_lambda']:.3f}")
    print(f"平均月增长率: {lambda_params['growth_rate']:.4f}")
    print(f"最佳拟合函数: {lambda_params['best_fit']} (R² = {lambda_params['best_r2']:.4f})")
    
    # 保存参数
    params_file = calculator.save_raw_data('lambda_parameters.json', lambda_params)
    
    print("\n" + "=" * 60)
    print("第三步完成！")
    print("已生成文件:")
    print(f"  - {os.path.basename(lambda_file)} (λ(t)时间序列)")
    print(f"  - {os.path.basename(fit_file)} (函数拟合结果)")
    print(f"  - lambda_plot.png (λ(t)曲线图)")
    print(f"  - {os.path.basename(params_file)} (模型参数)")
    print("\n下一步: 运行 step04_lv_model.py 执行Lotka-Volterra模型模拟")
    print("=" * 60)


if __name__ == "__main__":
    main()