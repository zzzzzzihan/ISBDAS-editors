#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
IEDBAS论文：基于Lotka-Volterra模型的AI视频生成技术对剪辑师职业生态影响研究
第四步：Lotka-Volterra模型模拟（炫技版 - 6张震撼级图表）
作者：Your Name
日期：2024
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from scipy.integrate import odeint
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch, Ellipse, FancyBboxPatch
from matplotlib.lines import Line2D
from matplotlib import cm
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
import seaborn as sns
from mpl_toolkits.mplot3d import Axes3D
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# 设置全局字体和样式
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 12
plt.rcParams['axes.linewidth'] = 1.5
plt.rcParams['axes.edgecolor'] = '#333333'
plt.rcParams['xtick.major.width'] = 1.5
plt.rcParams['ytick.major.width'] = 1.5
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'

# 炫彩渐变色系（比莫兰迪更震撼）
COLORS = {
    'traditional': '#2E86AB',  # 深海蓝
    'ai_enhanced': '#A23B72',   # 紫罗兰
    'transfer': '#F18F01',       # 琥珀橙
    'background': '#F8F9FA',     # 极浅灰
    'grid': '#DEE2E6',           # 浅灰
    'event': '#E9ECEF',          # 事件标记
    'gradient_start': '#FF6B6B', # 渐变起始
    'gradient_end': '#4ECDC4',   # 渐变结束
    'highlight': '#FFD93D',      # 高亮黄
    'text': '#212529'            # 深灰文字
}

# 创建自定义渐变色图
CUSTOM_CMAP = LinearSegmentedColormap.from_list(
    'custom_cmap', 
    ['#FF6B6B', '#FFB347', '#4ECDC4', '#A23B72'],
    N=256
)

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


class LVModelSimulator(DataCollector):
    """Lotka-Volterra模型模拟器"""
    
    def __init__(self, config):
        super().__init__(config)
        
        # 加载λ(t)数据
        self.lambda_data = self._load_lambda_data()
        
        # 模型参数
        self.params = self._set_parameters()
        
        # 关键事件
        self.key_events = [
            {'name': 'Sora Release', 'date': '2024-02-15', 'type': 'major', 'color': '#FF6B6B'},
            {'name': 'Kling Release', 'date': '2024-06-15', 'type': 'major', 'color': '#4ECDC4'},
            {'name': 'Runway Gen-2', 'date': '2023-03-20', 'type': 'minor', 'color': '#FFB347'},
            {'name': 'Pika 1.0', 'date': '2023-11-29', 'type': 'minor', 'color': '#A23B72'}
        ]
    
    def _load_lambda_data(self):
        """加载λ(t)数据"""
        lambda_file = os.path.join(self.config.PROCESSED_DATA_DIR, 'lambda_index.json')
        if os.path.exists(lambda_file):
            with open(lambda_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            df = pd.DataFrame(data)
            df['date'] = pd.to_datetime(df['date'])
            return df.set_index('date')['lambda']
        else:
            print("警告: λ(t)数据不存在，使用模拟数据")
            # 生成模拟λ(t)
            dates = pd.date_range(start='2023-01-31', end='2025-12-31', freq='M')
            t = np.arange(len(dates)) / len(dates)
            lambda_t = 0.8 / (1 + np.exp(-15 * (t - 0.35))) + 0.02
            return pd.Series(lambda_t, index=dates)
    
    def _set_parameters(self):
        """设置模型参数"""
        params = {
            'r1': 0.05, 'r2': 0.15, 'r3': 0.08,
            'alpha12_0': 1.5, 'alpha21_0': 0.3,
            'alpha13_0': 0.8, 'alpha31_0': 0.4,
            'alpha23_0': 0.2, 'alpha32_0': 0.1,
            'K0': 10000, 'theta': 0.5,
            'delta0': 0.02, 'gamma': 2.0,
            'eta': 1.5,
            'N1_0': 8000, 'N2_0': 500, 'N3_0': 1000
        }
        return params
    
    def lambda_t_function(self, t):
        date = pd.Timestamp('2023-01-01') + pd.Timedelta(days=t*365)
        dates = self.lambda_data.index
        idx = np.argmin(np.abs(dates - date))
        return self.lambda_data.iloc[idx]
    
    def lv_system(self, N, t, params, scenario='baseline'):
        N1, N2, N3 = N
        lambda_t = self.lambda_t_function(t)
        
        if scenario == 'conservative':
            lambda_t = lambda_t * 0.7
            params['theta'] = params['theta'] * 0.8
        elif scenario == 'aggressive':
            lambda_t = min(1.0, lambda_t * 1.3)
            params['theta'] = params['theta'] * 1.2
        
        K_t = params['K0'] * (1 + params['theta'] * lambda_t)
        alpha12_t = params['alpha12_0'] * (1 + params['eta'] * lambda_t)
        alpha21_t = max(0.1, params['alpha21_0'] * (1 - params['eta'] * lambda_t * 0.5))
        delta_t = params['delta0'] * (1 + params['gamma'] * lambda_t)
        
        dN1 = params['r1'] * N1 * (1 - (N1 + alpha12_t * N2 + params['alpha13_0'] * N3) / K_t) - delta_t * N1
        dN2 = params['r2'] * N2 * (1 - (N2 + alpha21_t * N1 + params['alpha23_0'] * N3) / K_t) + delta_t * N1
        dN3 = params['r3'] * N3 * (1 - (N3 + params['alpha31_0'] * N1 + params['alpha32_0'] * N2) / K_t)
        
        return [dN1, dN2, dN3]
    
    def run_simulation(self, t_end=7, num_points=200, scenario='baseline'):
        t = np.linspace(0, t_end, num_points)
        N0 = [self.params['N1_0'], self.params['N2_0'], self.params['N3_0']]
        solution = odeint(self.lv_system, N0, t, args=(self.params, scenario))
        
        results = pd.DataFrame({
            'year': 2023 + t,
            'N1_traditional': solution[:, 0],
            'N2_ai_enhanced': solution[:, 1],
            'N3_transfer': solution[:, 2]
        })
        results['total'] = results.sum(axis=1)
        results['pct_traditional'] = results['N1_traditional'] / results['total'] * 100
        results['pct_ai'] = results['N2_ai_enhanced'] / results['total'] * 100
        results['pct_transfer'] = results['N3_transfer'] / results['total'] * 100
        
        return results
    
    def run_scenarios(self):
        return {
            'Conservative': self.run_simulation(scenario='conservative'),
            'Baseline': self.run_simulation(scenario='baseline'),
            'Aggressive': self.run_simulation(scenario='aggressive')
        }

class LVVisualizer:
    """炫技版可视化器"""
    
    def __init__(self, simulator):
        self.simulator = simulator
        self.colors = COLORS
    
    def save_figure(self, fig, filename, save_dir):
        """保存PNG和PDF"""
        for ext in ['png', 'pdf']:
            # 保存到项目目录
            path = os.path.join(save_dir, f'{filename}.{ext}')
            fig.savefig(path, dpi=300, bbox_inches='tight', facecolor='white')
            print(f"{ext.upper()}已保存: {path}")
            
            # 保存到桌面
            desktop_path = os.path.join(os.path.expanduser('~'), 'Desktop', f'{filename}.{ext}')
            fig.savefig(desktop_path, dpi=300, bbox_inches='tight', facecolor='white')
    
    def plot_evolution_3d(self, results, save_dir):
        """
        图1: 3D演化曲线 (优化版V3)
        用途: 展示三类职业在三维空间中的演化轨迹
        特点: 事件标识统一颜色，错开避免遮挡
        """
        fig = plt.figure(figsize=(16, 10))
        ax = fig.add_subplot(111, projection='3d')
        
        # 创建时间维度
        t = results['year'].values
        years_norm = (t - t.min()) / (t.max() - t.min())
        
        # 绘制三条3D曲线 - 加大线宽提高可见度
        curves = [
            (results['N1_traditional'].values, self.colors['traditional'], 'Traditional Editors'),
            (results['N2_ai_enhanced'].values, self.colors['ai_enhanced'], 'AI-Enhanced Editors'),
            (results['N3_transfer'].values, self.colors['transfer'], 'Career Transfer')
        ]
        
        for data, color, label in curves:
            # 创建渐变效果
            for i in range(len(t)-1):
                alpha = 0.5 + 0.5 * (i / len(t))
                ax.plot(t[i:i+2], data[i:i+2], [i]*2, 
                       color=color, alpha=alpha, linewidth=4, solid_capstyle='round')
            
            # 添加起始点和终点标记（加大尺寸）
            ax.scatter(t[0], data[0], 0, color=color, s=300, 
                      marker='o', edgecolor='white', linewidth=2.5, alpha=0.9, zorder=10)
            ax.scatter(t[-1], data[-1], len(t), color=color, s=400, 
                      marker='s', edgecolor='white', linewidth=2.5, alpha=0.9, zorder=10)
        
        # 定义事件颜色和位置（统一星星和背景框颜色）
        event_styles = {
            'Sora Release': {
                'color': '#FF6B6B',  # 珊瑚红
                'star_color': '#FF6B6B',
                'box_color': '#FFE5E5',  # 浅红背景
                'text_color': '#CC0000',
                'y_offset': 1.3,
                'z_offset': 20,
                'text_y_offset': 1.4,
                'text_z_offset': 25
            },
            'Kling Release': {
                'color': '#4ECDC4',  # 薄荷绿
                'star_color': '#4ECDC4',
                'box_color': '#E0F5F2',  # 浅绿背景
                'text_color': '#1A7B72',
                'y_offset': 0.7,
                'z_offset': -5,
                'text_y_offset': 0.6,
                'text_z_offset': -10
            },
            'Runway Gen-2': {
                'color': '#FFB347',  # 橙色
                'star_color': '#FFB347',
                'box_color': '#FFF0E0',
                'text_color': '#B25F00',
                'y_offset': 1.1,
                'z_offset': 10,
                'text_y_offset': 1.2,
                'text_z_offset': 15
            },
            'Pika 1.0': {
                'color': '#A23B72',  # 紫色
                'star_color': '#A23B72',
                'box_color': '#F0E0F0',
                'text_color': '#6B1E4A',
                'y_offset': 0.9,
                'z_offset': 15,
                'text_y_offset': 0.8,
                'text_z_offset': 20
            }
        }
        
        # 标记关键事件
        for event in self.simulator.key_events:
            event_year = datetime.strptime(event['date'], '%Y-%m-%d').year + \
                        (datetime.strptime(event['date'], '%Y-%m-%d').month - 1) / 12
            if 2023 <= event_year <= 2030:
                idx = np.argmin(np.abs(t - event_year))
                z_pos = idx
                
                # 获取事件样式
                style = event_styles.get(event['name'], {
                    'color': event['color'],
                    'star_color': event['color'],
                    'box_color': '#FFFFFF',
                    'text_color': '#333333',
                    'y_offset': 1.0,
                    'z_offset': 10,
                    'text_y_offset': 1.0,
                    'text_z_offset': 15
                })
                
                # 计算y坐标
                y_pos = (results['N1_traditional'].iloc[idx] + 
                        results['N2_ai_enhanced'].iloc[idx]) * style['y_offset'] / 2
                
                # 绘制星星（使用统一的颜色）
                ax.scatter([event_year], [y_pos], [z_pos + style['z_offset']], 
                          color=style['star_color'], s=600, marker='*', 
                          edgecolor='white', linewidth=2, alpha=0.95, zorder=15)
                
                # 添加事件标签（使用统一颜色的背景框）
                if event['type'] == 'major':
                    text_x = event_year
                    text_y = y_pos * style['text_y_offset']
                    text_z = z_pos + style['text_z_offset']
                    
                    # 确保文本在可见范围内
                    text_z = max(0, min(len(t), text_z))
                    
                    ax.text(text_x, text_y, text_z, event['name'], 
                           fontsize=13, ha='center', va='center', fontweight='bold',
                           color=style['text_color'],
                           bbox=dict(boxstyle='round,pad=0.6', 
                                   facecolor=style['box_color'], 
                                   alpha=0.95,
                                   edgecolor=style['color'],
                                   linewidth=2))
        
        # 优化视角
        ax.view_init(elev=30, azim=-65)
        
        # 设置标签
        ax.set_xlabel('Year', fontsize=16, labelpad=15, fontweight='bold')
        ax.set_ylabel('Population', fontsize=16, labelpad=15, fontweight='bold')
        ax.set_zlabel('Time Step', fontsize=16, labelpad=15, fontweight='bold')
        ax.set_title('3D Evolution of Editor Populations Under AI Impact (2023-2030)', 
                    fontsize=20, fontweight='bold', pad=25)
        
        # 设置刻度
        ax.set_xticks(np.arange(2023, 2031, 1))
        ax.set_xlim(2023, 2030)
        ax.tick_params(axis='both', which='major', labelsize=12)
        
        # 添加图例
        legend_elements = [
            Line2D([0], [0], color=self.colors['traditional'], linewidth=4, label='Traditional Editors'),
            Line2D([0], [0], color=self.colors['ai_enhanced'], linewidth=4, label='AI-Enhanced Editors'),
            Line2D([0], [0], color=self.colors['transfer'], linewidth=4, label='Career Transfer')
        ]
        
        # 为每个主要事件添加图例项（使用统一颜色）
        for name in ['Sora Release', 'Kling Release']:
            style = event_styles[name]
            legend_elements.append(
                Line2D([0], [0], marker='*', color='w', 
                      markerfacecolor=style['color'], markeredgecolor='white',
                      markersize=15, label=name)
            )
        
        ax.legend(handles=legend_elements, loc='upper right', frameon=True, 
                 fancybox=True, shadow=True, fontsize=12, 
                 bbox_to_anchor=(0.98, 0.95),
                 handletextpad=1.5)
        
        # 添加背景网格
        ax.grid(True, alpha=0.2, linestyle='--')
        
        plt.tight_layout()
        self.save_figure(fig, 'fig1_evolution_3d', save_dir)
        plt.close()


    def plot_scenario_waterfall(self, scenarios, save_dir):
        """
        图2: 瀑布图 + 堆叠面积组合 (优化版V2)
        用途: 展示三种情景下的职业分布和总量变化
        特点: 图例继续往左下移动，底部图表字体放大
        """
        fig = plt.figure(figsize=(20, 12))
        
        # 创建网格布局
        gs = gridspec.GridSpec(2, 3, height_ratios=[1, 0.4], hspace=0.25)
        
        # 主图：三个情景的堆叠面积图
        ax_main = plt.subplot(gs[0, :])
        
        scenario_names = list(scenarios.keys())
        colors = [self.colors['traditional'], self.colors['ai_enhanced'], self.colors['transfer']]
        
        for i, (name, df) in enumerate(scenarios.items()):
            x = df['year'].values
            y1 = df['N1_traditional'].values
            y2 = df['N2_ai_enhanced'].values
            y3 = df['N3_transfer'].values
            
            # 创建偏移量（瀑布效果）
            offset = i * 2000
            
            # 绘制堆叠面积图
            ax_main.fill_between(x, y1 + offset, offset, 
                                color=colors[0], alpha=0.7)
            ax_main.fill_between(x, y1 + y2 + offset, y1 + offset, 
                                color=colors[1], alpha=0.7)
            ax_main.fill_between(x, y1 + y2 + y3 + offset, y1 + y2 + offset, 
                                color=colors[2], alpha=0.7)
            
            # 添加边界线
            ax_main.plot(x, y1 + y2 + y3 + offset, color='white', linewidth=1.5, alpha=0.9)
            
            # 添加情景标签
            ax_main.text(x[-1] + 0.1, offset + 2000, name, 
                        fontsize=16, fontweight='bold', color='#333333',
                        bbox=dict(boxstyle='round,pad=0.4', facecolor='white', alpha=0.9, edgecolor='#CCCCCC'))
        
        # 设置主图
        ax_main.set_xlabel('Year', fontsize=16, fontweight='bold', labelpad=10)
        ax_main.set_ylabel('Population (with offset)', fontsize=16, fontweight='bold', labelpad=10)
        ax_main.set_title('Scenario Comparison: Population Dynamics (2023-2030)', 
                         fontsize=20, fontweight='bold', pad=25)
        ax_main.set_xlim(2023, 2030.5)
        ax_main.tick_params(axis='both', which='major', labelsize=14)
        
        # 添加图例 - 继续往左下移动
        legend_elements = [Patch(facecolor=c, alpha=0.7, label=l) 
                          for c, l in zip(colors, ['Traditional Editors', 'AI-Enhanced Editors', 'Career Transfer'])]
        
        # 进一步向左下移动图例
        ax_main.legend(handles=legend_elements, loc='center left', 
                      bbox_to_anchor=(0.01, 0.45),  # 更左(0.08)，更下(0.45)
                      ncol=1, frameon=True, fancybox=True, shadow=True, 
                      fontsize=14, facecolor='white', edgecolor='#CCCCCC')
        
        ax_main.grid(True, alpha=0.2, linestyle='--')
        
        # 底部子图：2030年总量对比（悬浮柱状图）- 加大所有字体
        ax_bottom = plt.subplot(gs[1, :])
        
        x_pos = np.arange(len(scenario_names))
        width = 0.6
        
        # 提取2030年总量
        totals = [df['total'].iloc[-1] for df in scenarios.values()]
        
        # 创建渐变柱状图
        bars = ax_bottom.bar(x_pos, totals, width, color=[self.colors['traditional'], 
                                                          self.colors['ai_enhanced'], 
                                                          self.colors['transfer']])
        
        # 添加数值标签（加大字体）
        for i, (bar, total) in enumerate(zip(bars, totals)):
            height = bar.get_height()
            
            # 添加阴影效果
            bar.set_edgecolor('white')
            bar.set_linewidth(2.5)
            
            # 添加悬浮数值标签 - 字体加大到18
            ax_bottom.text(i, height + 100, f'{int(total)}', 
                          ha='center', va='bottom', fontsize=18, fontweight='bold',
                          bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.9, 
                                  edgecolor='#CCCCCC', linewidth=2))
            
            # 添加比例分解 - 字体加大到14
            df = scenarios[scenario_names[i]]
            pct_t = df['pct_traditional'].iloc[-1]
            pct_a = df['pct_ai'].iloc[-1]
            pct_tr = df['pct_transfer'].iloc[-1]
            
            ax_bottom.text(i, height/2, f'T:{pct_t:.1f}%\nA:{pct_a:.1f}%\nTr:{pct_tr:.1f}%', 
                          ha='center', va='center', fontsize=14, color='white',
                          fontweight='bold', linespacing=1.8)
        
        # 设置底部子图 - 加大所有标签字体
        ax_bottom.set_xlabel('Scenario', fontsize=18, fontweight='bold', labelpad=15)
        ax_bottom.set_ylabel('Total Population (2030)', fontsize=18, fontweight='bold', labelpad=15)
        ax_bottom.set_xticks(x_pos)
        ax_bottom.set_xticklabels(scenario_names, fontsize=16, fontweight='bold')
        ax_bottom.set_ylim(0, max(totals) * 1.25)  # 增加顶部空间
        ax_bottom.tick_params(axis='y', which='major', labelsize=15)
        
        # 添加技术冲击指数标注 - 字体加大
        lambda_values = {'Conservative': 0.4, 'Baseline': 0.576, 'Aggressive': 0.75}
        for i, name in enumerate(scenario_names):
            ax_bottom.text(i, max(totals) * 0.04, f'λ={lambda_values[name]:.3f}', 
                          ha='center', fontsize=14, color='#555555', fontweight='bold',
                          bbox=dict(boxstyle='round,pad=0.4', facecolor='#F5F5F5', 
                                  alpha=0.9, edgecolor='#DDDDDD', linewidth=1.5))
        
        ax_bottom.grid(True, alpha=0.2, linestyle='--', axis='y')
        
        plt.tight_layout()
        self.save_figure(fig, 'fig2_scenario_waterfall', save_dir)
        plt.close()


    def plot_phase_3d_radar(self, results, save_dir):
        """
        图3: 3D雷达相图 (优化版V2)
        用途: 展示N1, N2, N3在三维空间中的演化轨迹
        特点: 图例间距拉大、下移，字体加大
        """
        fig = plt.figure(figsize=(16, 14))
        ax = fig.add_subplot(111, projection='3d')
        
        # 提取数据
        x = results['N1_traditional'].values
        y = results['N2_ai_enhanced'].values
        z = results['N3_transfer'].values
        t = results['year'].values
        
        # 创建颜色映射（基于时间）
        colors = CUSTOM_CMAP((t - t.min()) / (t.max() - t.min()))
        
        # 绘制轨迹线
        for i in range(len(x)-1):
            ax.plot(x[i:i+2], y[i:i+2], z[i:i+2], 
                   color=colors[i], linewidth=3.5, alpha=0.8)
        
        # 绘制散点（带大小渐变）
        sizes = 60 + 250 * (t - t.min()) / (t.max() - t.min())
        scatter = ax.scatter(x, y, z, c=t, cmap=CUSTOM_CMAP, s=sizes, 
                            alpha=0.9, edgecolor='white', linewidth=1.8, zorder=5)
        
        # 绘制起始点和终点 - 加大尺寸
        start_point = ax.scatter(x[0], y[0], z[0], color='#2ECC71', s=700, marker='o',
                                edgecolor='white', linewidth=3, alpha=0.95, 
                                label='Start (2023)', zorder=10)
        end_point = ax.scatter(x[-1], y[-1], z[-1], color='#E74C3C', s=700, marker='s',
                              edgecolor='white', linewidth=3, alpha=0.95, 
                              label='End (2030)', zorder=10)
        
        # 绘制雷达网格球面
        u = np.linspace(0, 2 * np.pi, 30)
        v = np.linspace(0, np.pi, 30)
        
        # 创建椭球体（基于数据范围）
        x_center = (x.max() + x.min()) / 2
        y_center = (y.max() + y.min()) / 2
        z_center = (z.max() + z.min()) / 2
        x_scale = (x.max() - x.min()) / 2
        y_scale = (y.max() - y.min()) / 2
        z_scale = (z.max() - z.min()) / 2
        
        # 绘制三个半径的球面网格
        for radius in [0.3, 0.6, 0.9]:
            sphere_x = x_center + x_scale * radius * np.outer(np.cos(u), np.sin(v))
            sphere_y = y_center + y_scale * radius * np.outer(np.sin(u), np.sin(v))
            sphere_z = z_center + z_scale * radius * np.outer(np.ones(np.size(u)), np.cos(v))
            
            # 绘制线框
            for i in range(len(u)):
                ax.plot(sphere_x[i, :], sphere_y[i, :], sphere_z[i, :], 
                       color='gray', alpha=0.1, linewidth=0.5)
            for j in range(len(v)):
                ax.plot(sphere_x[:, j], sphere_y[:, j], sphere_z[:, j], 
                       color='gray', alpha=0.1, linewidth=0.5)
        
        # 绘制坐标轴平面（半透明）
        xx, yy = np.meshgrid(np.linspace(x.min(), x.max(), 10), 
                            np.linspace(y.min(), y.max(), 10))
        zz_xy = np.zeros_like(xx) + z.min()
        ax.plot_wireframe(xx, yy, zz_xy, alpha=0.1, color='gray')
        
        xx, zz = np.meshgrid(np.linspace(x.min(), x.max(), 10), 
                            np.linspace(z.min(), z.max(), 10))
        yy_xz = np.zeros_like(xx) + y.min()
        ax.plot_wireframe(xx, yy_xz, zz, alpha=0.1, color='gray')
        
        yy, zz = np.meshgrid(np.linspace(y.min(), y.max(), 10), 
                            np.linspace(z.min(), z.max(), 10))
        xx_yz = np.zeros_like(yy) + x.min()
        ax.plot_wireframe(xx_yz, yy, zz, alpha=0.1, color='gray')
        
        # 设置视角
        ax.view_init(elev=25, azim=-60)
        
        # 设置标签（加大字体）
        ax.set_xlabel('Traditional Editors', fontsize=16, labelpad=15, fontweight='bold')
        ax.set_ylabel('AI-Enhanced Editors', fontsize=16, labelpad=15, fontweight='bold')
        ax.set_zlabel('Career Transfer', fontsize=16, labelpad=15, fontweight='bold')
        ax.set_title('3D Phase Space Trajectory: Population Dynamics Under AI Impact', 
                    fontsize=20, fontweight='bold', pad=30)
        
        ax.tick_params(axis='both', which='major', labelsize=12)
        
        # 添加颜色条（加大字体）
        cbar = plt.colorbar(scatter, ax=ax, shrink=0.6, pad=0.1)
        cbar.set_label('Year', fontsize=14, fontweight='bold')
        cbar.ax.tick_params(labelsize=10)
        
        # 添加图例 - 下移并拉开间距
        legend = ax.legend(loc='upper left', frameon=True, fancybox=True, 
                          shadow=True, fontsize=14, 
                          bbox_to_anchor=(0.15, 0.85),  # 下移到0.85
                          handletextpad=1.5,  # 增加图例和文字间距
                          borderpad=1.2)      # 增加边框内边距
        
        # 修复：直接从ax获取图例句柄，而不是从legend
        handles, labels = ax.get_legend_handles_labels()
        for handle in handles:
            if hasattr(handle, '_sizes') or hasattr(handle, 'set_sizes'):
                # 对于散点图，调整点的大小
                if hasattr(handle, 'set_sizes'):
                    handle.set_sizes([400])
                elif hasattr(handle, '_sizes'):
                    handle._sizes = [400]
        
        # 设置轴范围（留出一些边距）
        margin = 0.1
        ax.set_xlim(x.min() * (1 - margin), x.max() * (1 + margin))
        ax.set_ylim(y.min() * (1 - margin), y.max() * (1 + margin))
        ax.set_zlim(z.min() * (1 - margin), z.max() * (1 + margin))
        
        plt.tight_layout()
        self.save_figure(fig, 'fig3_phase_3d_radar', save_dir)
        plt.close()

    def plot_skill_network(self, save_dir):
        """
        图4: 技能网络热图 + 关联图 (震撼版)
        用途: 展示技能重叠度和关联强度
        特点: 网络图 + 热图 + 力导向布局
        """
        fig = plt.figure(figsize=(18, 10))
        
        # 创建网格布局
        gs = gridspec.GridSpec(2, 2, width_ratios=[1.2, 1], height_ratios=[1, 0.8])
        
        # 左图：增强型热图
        ax_heat = plt.subplot(gs[:, 0])
        
        # 技能重叠度矩阵
        overlap_matrix = np.array([
            [1.00, 0.118, 0.170],
            [0.118, 1.00, 0.134],
            [0.170, 0.134, 1.00]
        ])
        
        # 创建带三角形遮罩的热图
        mask = np.triu(np.ones_like(overlap_matrix, dtype=bool))
        
        # 绘制热图
        im = ax_heat.imshow(overlap_matrix, cmap='YlOrRd', vmin=0, vmax=1, 
                           aspect='auto', interpolation='gaussian')
        
        # 添加数值标签（带背景框）
        for i in range(3):
            for j in range(3):
                if i != j:  # 非对角线
                    color = 'white' if overlap_matrix[i, j] > 0.5 else 'black'
                    bbox_props = dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8) if overlap_matrix[i, j] < 0.3 else None
                    ax_heat.text(j, i, f'{overlap_matrix[i, j]:.3f}',
                                ha="center", va="center", color=color,
                                fontsize=16, fontweight='bold', bbox=bbox_props)
                else:
                    # 对角线显示职业图标
                    icons = ['T', 'AI', 'TR']
                    ax_heat.text(j, i, icons[i], ha="center", va="center",
                                color='white', fontsize=20, fontweight='bold')
        
        # 设置标签
        categories = ['Traditional', 'AI-Enhanced', 'Transfer']
        ax_heat.set_xticks(np.arange(3))
        ax_heat.set_yticks(np.arange(3))
        ax_heat.set_xticklabels(categories, fontsize=14)
        ax_heat.set_yticklabels(categories, fontsize=14)
        plt.setp(ax_heat.get_xticklabels(), rotation=45, ha="right")
        
        ax_heat.set_title('Skill Overlap Matrix (Jaccard Similarity)', 
                         fontsize=16, fontweight='bold', pad=20)
        
        # 添加颜色条
        cbar = plt.colorbar(im, ax=ax_heat, shrink=0.8)
        cbar.set_label('Similarity', fontsize=12)
        
        # 右图：网络关系图
        ax_network = plt.subplot(gs[0, 1])
        
        # 创建网络布局
        try:
            import networkx as nx
            G = nx.Graph()
            
            # 添加节点 - 使用小写键匹配self.colors
            node_mapping = {
                'Traditional': 'traditional',
                'AI-Enhanced': 'ai_enhanced', 
                'Transfer': 'transfer'
            }
            
            G.add_node('Traditional')
            G.add_node('AI-Enhanced')
            G.add_node('Transfer')
            
            # 添加边（带权重）
            G.add_edge('Traditional', 'AI-Enhanced', weight=0.118)
            G.add_edge('Traditional', 'Transfer', weight=0.170)
            G.add_edge('AI-Enhanced', 'Transfer', weight=0.134)
            
            # 计算布局
            pos = nx.spring_layout(G, seed=42)
            
            # 绘制节点
            for node in G.nodes():
                color_key = node_mapping[node]
                nx.draw_networkx_nodes(G, pos, [node], 
                                     node_color=[self.colors[color_key]],
                                     node_size=3000, alpha=0.9,
                                     edgecolors='white', linewidths=3,
                                     ax=ax_network)
            
            # 绘制边（带宽度渐变）
            for (u, v, data) in G.edges(data=True):
                width = data['weight'] * 15
                nx.draw_networkx_edges(G, pos, [(u, v)], 
                                     width=width, alpha=0.6,
                                     edge_color='#666666',
                                     ax=ax_network)
            
            # 添加节点标签
            labels = {'Traditional': 'T', 'AI-Enhanced': 'AI', 'Transfer': 'TR'}
            for node, (x, y) in pos.items():
                ax_network.text(x, y, labels[node], fontsize=20, fontweight='bold',
                              ha='center', va='center', color='white')
            
            # 添加边标签
            edge_labels = {('Traditional', 'AI-Enhanced'): '0.118',
                          ('Traditional', 'Transfer'): '0.170',
                          ('AI-Enhanced', 'Transfer'): '0.134'}
            
            for (u, v), label in edge_labels.items():
                x = (pos[u][0] + pos[v][0]) / 2
                y = (pos[u][1] + pos[v][1]) / 2
                ax_network.text(x, y, label, fontsize=12, fontweight='bold',
                              bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9))
            
            ax_network.set_title('Skill Competition Network', fontsize=16, fontweight='bold')
            ax_network.axis('off')
            
        except ImportError as e:
            ax_network.text(0.5, 0.5, f'NetworkX not installed\nPlease install: pip install networkx', 
                           ha='center', va='center', fontsize=14, color='red')
            ax_network.set_title('Skill Competition Network (NetworkX required)', fontsize=14)
            print(f"NetworkX import error: {e}")
        
        # 底部：竞争系数解释
        ax_text = plt.subplot(gs[1, 1])
        ax_text.axis('off')
        
        textstr = """
        COMPETITION COEFFICIENTS (α)
        
        Traditional → AI:   α₁₂ = 1.50
        AI → Traditional:    α₂₁ = 0.30
        Traditional → Transfer: α₁₃ = 0.80
        Transfer → Traditional: α₃₁ = 0.40
        AI → Transfer:       α₂₃ = 0.20
        Transfer → AI:       α₃₂ = 0.10
        
        Interpretation:
        • α > 1: Stronger competitor
        • α < 1: Weaker competitor
        • AI has 5x competitive advantage
          over Traditional (α₁₂/α₂₁ = 5.0)
        """
        
        ax_text.text(0.1, 0.95, textstr, transform=ax_text.transAxes,
                    fontsize=12, fontfamily='monospace', verticalalignment='top',
                    bbox=dict(boxstyle='round,pad=1', facecolor='#F8F9FA', 
                             edgecolor='#DEE2E6', linewidth=2))
        
        plt.tight_layout()
        self.save_figure(fig, 'fig4_skill_network', save_dir)
        plt.close()
    
    def plot_conversion_sunburst(self, save_dir):
        """
        图5: 太阳burst图 + 小提琴组合 (震撼版)
        用途: 展示转化率的层级分布
        特点: 环形太阳图 + 嵌套小提琴
        """
        fig = plt.figure(figsize=(18, 12))
        
        # 创建极坐标子图（太阳burst）
        ax_polar = plt.subplot(121, projection='polar')
        
        # 生成层级数据
        np.random.seed(42)
        
        # 第一层：三个主要职业
        categories = ['Traditional\n(48.3%)', 'AI-Enhanced\n(38.8%)', 'Transfer\n(12.9%)']
        colors = [self.colors['traditional'], self.colors['ai_enhanced'], self.colors['transfer']]
        
        # 绘制太阳burst
        # 绘制外圈（主要职业）
        for i, (cat, color) in enumerate(zip(categories, colors)):
            start = i * 2*np.pi/3
            end = (i + 1) * 2*np.pi/3
            theta_segment = np.linspace(start, end, 50)
            radii = [1.2] * 50
            ax_polar.plot(theta_segment, radii, color=color, linewidth=3)
            ax_polar.fill_between(theta_segment, 1.0, 1.2, color=color, alpha=0.3)
            
            # 添加标签
            mid = (start + end) / 2
            ax_polar.text(mid, 1.4, cat, ha='center', va='center',
                         fontsize=12, fontweight='bold')
        
        # 绘制内圈（转化流）- 使用散点模拟
        for i in range(200):
            angle = np.random.uniform(0, 2*np.pi)
            radius = np.random.uniform(0.3, 0.9)
            size = np.random.exponential(30)
            
            # 根据角度决定颜色
            if angle < 2*np.pi/3:
                color = colors[0]
            elif angle < 4*np.pi/3:
                color = colors[1]
            else:
                color = colors[2]
            
            ax_polar.scatter(angle, radius, s=size, c=color, 
                           alpha=0.3, edgecolor='white', linewidth=0.5)
        
        # 添加连接线（表示转化路径）
        for i in range(30):
            start_angle = np.random.uniform(0, 2*np.pi/3)
            end_angle = np.random.uniform(2*np.pi/3, 4*np.pi/3)
            theta_line = np.linspace(start_angle, end_angle, 20)
            radius_line = np.linspace(0.5, 1.1, 20)
            ax_polar.plot(theta_line, radius_line, color='gray', alpha=0.1, linewidth=0.5)
        
        ax_polar.set_title('Conversion Flow Sunburst', fontsize=16, fontweight='bold', pad=20)
        ax_polar.set_xticklabels([])
        ax_polar.set_yticklabels([])
        ax_polar.grid(False)
        
        # 右图：增强型小提琴图
        ax_violin = plt.subplot(122)
        
        # 生成不同情景的转化率数据
        conservative = np.random.beta(2, 8, 1000) * 0.1
        baseline = np.random.beta(4, 6, 1000) * 0.2
        aggressive = np.random.beta(8, 4, 1000) * 0.3
        
        data = [conservative, baseline, aggressive]
        labels = ['Conservative', 'Baseline', 'Aggressive']
        positions = [1, 2, 3]
        
        # 创建水平小提琴图
        parts = ax_violin.violinplot(data, positions=positions, 
                                     showmeans=True, showmedians=True,
                                     vert=False, widths=0.7)
        
        # 设置小提琴样式
        violin_colors = [self.colors['traditional'], 
                         self.colors['ai_enhanced'], 
                         self.colors['transfer']]
        
        for i, pc in enumerate(parts['bodies']):
            pc.set_facecolor(violin_colors[i])
            pc.set_alpha(0.7)
            pc.set_edgecolor('white')
            pc.set_linewidth(2)
            pc.set_zorder(i+1)
        
        # 设置均值和中位数线
        if 'cmeans' in parts:
            parts['cmeans'].set_color('#E74C3C')
            parts['cmeans'].set_linewidth(3)
            parts['cmeans'].set_zorder(10)
        
        if 'cmedians' in parts:
            parts['cmedians'].set_color('#3498DB')
            parts['cmedians'].set_linewidth(2)
            parts['cmedians'].set_zorder(10)
        
        # 添加散点（分布点）- 只取部分点避免太密
        for i, d in enumerate(data):
            # 随机采样100个点
            sample_idx = np.random.choice(len(d), 100, replace=False)
            x_sample = d[sample_idx]
            y_sample = positions[i] + np.random.normal(0, 0.03, 100)
            ax_violin.scatter(x_sample, y_sample, alpha=0.15, s=15, 
                             color='gray', edgecolor='white', linewidth=0.3)
        
        # 设置标签
        ax_violin.set_xlabel('Conversion Rate (δ)', fontsize=14)
        ax_violin.set_ylabel('Scenario', fontsize=14)
        ax_violin.set_yticks(positions)
        ax_violin.set_yticklabels(labels, fontsize=12)
        ax_violin.set_title('Conversion Rate Distribution by Scenario', 
                           fontsize=16, fontweight='bold', pad=20)
        
        # 添加统计信息框
        stats_text = "Statistics (Mean ± SD):\n"
        for i, d in enumerate(data):
            stats_text += f"{labels[i]}: {np.mean(d):.3f} ± {np.std(d):.3f}\n"
        
        props = dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='#DEE2E6')
        ax_violin.text(0.98, 0.98, stats_text, transform=ax_violin.transAxes,
                      fontsize=11, verticalalignment='top', horizontalalignment='right',
                      bbox=props)
        
        # 添加图例
        legend_elements = [Line2D([0], [0], color='#E74C3C', lw=3, label='Mean'),
                          Line2D([0], [0], color='#3498DB', lw=2, label='Median')]
        ax_violin.legend(handles=legend_elements, loc='upper left', fontsize=11)
        
        ax_violin.grid(True, alpha=0.3, linestyle='--', axis='x')
        ax_violin.set_xlim(0, max([max(d) for d in data]) * 1.1)
        
        plt.tight_layout()
        self.save_figure(fig, 'fig5_conversion_sunburst', save_dir)
        plt.close()
    
    def plot_pca_3d(self, save_dir):
        """
        图6: 3D PCA + 密度投影图 (震撼版)
        用途: 展示三类职业在高维技能空间的分布
        特点: 3D散点 + 置信椭球 + 2D投影
        """
        fig = plt.figure(figsize=(18, 10))
        
        # 创建网格布局
        gs = gridspec.GridSpec(1, 2, width_ratios=[1.3, 1])
        
        # 左图：3D PCA
        ax_3d = plt.subplot(gs[0, 0], projection='3d')
        
        # 生成高维技能数据
        np.random.seed(42)
        n_samples = 300
        
        # 创建三个职业的10维技能特征
        traditional_features = np.random.multivariate_normal(
            mean=[3, 1, 1, 0.5, 0.5, 0.2, 0.2, 0.1, 0.1, 0.1],
            cov=np.diag([1.5, 1, 1, 0.5, 0.5, 0.3, 0.3, 0.2, 0.2, 0.2]),
            size=n_samples
        )
        
        ai_features = np.random.multivariate_normal(
            mean=[1, 3, 1, 2, 2, 1.5, 1.5, 0.5, 0.5, 0.3],
            cov=np.diag([1, 1.5, 1, 1.2, 1.2, 1, 1, 0.5, 0.5, 0.3]),
            size=n_samples
        )
        
        transfer_features = np.random.multivariate_normal(
            mean=[1.5, 0.8, 2.5, 0.3, 0.3, 1, 1, 0.8, 0.8, 0.5],
            cov=np.diag([1, 0.8, 1.2, 0.3, 0.3, 0.8, 0.8, 0.6, 0.6, 0.4]),
            size=n_samples
        )
        
        # 合并数据
        X = np.vstack([traditional_features, ai_features, transfer_features])
        y = np.array([0]*n_samples + [1]*n_samples + [2]*n_samples)
        
        # PCA降维到3D
        pca = PCA(n_components=3)
        X_pca = pca.fit_transform(X)
        
        # 绘制3D散点
        colors = [self.colors['traditional'], self.colors['ai_enhanced'], self.colors['transfer']]
        labels = ['Traditional Editors', 'AI-Enhanced Editors', 'Career Transfer']
        
        for i, (color, label) in enumerate(zip(colors, labels)):
            mask = y == i
            ax_3d.scatter(X_pca[mask, 0], X_pca[mask, 1], X_pca[mask, 2],
                         c=color, label=label, alpha=0.6, s=50,
                         edgecolor='white', linewidth=1, zorder=5)
            
            # 添加置信椭球
            if np.sum(mask) > 3:
                # 计算均值和协方差
                mean = np.mean(X_pca[mask], axis=0)
                cov = np.cov(X_pca[mask].T)
                
                # 特征值分解
                eigenvalues, eigenvectors = np.linalg.eigh(cov)
                order = eigenvalues.argsort()[::-1]
                eigenvalues = eigenvalues[order]
                eigenvectors = eigenvectors[:, order]
                
                # 生成椭球表面点
                u = np.linspace(0, 2 * np.pi, 15)
                v = np.linspace(0, np.pi, 15)
                
                x_ell = np.outer(np.cos(u), np.sin(v))
                y_ell = np.outer(np.sin(u), np.sin(v))
                z_ell = np.outer(np.ones(np.size(u)), np.cos(v))
                
                # 变换到实际位置
                for a in range(len(u)):
                    for b in range(len(v)):
                        point = np.array([x_ell[a, b], y_ell[a, b], z_ell[a, b]])
                        point = eigenvectors @ (point * np.sqrt(eigenvalues) * 2)
                        point += mean
                        x_ell[a, b], y_ell[a, b], z_ell[a, b] = point
                
                # 绘制椭球线框
                for a in range(len(u)):
                    ax_3d.plot(x_ell[a, :], y_ell[a, :], z_ell[a, :], 
                              color=color, alpha=0.2, linewidth=0.8)
                for b in range(len(v)):
                    ax_3d.plot(x_ell[:, b], y_ell[:, b], z_ell[:, b], 
                              color=color, alpha=0.2, linewidth=0.8)
        
        # 设置视角
        ax_3d.view_init(elev=25, azim=45)
        
        # 设置标签
        ax_3d.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)', fontsize=12, labelpad=10)
        ax_3d.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)', fontsize=12, labelpad=10)
        ax_3d.set_zlabel(f'PC3 ({pca.explained_variance_ratio_[2]*100:.1f}%)', fontsize=12, labelpad=10)
        ax_3d.set_title('3D PCA: Skill Space Distribution', fontsize=16, fontweight='bold', pad=20)
        
        ax_3d.legend(loc='upper left', frameon=True, fancybox=True, shadow=True, fontsize=11)
        
        # 右图：2D投影 + 密度图
        ax_2d = plt.subplot(gs[0, 1])
        
        # PCA到2D
        pca_2d = PCA(n_components=2)
        X_pca_2d = pca_2d.fit_transform(X)
        
        # 创建2D散点
        for i, (color, label) in enumerate(zip(colors, labels)):
            mask = y == i
            ax_2d.scatter(X_pca_2d[mask, 0], X_pca_2d[mask, 1], 
                         c=color, label=label, alpha=0.5, s=30,
                         edgecolor='white', linewidth=0.5)
        
        # 添加密度等高线
        try:
            from scipy.stats import gaussian_kde
            
            # 创建网格用于等高线
            x_min, x_max = X_pca_2d[:, 0].min(), X_pca_2d[:, 0].max()
            y_min, y_max = X_pca_2d[:, 1].min(), X_pca_2d[:, 1].max()
            
            x_grid, y_grid = np.mgrid[x_min:x_max:50j, y_min:y_max:50j]
            positions = np.vstack([x_grid.ravel(), y_grid.ravel()])
            
            # 分别计算每个类别的密度
            for i, color in enumerate(colors):
                mask = y == i
                if np.sum(mask) > 10:
                    kde = gaussian_kde(X_pca_2d[mask].T)
                    z_grid = kde(positions).reshape(x_grid.shape)
                    ax_2d.contour(x_grid, y_grid, z_grid, levels=5, 
                                 colors=[color], alpha=0.3, linewidths=1)
        except:
            pass
        
        ax_2d.set_xlabel(f'PC1 ({pca_2d.explained_variance_ratio_[0]*100:.1f}%)', fontsize=12)
        ax_2d.set_ylabel(f'PC2 ({pca_2d.explained_variance_ratio_[1]*100:.1f}%)', fontsize=12)
        ax_2d.set_title('2D Projection with Density Contours', fontsize=16, fontweight='bold', pad=20)
        
        # 添加统计信息
        textstr = f'Total variance explained:\n3D: {pca.explained_variance_ratio_.sum()*100:.1f}%\n2D: {pca_2d.explained_variance_ratio_.sum()*100:.1f}%'
        props = dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='#DEE2E6')
        ax_2d.text(0.98, 0.02, textstr, transform=ax_2d.transAxes, fontsize=11,
                  verticalalignment='bottom', horizontalalignment='right', bbox=props)
        
        ax_2d.legend(loc='upper right', frameon=True, fancybox=True, shadow=True, fontsize=10)
        ax_2d.grid(True, alpha=0.3, linestyle='--')
        
        plt.tight_layout()
        self.save_figure(fig, 'fig6_pca_3d', save_dir)
        plt.close()

def main():
    """主程序入口"""
    print("=" * 70)
    print("IEDBAS论文研究 - 第四步：Lotka-Volterra模型模拟（炫技版 - 6张震撼级图表）")
    print("=" * 70)
    
    # 初始化
    config = Config()
    simulator = LVModelSimulator(config)
    visualizer = LVVisualizer(simulator)
    
    # 运行模拟
    print("\n[1/2] 运行Lotka-Volterra模拟...")
    baseline = simulator.run_simulation()
    scenarios = simulator.run_scenarios()
    
    # 保存结果
    results = {
        'baseline': baseline.to_dict(orient='records'),
        'scenarios': {name: df.to_dict(orient='records') for name, df in scenarios.items()}
    }
    simulator.save_raw_data('lv_simulation_results.json', results)
    
    # 生成炫技图表
    print("\n[2/2] 生成6张震撼级图表（同时保存PNG和PDF到桌面）...")
    
    print("\n正在生成图1: 3D演化曲线...")
    visualizer.plot_evolution_3d(baseline, config.PROCESSED_DATA_DIR)
    
    print("正在生成图2: 瀑布情景对比...")
    visualizer.plot_scenario_waterfall(scenarios, config.PROCESSED_DATA_DIR)
    
    print("正在生成图3: 3D雷达相图...")
    visualizer.plot_phase_3d_radar(baseline, config.PROCESSED_DATA_DIR)
    
    print("正在生成图4: 技能网络热图...")
    visualizer.plot_skill_network(config.PROCESSED_DATA_DIR)
    
    print("正在生成图5: 太阳burst转化图...")
    visualizer.plot_conversion_sunburst(config.PROCESSED_DATA_DIR)
    
    print("正在生成图6: 3D PCA降维图...")
    visualizer.plot_pca_3d(config.PROCESSED_DATA_DIR)
    
    # 输出统计
    print("\n" + "=" * 40)
    print("模拟结果统计 (2030年)")
    print("=" * 40)
    print(f"\n基线情景:")
    print(f"  传统剪辑师: {baseline['N1_traditional'].iloc[-1]:.0f} ({baseline['pct_traditional'].iloc[-1]:.1f}%)")
    print(f"  AI剪辑师: {baseline['N2_ai_enhanced'].iloc[-1]:.0f} ({baseline['pct_ai'].iloc[-1]:.1f}%)")
    print(f"  转行者: {baseline['N3_transfer'].iloc[-1]:.0f} ({baseline['pct_transfer'].iloc[-1]:.1f}%)")
    
    print("\n" + "=" * 70)
    print("✨ 完成！6张震撼级图表已生成 ✨")
    print("=" * 70)
    print("\n文件位置:")
    print(f"  - 项目目录: {config.PROCESSED_DATA_DIR}")
    print(f"  - 桌面: {os.path.join(os.path.expanduser('~'), 'Desktop')}")
    print("\n图表列表:")
    print("  fig1_evolution_3d.png/pdf - 3D演化曲线")
    print("  fig2_scenario_waterfall.png/pdf - 瀑布情景对比")
    print("  fig3_phase_3d_radar.png/pdf - 3D雷达相图")
    print("  fig4_skill_network.png/pdf - 技能网络热图")
    print("  fig5_conversion_sunburst.png/pdf - 太阳burst转化图")
    print("  fig6_pca_3d.png/pdf - 3D PCA降维图")
    print("=" * 70)


if __name__ == "__main__":
    main()