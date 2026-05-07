"""
图表生成模块
提供自动图表生成功能
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple
from utils import detect_column_types
import config


class ChartGenerator:
    """图表生成器"""
    
    def __init__(self, df: pd.DataFrame):
        """
        初始化图表生成器
        :param df: DataFrame
        """
        self.df = df.copy()
        self.column_types = detect_column_types(self.df)
        self.charts = []  # 存储生成的图表
        
        # 设置图表风格
        plt.style.use('seaborn-v0_8-whitegrid')
        sns.set_theme(style="whitegrid", font="SimHei", font_scale=1.1)
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
    
    def auto_select_chart_type(self) -> List[Dict]:
        """
        根据数据类型自动选择最适合的图表类型
        :return: 建议的图表列表
        """
        chart_suggestions = []
        
        numeric_cols = [col for col, type_ in self.column_types.items() 
                       if type_ == 'numeric']
        categorical_cols = [col for col, type_ in self.column_types.items() 
                           if type_ == 'categorical']
        datetime_cols = [col for col, type_ in self.column_types.items() 
                        if type_ == 'datetime']
        
        # 1. 如果有时间列和数值列 → 折线图
        if datetime_cols and numeric_cols:
            chart_suggestions.append({
                'type': 'line',
                'x': datetime_cols[0],
                'y': numeric_cols[:3],  # 最多3个数值列
                'title': f'{datetime_cols[0]} 趋势图'
            })
        
        # 2. 分类列 + 数值列 → 柱状图
        if categorical_cols and numeric_cols:
            for cat_col in categorical_cols[:2]:  # 最多2个分类列
                if self.df[cat_col].nunique() <= 15:  # 类别数不超过15
                    chart_suggestions.append({
                        'type': 'bar',
                        'x': cat_col,
                        'y': numeric_cols[0],
                        'title': f'各{cat_col}的{numeric_cols[0]}对比'
                    })
        
        # 3. 分类列 (类别少) → 饼图
        for cat_col in categorical_cols:
            unique_count = self.df[cat_col].nunique()
            if 1 < unique_count <= config.CHART_CONFIG['max_categories_for_pie']:
                chart_suggestions.append({
                    'type': 'pie',
                    'column': cat_col,
                    'title': f'{cat_col} 分布占比'
                })
        
        # 4. 两个数值列 → 散点图
        if len(numeric_cols) >= 2:
            chart_suggestions.append({
                'type': 'scatter',
                'x': numeric_cols[0],
                'y': numeric_cols[1],
                'title': f'{numeric_cols[0]} vs {numeric_cols[1]} 关系'
            })
        
        # 5. 多个数值列 → 热力图
        if len(numeric_cols) >= 3:
            chart_suggestions.append({
                'type': 'heatmap',
                'columns': numeric_cols,
                'title': '相关性热力图'
            })
        
        # 6. 单个数值列 → 直方图
        for num_col in numeric_cols[:2]:
            chart_suggestions.append({
                'type': 'histogram',
                'column': num_col,
                'title': f'{num_col} 分布直方图'
            })
        
        return chart_suggestions
    
    def generate_bar_chart(self, x: str, y: str, title: str = None) -> plt.Figure:
        """
        生成柱状图
        :param x: X轴列名 (分类)
        :param y: Y轴列名 (数值)
        :param title: 图表标题
        :return: matplotlib Figure
        """
        fig, ax = plt.subplots(figsize=config.CHART_CONFIG['figure_size'])
        
        # 按x分组计算y的均值
        grouped_data = self.df.groupby(x)[y].mean().sort_values(ascending=False)
        
        bars = ax.bar(range(len(grouped_data)), grouped_data.values, 
                      color=sns.color_palette('viridis', len(grouped_data)))
        ax.set_xticks(range(len(grouped_data)))
        ax.set_xticklabels(grouped_data.index, rotation=45, ha='right')
        
        ax.set_xlabel(x, fontsize=12)
        ax.set_ylabel(f'{y} (均值)', fontsize=12)
        ax.set_title(title or f'各{x}的{y}对比', fontsize=14, fontweight='bold')
        
        # 添加数值标签
        for bar, value in zip(bars, grouped_data.values):
            ax.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                   f'{value:.1f}', ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        return fig
    
    def generate_line_chart(self, x: str, y_cols: List[str], title: str = None) -> plt.Figure:
        """
        生成折线图
        :param x: X轴列名 (时间)
        :param y_cols: Y轴列名列表 (数值)
        :param title: 图表标题
        :return: matplotlib Figure
        """
        fig, ax = plt.subplots(figsize=config.CHART_CONFIG['figure_size'])
        
        # 按x排序
        df_sorted = self.df.sort_values(x)
        
        colors = sns.color_palette('tab10', len(y_cols))
        for i, y_col in enumerate(y_cols):
            ax.plot(df_sorted[x], df_sorted[y_col], 
                   marker='o', linewidth=2, markersize=4,
                   label=y_col, color=colors[i])
        
        ax.set_xlabel(x, fontsize=12)
        ax.set_ylabel('数值', fontsize=12)
        ax.set_title(title or '趋势图', fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        return fig
    
    def generate_pie_chart(self, column: str, title: str = None) -> plt.Figure:
        """
        生成饼图
        :param column: 列名 (分类)
        :param title: 图表标题
        :return: matplotlib Figure
        """
        fig, ax = plt.subplots(figsize=(8, 8))
        
        value_counts = self.df[column].value_counts()
        
        # 如果类别太多，合并小类别
        if len(value_counts) > config.CHART_CONFIG['max_categories_for_pie']:
            top_n = value_counts.head(config.CHART_CONFIG['max_categories_for_pie'] - 1)
            others = value_counts.iloc[config.CHART_CONFIG['max_categories_for_pie'] - 1:].sum()
            value_counts = top_n
            value_counts['其他'] = others
        
        colors = sns.color_palette('pastel', len(value_counts))
        wedges, texts, autotexts = ax.pie(
            value_counts.values,
            labels=value_counts.index,
            autopct='%1.1f%%',
            colors=colors,
            startangle=90,
            explode=[0.02] * len(value_counts)
        )
        
        ax.set_title(title or f'{column} 分布占比', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        return fig
    
    def generate_scatter_chart(self, x: str, y: str, title: str = None) -> plt.Figure:
        """
        生成散点图
        :param x: X轴列名 (数值)
        :param y: Y轴列名 (数值)
        :param title: 图表标题
        :return: matplotlib Figure
        """
        fig, ax = plt.subplots(figsize=config.CHART_CONFIG['figure_size'])
        
        # 去除NaN
        valid_data = self.df[[x, y]].dropna()
        
        ax.scatter(valid_data[x], valid_data[y], 
                  alpha=0.6, edgecolors='w', linewidth=0.5,
                  c=range(len(valid_data)), cmap='viridis')
        
        # 添加趋势线
        if len(valid_data) > 1:
            z = np.polyfit(valid_data[x], valid_data[y], 1)
            p = np.poly1d(z)
            ax.plot(valid_data[x], p(valid_data[x]), 
                   "r--", alpha=0.8, linewidth=2, label=f'趋势线 (y={z[0]:.2f}x+{z[1]:.2f})')
            
            # 计算相关系数
            corr = valid_data[x].corr(valid_data[y])
            ax.text(0.05, 0.95, f'相关系数 r={corr:.3f}', 
                   transform=ax.transAxes, fontsize=11,
                   verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        ax.set_xlabel(x, fontsize=12)
        ax.set_ylabel(y, fontsize=12)
        ax.set_title(title or f'{x} vs {y} 关系', fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def generate_heatmap(self, columns: List[str] = None, title: str = None) -> plt.Figure:
        """
        生成热力图 (相关性矩阵)
        :param columns: 列名列表 (数值)
        :param title: 图表标题
        :return: matplotlib Figure
        """
        if columns is None:
            columns = [col for col, type_ in self.column_types.items() 
                      if type_ == 'numeric']
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # 计算相关系数矩阵
        corr_matrix = self.df[columns].corr()
        
        # 绘制热力图
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        sns.heatmap(corr_matrix, 
                   mask=mask,
                   annot=True, 
                   cmap='RdBu_r',
                   center=0,
                   fmt='.2f',
                   square=True,
                   linewidths=1,
                   ax=ax,
                   cbar_kws={"shrink": 0.8},
                   annot_kws={'size': 10})
        
        ax.set_title(title or '相关性热力图', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        return fig
    
    def generate_histogram(self, column: str, title: str = None) -> plt.Figure:
        """
        生成直方图
        :param column: 列名 (数值)
        :param title: 图表标题
        :return: matplotlib Figure
        """
        fig, ax = plt.subplots(figsize=config.CHART_CONFIG['figure_size'])
        
        data = self.df[column].dropna()
        
        # 绘制直方图
        n, bins, patches = ax.hist(data, bins=30, edgecolor='black', 
                                   alpha=0.7, color='skyblue')
        
        # 添加统计信息
        mean_val = data.mean()
        median_val = data.median()
        ax.axvline(mean_val, color='red', linestyle='--', linewidth=2, 
                  label=f'均值: {mean_val:.2f}')
        ax.axvline(median_val, color='green', linestyle='--', linewidth=2, 
                  label=f'中位数: {median_val:.2f}')
        
        ax.set_xlabel(column, fontsize=12)
        ax.set_ylabel('频数', fontsize=12)
        ax.set_title(title or f'{column} 分布直方图', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def generate_all_charts(self) -> List[Dict]:
        """
        批量生成所有适合的图表
        :return: 图表列表，每个元素包含 {'chart': Figure, 'title': str, 'type': str}
        """
        self.charts = []
        suggestions = self.auto_select_chart_type()
        
        for suggestion in suggestions:
            chart_type = suggestion['type']
            
            try:
                if chart_type == 'bar':
                    fig = self.generate_bar_chart(
                        suggestion['x'], suggestion['y'], suggestion['title']
                    )
                elif chart_type == 'line':
                    fig = self.generate_line_chart(
                        suggestion['x'], suggestion['y'], suggestion['title']
                    )
                elif chart_type == 'pie':
                    fig = self.generate_pie_chart(
                        suggestion['column'], suggestion['title']
                    )
                elif chart_type == 'scatter':
                    fig = self.generate_scatter_chart(
                        suggestion['x'], suggestion['y'], suggestion['title']
                    )
                elif chart_type == 'heatmap':
                    fig = self.generate_heatmap(
                        suggestion.get('columns'), suggestion['title']
                    )
                elif chart_type == 'histogram':
                    fig = self.generate_histogram(
                        suggestion['column'], suggestion['title']
                    )
                
                self.charts.append({
                    'chart': fig,
                    'title': suggestion['title'],
                    'type': chart_type
                })
            except Exception as e:
                print(f"生成 {chart_type} 图表失败: {str(e)}")
                continue
        
        return self.charts
    
    def get_charts(self) -> List[Dict]:
        """
        获取已生成的图表
        :return: 图表列表
        """
        return self.charts.copy()
    
    def close_all_charts(self):
        """关闭所有图表，释放内存"""
        for chart_info in self.charts:
            plt.close(chart_info['chart'])
        self.charts = []
