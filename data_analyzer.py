"""
数据分析模块
提供全面的数据分析功能
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
from utils import detect_column_types, format_number


class DataAnalyzer:
    """数据分析器"""
    
    def __init__(self, df: pd.DataFrame):
        """
        初始化数据分析器
        :param df: DataFrame
        """
        self.df = df.copy()
        self.column_types = detect_column_types(self.df)
    
    def descriptive_stats(self) -> Dict:
        """
        描述性统计
        :return: 统计结果字典
        """
        stats = {}
        
        # 数值列统计
        numeric_cols = [col for col, type_ in self.column_types.items() 
                       if type_ == 'numeric']
        
        if numeric_cols:
            numeric_stats = self.df[numeric_cols].describe()
            stats['numeric'] = {
                col: {
                    'count': int(numeric_stats[col]['count']),
                    'mean': float(numeric_stats[col]['mean']),
                    'std': float(numeric_stats[col]['std']),
                    'min': float(numeric_stats[col]['min']),
                    '25%': float(numeric_stats[col]['25%']),
                    '50%': float(numeric_stats[col]['50%']),
                    '75%': float(numeric_stats[col]['75%']),
                    'max': float(numeric_stats[col]['max'])
                }
                for col in numeric_cols
            }
        
        # 分类列统计
        categorical_cols = [col for col, type_ in self.column_types.items() 
                           if type_ == 'categorical']
        
        if categorical_cols:
            stats['categorical'] = {}
            for col in categorical_cols:
                value_counts = self.df[col].value_counts()
                stats['categorical'][col] = {
                    'unique_count': int(self.df[col].nunique()),
                    'most_common': {
                        'value': str(value_counts.index[0]),
                        'count': int(value_counts.iloc[0])
                    },
                    'top_5': {
                        str(k): int(v) for k, v in value_counts.head(5).items()
                    }
                }
        
        return stats
    
    def correlation_analysis(self, threshold: float = 0.7, top_n: int = 5) -> Dict:
        """
        相关性分析
        :param threshold: 强相关阈值
        :param top_n: 返回前N个最强相关性
        :return: 相关性分析结果
        """
        correlation_info = {
            'correlation_matrix': None,
            'strong_correlations': [],
            'weak_correlations': []
        }
        
        # 获取数值列
        numeric_cols = [col for col, type_ in self.column_types.items() 
                       if type_ == 'numeric']
        
        if len(numeric_cols) < 2:
            return correlation_info
        
        # 计算相关系数矩阵
        corr_matrix = self.df[numeric_cols].corr(method='pearson')
        correlation_info['correlation_matrix'] = corr_matrix
        
        # 提取相关性对
        correlation_pairs = []
        for i in range(len(numeric_cols)):
            for j in range(i+1, len(numeric_cols)):
                col1 = numeric_cols[i]
                col2 = numeric_cols[j]
                corr_value = corr_matrix.iloc[i, j]
                
                if not np.isnan(corr_value):
                    correlation_pairs.append({
                        'col1': col1,
                        'col2': col2,
                        'correlation': float(corr_value),
                        'abs_correlation': abs(float(corr_value))
                    })
        
        # 按相关性强度排序
        correlation_pairs.sort(key=lambda x: x['abs_correlation'], reverse=True)
        
        # 分类强相关和弱相关
        for pair in correlation_pairs:
            if pair['abs_correlation'] >= threshold:
                correlation_info['strong_correlations'].append(pair)
            else:
                correlation_info['weak_correlations'].append(pair)
        
        # 只保留前N个
        correlation_info['top_correlations'] = correlation_pairs[:top_n]
        
        return correlation_info
    
    def distribution_analysis(self) -> Dict:
        """
        分布分析
        :return: 分布分析结果
        """
        distribution_info = {
            'numeric_distributions': {},
            'categorical_distributions': {}
        }
        
        # 数值列分布
        numeric_cols = [col for col, type_ in self.column_types.items() 
                       if type_ == 'numeric']
        
        for col in numeric_cols:
            data = self.df[col].dropna()
            if len(data) == 0:
                continue
            
            distribution_info['numeric_distributions'][col] = {
                'skewness': float(data.skew()),
                'kurtosis': float(data.kurtosis()),
                'range': float(data.max() - data.min()),
                'iqr': float(data.quantile(0.75) - data.quantile(0.25)),
                'cv': float(data.std() / data.mean()) if data.mean() != 0 else 0  # 变异系数
            }
        
        # 分类列分布
        categorical_cols = [col for col, type_ in self.column_types.items() 
                           if type_ == 'categorical']
        
        for col in categorical_cols:
            value_counts = self.df[col].value_counts()
            distribution_info['categorical_distributions'][col] = {
                'unique_count': int(self.df[col].nunique()),
                'entropy': float(-np.sum(
                    (value_counts / value_counts.sum()) * 
                    np.log2(value_counts / value_counts.sum())
                )),  # 信息熵
                'top_categories': {
                    str(k): {
                        'count': int(v),
                        'percentage': float(v / len(self.df) * 100)
                    }
                    for k, v in value_counts.head(10).items()
                }
            }
        
        return distribution_info
    
    def trend_analysis(self) -> Dict:
        """
        趋势分析 (如果有时间列)
        :return: 趋势分析结果
        """
        trend_info = {
            'has_datetime': False,
            'trends': {}
        }
        
        # 查找日期列
        datetime_cols = [col for col, type_ in self.column_types.items() 
                        if type_ == 'datetime']
        
        if not datetime_cols:
            return trend_info
        
        trend_info['has_datetime'] = True
        datetime_col = datetime_cols[0]
        
        # 获取数值列
        numeric_cols = [col for col, type_ in self.column_types.items() 
                       if type_ == 'numeric']
        
        # 按时间排序
        df_sorted = self.df.sort_values(datetime_col)
        
        # 对每个数值列分析趋势
        for col in numeric_cols:
            data = df_sorted[[datetime_col, col]].dropna()
            if len(data) < 2:
                continue
            
            # 计算环比变化
            data['change'] = data[col].pct_change() * 100
            
            trend_info['trends'][col] = {
                'overall_change': float(
                    (data[col].iloc[-1] - data[col].iloc[0]) / data[col].iloc[0] * 100
                ) if data[col].iloc[0] != 0 else 0,
                'avg_change': float(data['change'].mean()),
                'max_increase': float(data['change'].max()),
                'max_decrease': float(data['change'].min()),
                'volatility': float(data['change'].std())  # 波动性
            }
        
        return trend_info
    
    def comparison_analysis(self, group_col: str = None) -> Dict:
        """
        对比分析
        :param group_col: 分组列名，如果为None则自动选择分类列
        :return: 对比分析结果
        """
        comparison_info = {
            'groups': {}
        }
        
        # 如果没有指定分组列，使用第一个分类列
        if group_col is None:
            categorical_cols = [col for col, type_ in self.column_types.items() 
                               if type_ == 'categorical']
            if categorical_cols:
                group_col = categorical_cols[0]
            else:
                return comparison_info
        
        comparison_info['group_column'] = group_col
        
        # 获取数值列
        numeric_cols = [col for col, type_ in self.column_types.items() 
                       if type_ == 'numeric']
        
        # 按组统计
        for col in numeric_cols:
            group_stats = self.df.groupby(group_col)[col].agg([
                'count', 'mean', 'median', 'std', 'min', 'max'
            ])
            
            comparison_info['groups'][col] = {
                str(group): {
                    'count': int(stats['count']),
                    'mean': float(stats['mean']),
                    'median': float(stats['median']),
                    'std': float(stats['std']),
                    'min': float(stats['min']),
                    'max': float(stats['max'])
                }
                for group, stats in group_stats.iterrows()
            }
        
        return comparison_info
    
    def proportion_analysis(self) -> Dict:
        """
        占比分析
        :return: 占比分析结果
        """
        proportion_info = {
            'categories': {}
        }
        
        # 对每个分类列进行占比分析
        categorical_cols = [col for col, type_ in self.column_types.items() 
                           if type_ == 'categorical']
        
        for col in categorical_cols:
            value_counts = self.df[col].value_counts()
            total = value_counts.sum()
            
            proportion_info['categories'][col] = {
                str(category): {
                    'count': int(count),
                    'percentage': float(count / total * 100)
                }
                for category, count in value_counts.items()
            }
        
        return proportion_info
    
    def comprehensive_analysis(self) -> Dict:
        """
        综合分析 - 执行所有分析
        :return: 完整分析结果
        """
        analysis_result = {
            'data_overview': {
                'rows': len(self.df),
                'columns': len(self.df.columns),
                'missing_values': int(self.df.isnull().sum().sum()),
                'column_types': self.column_types
            },
            'descriptive_stats': self.descriptive_stats(),
            'correlation_analysis': self.correlation_analysis(),
            'distribution_analysis': self.distribution_analysis(),
            'trend_analysis': self.trend_analysis(),
            'proportion_analysis': self.proportion_analysis()
        }
        
        return analysis_result
    
    def get_analysis_summary(self) -> str:
        """
        获取分析结果摘要 (文本格式)
        :return: 分析摘要
        """
        result = self.comprehensive_analysis()
        
        summary = []
        summary.append("=" * 60)
        summary.append("数据分析报告摘要")
        summary.append("=" * 60)
        
        # 数据概况
        summary.append("\n【数据概况】")
        summary.append(f"  - 数据量: {result['data_overview']['rows']} 行 × {result['data_overview']['columns']} 列")
        summary.append(f"  - 缺失值: {result['data_overview']['missing_values']}")
        
        # 描述性统计
        if 'numeric' in result['descriptive_stats']:
            summary.append("\n【数值列统计】")
            for col, stats in result['descriptive_stats']['numeric'].items():
                summary.append(f"  {col}:")
                summary.append(f"    均值: {format_number(stats['mean'])}, 中位数: {format_number(stats['50%'])}")
                summary.append(f"    标准差: {format_number(stats['std'])}, 范围: [{format_number(stats['min'])}, {format_number(stats['max'])}]")
        
        # 相关性分析
        if result['correlation_analysis']['strong_correlations']:
            summary.append("\n【强相关性发现】")
            for corr in result['correlation_analysis']['strong_correlations'][:5]:
                summary.append(
                    f"  - {corr['col1']} ↔ {corr['col2']}: r={corr['correlation']:.3f}"
                )
        
        # 分布分析
        if result['distribution_analysis']['numeric_distributions']:
            summary.append("\n【数据分布特征】")
            for col, dist in result['distribution_analysis']['numeric_distributions'].items():
                summary.append(f"  {col}:")
                summary.append(f"    偏度: {dist['skewness']:.3f}, 峰度: {dist['kurtosis']:.3f}")
                summary.append(f"    变异系数: {dist['cv']:.3f}")
        
        # 占比分析
        if result['proportion_analysis']['categories']:
            summary.append("\n【分类占比】")
            for col, cats in result['proportion_analysis']['categories'].items():
                summary.append(f"  {col}:")
                for cat, info in list(cats.items())[:5]:
                    summary.append(f"    - {cat}: {info['percentage']:.1f}%")
        
        return "\n".join(summary)
