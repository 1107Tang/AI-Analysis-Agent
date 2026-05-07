"""
数据清洗模块
提供自动数据清洗功能
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple
from utils import detect_column_types


class DataCleaner:
    """数据清洗器"""
    
    def __init__(self, df: pd.DataFrame):
        """
        初始化数据清洗器
        :param df: 原始DataFrame
        """
        self.original_df = df.copy()
        self.cleaned_df = df.copy()
        self.cleaning_log = []  # 清洗日志
        self.column_types = detect_column_types(self.cleaned_df)
    
    def handle_missing_values(self, strategy: str = 'auto') -> Dict:
        """
        处理缺失值
        :param strategy: 策略 ('auto', 'median', 'mean', 'mode', 'drop')
        :return: 处理信息
        """
        missing_info = {
            'columns_processed': [],
            'missing_counts': {},
            'strategy_used': {}
        }
        
        # 统计缺失值
        missing_before = self.cleaned_df.isnull().sum()
        total_missing = missing_before.sum()
        
        if total_missing == 0:
            self.cleaning_log.append("✓ 数据中无缺失值")
            return missing_info
        
        self.cleaning_log.append(f"发现 {total_missing} 个缺失值，开始处理...")
        
        for col in self.cleaned_df.columns:
            missing_count = self.cleaned_df[col].isnull().sum()
            if missing_count == 0:
                continue
            
            col_type = self.column_types.get(col)
            missing_info['missing_counts'][col] = missing_count
            
            if strategy == 'auto':
                # 自动策略: 数值列用中位数，分类列用众数
                if col_type == 'numeric':
                    fill_value = self.cleaned_df[col].median()
                    self.cleaned_df[col].fillna(fill_value, inplace=True)
                    missing_info['strategy_used'][col] = '中位数填充'
                elif col_type == 'categorical':
                    fill_value = self.cleaned_df[col].mode()[0]
                    self.cleaned_df[col].fillna(fill_value, inplace=True)
                    missing_info['strategy_used'][col] = '众数填充'
                else:
                    self.cleaned_df[col].fillna('未知', inplace=True)
                    missing_info['strategy_used'][col] = '填充"未知"'
            elif strategy == 'median':
                if col_type == 'numeric':
                    fill_value = self.cleaned_df[col].median()
                    self.cleaned_df[col].fillna(fill_value, inplace=True)
                    missing_info['strategy_used'][col] = '中位数填充'
            elif strategy == 'mean':
                if col_type == 'numeric':
                    fill_value = self.cleaned_df[col].mean()
                    self.cleaned_df[col].fillna(fill_value, inplace=True)
                    missing_info['strategy_used'][col] = '均值填充'
            elif strategy == 'mode':
                fill_value = self.cleaned_df[col].mode()[0]
                self.cleaned_df[col].fillna(fill_value, inplace=True)
                missing_info['strategy_used'][col] = '众数填充'
            elif strategy == 'drop':
                self.cleaned_df.dropna(subset=[col], inplace=True)
                missing_info['strategy_used'][col] = '删除缺失行'
            
            missing_info['columns_processed'].append(col)
            self.cleaning_log.append(
                f"  - {col}: {missing_count}个缺失值 → {missing_info['strategy_used'][col]}"
            )
        
        return missing_info
    
    def remove_duplicates(self) -> Dict:
        """
        删除重复值
        :return: 处理信息
        """
        duplicates_info = {
            'duplicates_removed': 0
        }
        
        before_count = len(self.cleaned_df)
        self.cleaned_df.drop_duplicates(inplace=True)
        after_count = len(self.cleaned_df)
        
        duplicates_removed = before_count - after_count
        duplicates_info['duplicates_removed'] = duplicates_removed
        
        if duplicates_removed > 0:
            self.cleaning_log.append(f"✓ 删除 {duplicates_removed} 条重复数据")
        else:
            self.cleaning_log.append("✓ 无重复数据")
        
        return duplicates_info
    
    def handle_outliers(self, method: str = 'iqr', factor: float = 1.5) -> Dict:
        """
        处理异常值
        :param method: 方法 ('iqr', 'zscore')
        :param factor: 因子 (IQR方法通常用1.5)
        :return: 处理信息
        """
        outliers_info = {
            'columns_processed': [],
            'outliers_count': {}
        }
        
        numeric_cols = [col for col, type_ in self.column_types.items() 
                       if type_ == 'numeric']
        
        if not numeric_cols:
            self.cleaning_log.append("✓ 无数值列，跳过异常值处理")
            return outliers_info
        
        self.cleaning_log.append("开始处理异常值...")
        
        for col in numeric_cols:
            if method == 'iqr':
                Q1 = self.cleaned_df[col].quantile(0.25)
                Q3 = self.cleaned_df[col].quantile(0.75)
                IQR = Q3 - Q1
                
                lower_bound = Q1 - factor * IQR
                upper_bound = Q3 + factor * IQR
                
                # 统计异常值数量
                outliers_mask = (self.cleaned_df[col] < lower_bound) | \
                               (self.cleaned_df[col] > upper_bound)
                outliers_count = outliers_mask.sum()
                
                if outliers_count > 0:
                    # 用边界值替换异常值
                    self.cleaned_df.loc[self.cleaned_df[col] < lower_bound, col] = lower_bound
                    self.cleaned_df.loc[self.cleaned_df[col] > upper_bound, col] = upper_bound
                    
                    outliers_info['columns_processed'].append(col)
                    outliers_info['outliers_count'][col] = int(outliers_count)
                    self.cleaning_log.append(
                        f"  - {col}: 处理 {outliers_count} 个异常值 [{lower_bound:.2f}, {upper_bound:.2f}]"
                    )
            
            elif method == 'zscore':
                mean = self.cleaned_df[col].mean()
                std = self.cleaned_df[col].std()
                
                # 统计异常值数量 (Z-score > 3)
                z_scores = np.abs((self.cleaned_df[col] - mean) / std)
                outliers_mask = z_scores > 3
                outliers_count = outliers_mask.sum()
                
                if outliers_count > 0:
                    # 用均值替换异常值
                    self.cleaned_df.loc[outliers_mask, col] = mean
                    
                    outliers_info['columns_processed'].append(col)
                    outliers_info['outliers_count'][col] = int(outliers_count)
                    self.cleaning_log.append(
                        f"  - {col}: 处理 {outliers_count} 个异常值 (Z-score > 3)"
                    )
        
        if not outliers_info['columns_processed']:
            self.cleaning_log.append("✓ 未检测到异常值")
        
        return outliers_info
    
    def fix_data_types(self) -> Dict:
        """
        修正数据类型
        :return: 处理信息
        """
        type_info = {
            'columns_converted': []
        }
        
        self.cleaning_log.append("开始修正数据类型...")
        
        for col in self.cleaned_df.columns:
            original_type = self.cleaned_df[col].dtype
            
            # 尝试转换为数值类型
            if self.column_types.get(col) == 'numeric' and not pd.api.types.is_numeric_dtype(self.cleaned_df[col]):
                try:
                    self.cleaned_df[col] = pd.to_numeric(self.cleaned_df[col], errors='coerce')
                    type_info['columns_converted'].append({
                        'column': col,
                        'from': str(original_type),
                        'to': 'numeric'
                    })
                    self.cleaning_log.append(f"  - {col}: {original_type} → numeric")
                except:
                    pass
            
            # 尝试转换为日期类型
            if self.column_types.get(col) == 'datetime' and not pd.api.types.is_datetime64_any_dtype(self.cleaned_df[col]):
                try:
                    self.cleaned_df[col] = pd.to_datetime(self.cleaned_df[col], errors='coerce')
                    type_info['columns_converted'].append({
                        'column': col,
                        'from': str(original_type),
                        'to': 'datetime'
                    })
                    self.cleaning_log.append(f"  - {col}: {original_type} → datetime")
                except:
                    pass
        
        if not type_info['columns_converted']:
            self.cleaning_log.append("✓ 数据类型无需修正")
        
        return type_info
    
    def auto_clean(self, config: Dict = None) -> Dict:
        """
        一键自动清洗
        :param config: 清洗配置
        :return: 完整清洗报告
        """
        if config is None:
            config = {
                'handle_missing_values': True,
                'missing_strategy': 'auto',
                'remove_duplicates': True,
                'handle_outliers': True,
                'outlier_method': 'iqr',
                'fix_data_types': True
            }
        
        cleaning_report = {
            'original_shape': self.original_df.shape,
            'operations': []
        }
        
        self.cleaning_log = []
        self.cleaning_log.append("=" * 50)
        self.cleaning_log.append("开始数据清洗")
        self.cleaning_log.append("=" * 50)
        
        # 1. 修正数据类型
        if config.get('fix_data_types', True):
            type_info = self.fix_data_types()
            cleaning_report['operations'].append({
                'operation': '数据类型修正',
                'details': type_info
            })
        
        # 2. 删除重复值
        if config.get('remove_duplicates', True):
            dup_info = self.remove_duplicates()
            cleaning_report['operations'].append({
                'operation': '重复值删除',
                'details': dup_info
            })
        
        # 3. 处理缺失值
        if config.get('handle_missing_values', True):
            missing_info = self.handle_missing_values(
                strategy=config.get('missing_strategy', 'auto')
            )
            cleaning_report['operations'].append({
                'operation': '缺失值处理',
                'details': missing_info
            })
        
        # 4. 处理异常值
        if config.get('handle_outliers', True):
            outlier_info = self.handle_outliers(
                method=config.get('outlier_method', 'iqr')
            )
            cleaning_report['operations'].append({
                'operation': '异常值处理',
                'details': outlier_info
            })
        
        # 更新列类型
        self.column_types = detect_column_types(self.cleaned_df)
        
        cleaning_report['cleaned_shape'] = self.cleaned_df.shape
        cleaning_report['cleaning_log'] = self.cleaning_log
        cleaning_report['rows_removed'] = cleaning_report['original_shape'][0] - cleaning_report['cleaned_shape'][0]
        
        self.cleaning_log.append("=" * 50)
        self.cleaning_log.append("数据清洗完成")
        self.cleaning_log.append("=" * 50)
        self.cleaning_log.append(f"原始数据: {cleaning_report['original_shape'][0]} 行 × {cleaning_report['original_shape'][1]} 列")
        self.cleaning_log.append(f"清洗后数据: {cleaning_report['cleaned_shape'][0]} 行 × {cleaning_report['cleaned_shape'][1]} 列")
        self.cleaning_log.append(f"删除行数: {cleaning_report['rows_removed']}")
        
        return cleaning_report
    
    def get_cleaned_data(self) -> pd.DataFrame:
        """
        获取清洗后的数据
        :return: 清洗后的DataFrame
        """
        return self.cleaned_df.copy()
    
    def get_column_types(self) -> Dict:
        """
        获取列类型
        :return: 列类型字典
        """
        return self.column_types.copy()
