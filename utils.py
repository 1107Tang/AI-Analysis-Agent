"""
工具函数模块
提供通用的辅助功能
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import os


def load_excel_file(file_path: str, sheet_name=None) -> pd.DataFrame:
    """
    读取Excel文件
    :param file_path: Excel文件路径
    :param sheet_name: 工作表名称,None表示读取第一个
    :return: DataFrame
    """
    try:
        df = pd.read_excel(file_path, sheet_name=sheet_name)
        return df
    except Exception as e:
        raise Exception(f"读取Excel文件失败: {str(e)}")


def detect_column_types(df: pd.DataFrame) -> Dict[str, str]:
    """
    智能检测列类型
    :param df: DataFrame
    :return: 字典 {列名: 类型}
    类型包括: 'numeric', 'categorical', 'datetime', 'text'
    """
    column_types = {}
    
    for col in df.columns:
        # 检查是否为日期类型
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            column_types[col] = 'datetime'
            continue
        
        # 尝试转换为日期
        try:
            pd.to_datetime(df[col].dropna())
            if df[col].nunique() < len(df) * 0.9:  # 不是每行都不同
                column_types[col] = 'datetime'
                continue
        except:
            pass
        
        # 检查是否为数值类型
        if pd.api.types.is_numeric_dtype(df[col]):
            column_types[col] = 'numeric'
            continue
        
        # 尝试转换为数值
        try:
            pd.to_numeric(df[col].dropna())
            column_types[col] = 'numeric'
            continue
        except:
            pass
        
        # 检查是否为分类变量 (唯一值较少)
        unique_ratio = df[col].nunique() / len(df.dropna(subset=[col]))
        if unique_ratio < 0.1 and df[col].nunique() < 50:
            column_types[col] = 'categorical'
            continue
        
        # 默认为文本类型
        column_types[col] = 'text'
    
    return column_types


def save_chart(fig, filename: str) -> str:
    """
    保存图表到临时文件
    :param fig: matplotlib figure对象
    :param filename: 文件名
    :return: 文件路径
    """
    import tempfile
    
    # 创建临时目录
    temp_dir = tempfile.mkdtemp()
    file_path = os.path.join(temp_dir, filename)
    
    fig.savefig(file_path, bbox_inches='tight', dpi=100)
    return file_path


def format_number(num, decimals: int = 2) -> str:
    """
    格式化数字显示
    :param num: 数字
    :param decimals: 小数位数
    :return: 格式化后的字符串
    """
    if pd.isna(num):
        return "N/A"
    
    if abs(num) >= 1000000:
        return f"{num/1000000:.{decimals}f}M"
    elif abs(num) >= 1000:
        return f"{num/1000:.{decimals}f}K"
    else:
        return f"{num:.{decimals}f}"


def get_dataframe_info(df: pd.DataFrame) -> str:
    """
    获取DataFrame的详细信息字符串
    :param df: DataFrame
    :return: 信息字符串
    """
    info_lines = []
    info_lines.append(f"数据集形状: {df.shape[0]} 行 × {df.shape[1]} 列")
    info_lines.append(f"\n列名及类型:")
    
    for col in df.columns:
        dtype = df[col].dtype
        null_count = df[col].isnull().sum()
        unique_count = df[col].nunique()
        info_lines.append(f"  - {col}: {dtype}, 缺失值: {null_count}, 唯一值: {unique_count}")
    
    return "\n".join(info_lines)


def generate_data_summary(df: pd.DataFrame, column_types: Dict[str, str]) -> str:
    """
    生成数据摘要信息
    :param df: DataFrame
    :param column_types: 列类型字典
    :return: 摘要字符串
    """
    summary = []
    summary.append("=" * 60)
    summary.append("数据概览")
    summary.append("=" * 60)
    summary.append(f"总行数: {len(df)}")
    summary.append(f"总列数: {len(df.columns)}")
    summary.append(f"总缺失值: {df.isnull().sum().sum()}")
    summary.append(f"缺失率: {df.isnull().sum().sum() / (len(df) * len(df.columns)) * 100:.2f}%")
    summary.append("")
    
    # 按类型统计
    type_counts = {}
    for col_type in column_types.values():
        type_counts[col_type] = type_counts.get(col_type, 0) + 1
    
    summary.append("列类型分布:")
    for col_type, count in type_counts.items():
        summary.append(f"  - {col_type}: {count} 列")
    
    summary.append("")
    summary.append("数值列统计摘要:")
    numeric_cols = [col for col, type_ in column_types.items() if type_ == 'numeric']
    if numeric_cols:
        summary.append(df[numeric_cols].describe().to_string())
    
    return "\n".join(summary)
