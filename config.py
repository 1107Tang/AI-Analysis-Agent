"""
配置文件
存储API密钥和默认参数配置
"""

# 通义千问 API 配置
# 请在此处填入你的通义千问 API 密钥
# 获取地址: https://bailian.console.aliyun.com/
DASHSCOPE_API_KEY = "your-api-key-here"

# 大模型配置
LLM_MODEL = "qwen-turbo"  # 可选: qwen-turbo, qwen-plus, qwen-max

# 数据清洗默认配置
CLEANING_CONFIG = {
    "missing_value_threshold": 0.5,  # 缺失率超过此值的列建议删除 (50%)
    "handle_missing_values": True,   # 是否处理缺失值
    "remove_duplicates": True,       # 是否删除重复值
    "handle_outliers": True,         # 是否处理异常值
    "fix_data_types": True,          # 是否修正数据类型
}

# 图表配置
CHART_CONFIG = {
    "figure_size": (10, 6),          # 默认图表大小
    "dpi": 100,                      # 图片分辨率
    "style": "seaborn-v0_8-whitegrid",  # 图表风格
    "max_categories_for_pie": 10,    # 饼图最大类别数
}

# 分析配置
ANALYSIS_CONFIG = {
    "correlation_threshold": 0.7,    # 强相关性阈值
    "top_correlations": 5,           # 显示前N个最强相关性
}
