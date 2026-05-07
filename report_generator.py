"""
智能报告生成模块
使用通义千问API生成中文数据分析报告
"""

import pandas as pd
import numpy as np
from typing import Dict, List
from dashscope import Generation
import config


class ReportGenerator:
    """智能报告生成器"""
    
    def __init__(self, api_key: str = None):
        """
        初始化报告生成器
        :param api_key: 通义千问API密钥
        """
        self.api_key = api_key or config.DASHSCOPE_API_KEY
        self.model = config.LLM_MODEL
    
    def build_prompt(self, 
                    data_info: Dict,
                    cleaning_report: Dict = None,
                    analysis_result: Dict = None,
                    chart_descriptions: List[str] = None) -> str:
        """
        构建提示词
        :param data_info: 数据基本信息
        :param cleaning_report: 清洗报告
        :param analysis_result: 分析结果
        :param chart_descriptions: 图表描述列表
        :return: 提示词字符串
        """
        prompt_parts = []
        
        # 系统指令
        prompt_parts.append("""
你是一位专业的数据分析师，擅长撰写高质量的数据分析报告。
请根据以下提供的数据信息，生成一份专业、详细、结构化的中文数据分析报告。

报告要求：
1. 使用专业的数据分析术语
2. 结构清晰，逻辑严谨
3. 包含数据解读、关键发现、结论和建议
4. 适合用于论文、作业或工作汇报
5. 使用Markdown格式
""")
        
        # 1. 数据概况
        prompt_parts.append("\n## 数据基本信息")
        prompt_parts.append(f"- 数据行数: {data_info.get('rows', 0)}")
        prompt_parts.append(f"- 数据列数: {data_info.get('columns', 0)}")
        prompt_parts.append(f"- 列名: {', '.join(data_info.get('column_names', []))}")
        prompt_parts.append(f"- 数据类型分布: {data_info.get('column_types_summary', '')}")
        
        # 2. 数据清洗记录
        if cleaning_report:
            prompt_parts.append("\n## 数据清洗记录")
            operations = cleaning_report.get('operations', [])
            for op in operations:
                prompt_parts.append(f"\n### {op['operation']}")
                details = op['details']
                if op['operation'] == '缺失值处理':
                    for col, strategy in details.get('strategy_used', {}).items():
                        prompt_parts.append(f"- {col}: 采用{strategy}")
                elif op['operation'] == '重复值删除':
                    prompt_parts.append(f"- 删除重复行: {details.get('duplicates_removed', 0)} 条")
                elif op['operation'] == '异常值处理':
                    for col, count in details.get('outliers_count', {}).items():
                        prompt_parts.append(f"- {col}: 处理 {count} 个异常值")
                elif op['operation'] == '数据类型修正':
                    for conv in details.get('columns_converted', []):
                        prompt_parts.append(f"- {conv['column']}: {conv['from']} → {conv['to']}")
            
            prompt_parts.append(f"\n清洗前: {cleaning_report.get('original_shape', [0, 0])}")
            prompt_parts.append(f"清洗后: {cleaning_report.get('cleaned_shape', [0, 0])}")
        
        # 3. 描述性统计
        if analysis_result and 'descriptive_stats' in analysis_result:
            prompt_parts.append("\n## 描述性统计结果")
            
            if 'numeric' in analysis_result['descriptive_stats']:
                prompt_parts.append("\n### 数值列统计")
                for col, stats in analysis_result['descriptive_stats']['numeric'].items():
                    prompt_parts.append(f"\n**{col}**:")
                    prompt_parts.append(f"- 均值: {stats['mean']:.2f}")
                    prompt_parts.append(f"- 中位数: {stats['50%']:.2f}")
                    prompt_parts.append(f"- 标准差: {stats['std']:.2f}")
                    prompt_parts.append(f"- 范围: [{stats['min']:.2f}, {stats['max']:.2f}]")
            
            if 'categorical' in analysis_result['descriptive_stats']:
                prompt_parts.append("\n### 分类列统计")
                for col, stats in analysis_result['descriptive_stats']['categorical'].items():
                    prompt_parts.append(f"\n**{col}**:")
                    prompt_parts.append(f"- 唯一值数量: {stats['unique_count']}")
                    prompt_parts.append(f"- 最常见值: {stats['most_common']['value']} (出现{stats['most_common']['count']}次)")
        
        # 4. 相关性分析
        if analysis_result and 'correlation_analysis' in analysis_result:
            prompt_parts.append("\n## 相关性分析")
            
            strong_corr = analysis_result['correlation_analysis'].get('strong_correlations', [])
            if strong_corr:
                prompt_parts.append("\n### 强相关特征 (|r| >= 0.7)")
                for corr in strong_corr[:5]:
                    strength = "强正相关" if corr['correlation'] > 0 else "强负相关"
                    prompt_parts.append(
                        f"- {corr['col1']} 与 {corr['col2']}: r={corr['correlation']:.3f} ({strength})"
                    )
            else:
                prompt_parts.append("\n未发现强相关特征 (|r| >= 0.7)")
            
            top_corr = analysis_result['correlation_analysis'].get('top_correlations', [])
            if top_corr:
                prompt_parts.append("\n### 相关性排名前5")
                for i, corr in enumerate(top_corr[:5], 1):
                    prompt_parts.append(
                        f"{i}. {corr['col1']} ↔ {corr['col2']}: |r|={corr['abs_correlation']:.3f}"
                    )
        
        # 5. 分布分析
        if analysis_result and 'distribution_analysis' in analysis_result:
            prompt_parts.append("\n## 数据分布特征")
            
            numeric_dist = analysis_result['distribution_analysis'].get('numeric_distributions', {})
            if numeric_dist:
                for col, dist in numeric_dist.items():
                    prompt_parts.append(f"\n**{col}**:")
                    prompt_parts.append(f"- 偏度 (Skewness): {dist['skewness']:.3f}")
                    skew_desc = "右偏(正偏)" if dist['skewness'] > 0.5 else ("左偏(负偏)" if dist['skewness'] < -0.5 else "近似对称")
                    prompt_parts.append(f"- 分布形态: {skew_desc}")
                    prompt_parts.append(f"- 峰度 (Kurtosis): {dist['kurtosis']:.3f}")
                    prompt_parts.append(f"- 变异系数: {dist['cv']:.3f}")
        
        # 6. 趋势分析
        if analysis_result and 'trend_analysis' in analysis_result:
            trend = analysis_result['trend_analysis']
            if trend.get('has_datetime'):
                prompt_parts.append("\n## 时间趋势分析")
                for col, trend_data in trend.get('trends', {}).items():
                    prompt_parts.append(f"\n**{col}**:")
                    prompt_parts.append(f"- 总体变化: {trend_data['overall_change']:.2f}%")
                    prompt_parts.append(f"- 平均变化率: {trend_data['avg_change']:.2f}%")
                    prompt_parts.append(f"- 最大增幅: {trend_data['max_increase']:.2f}%")
                    prompt_parts.append(f"- 最大降幅: {trend_data['max_decrease']:.2f}%")
                    prompt_parts.append(f"- 波动性: {trend_data['volatility']:.2f}%")
        
        # 7. 占比分析
        if analysis_result and 'proportion_analysis' in analysis_result:
            prompt_parts.append("\n## 分类占比分析")
            
            categories = analysis_result['proportion_analysis'].get('categories', {})
            for col, cats in categories.items():
                prompt_parts.append(f"\n**{col}**:")
                for cat, info in list(cats.items())[:5]:
                    prompt_parts.append(f"- {cat}: {info['percentage']:.1f}% ({info['count']}条)")
        
        # 8. 图表描述
        if chart_descriptions:
            prompt_parts.append("\n## 可视化图表说明")
            for desc in chart_descriptions:
                prompt_parts.append(f"- {desc}")
        
        # 报告生成要求
        prompt_parts.append("""
## 报告生成任务

请基于以上数据信息，生成一份完整的数据分析报告，包含以下章节：

# 数据分析报告

## 一、数据概况
- 数据来源和规模
- 数据结构和类型
- 数据质量评估

## 二、数据清洗过程
- 清洗步骤说明
- 处理的数据质量问题
- 清洗前后对比

## 三、描述性统计分析
- 数值变量的集中趋势和离散程度
- 分类变量的分布特征
- 关键统计指标解读

## 四、关键发现
- 重要相关性分析
- 数据分布特征
- 时间趋势（如适用）
- 类别占比情况
- 异常值和数据质量问题

## 五、可视化解读
- 各图表反映的核心信息
- 数据模式和规律

## 六、结论与建议
- 主要结论总结
- 业务建议
- 后续分析方向

## 七、分析局限性
- 数据限制
- 分析方法限制
- 改进建议

请确保报告：
1. 专业、准确、逻辑清晰
2. 使用数据支撑观点
3. 提供可操作的建议
4. 适合用于正式场合（论文/汇报）
""")
        
        return "\n".join(prompt_parts)
    
    def call_llm_api(self, prompt: str, max_tokens: int = 3000) -> str:
        """
        调用通义千问API
        :param prompt: 提示词
        :param max_tokens: 最大生成token数
        :return: 生成的报告文本
        """
        try:
            # 设置API密钥
            import dashscope
            dashscope.api_key = self.api_key
            
            response = Generation.call(
                model=self.model,
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=0.7,
                top_p=0.8
            )
            
            if response.status_code == 200:
                return response.output.text
            else:
                return f"API调用失败: {response.code} - {response.message}"
        
        except Exception as e:
            return f"调用大模型API时发生错误: {str(e)}"
    
    def generate_report(self,
                       data_info: Dict,
                       cleaning_report: Dict = None,
                       analysis_result: Dict = None,
                       chart_descriptions: List[str] = None) -> str:
        """
        生成完整的数据分析报告
        :param data_info: 数据基本信息
        :param cleaning_report: 清洗报告
        :param analysis_result: 分析结果
        :param chart_descriptions: 图表描述列表
        :return: 生成的报告文本
        """
        # 构建提示词
        prompt = self.build_prompt(
            data_info=data_info,
            cleaning_report=cleaning_report,
            analysis_result=analysis_result,
            chart_descriptions=chart_descriptions
        )
        
        # 调用API生成报告
        report = self.call_llm_api(prompt)
        
        return report
