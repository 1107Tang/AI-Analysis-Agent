"""
AI数据分析平台 - 主应用
基于Streamlit的Excel数据分析Web应用
"""

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import os
import tempfile
from typing import Dict
from data_cleaner import DataCleaner
from data_analyzer import DataAnalyzer
from chart_generator import ChartGenerator
from report_generator import ReportGenerator
from utils import detect_column_types, generate_data_summary
import config


# 页面配置
st.set_page_config(
    page_title="AI数据分析平台",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 自定义CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        font-weight: bold;
        color: #424242;
        margin-top: 1.5rem;
        margin-bottom: 0.5rem;
    }
    .info-box {
        background-color: #E3F2FD;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1E88E5;
        margin: 1rem 0;
    }
    .success-box {
        background-color: #E8F5E9;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #4CAF50;
        margin: 1rem 0;
    }
    .warning-box {
        background-color: #FFF3E0;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #FF9800;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)


def initialize_session_state():
    """初始化session state"""
    if 'raw_data' not in st.session_state:
        st.session_state.raw_data = None
    if 'cleaned_data' not in st.session_state:
        st.session_state.cleaned_data = None
    if 'cleaning_report' not in st.session_state:
        st.session_state.cleaning_report = None
    if 'analysis_result' not in st.session_state:
        st.session_state.analysis_result = None
    if 'charts' not in st.session_state:
        st.session_state.charts = []
    if 'final_report' not in st.session_state:
        st.session_state.final_report = None
    if 'column_types' not in st.session_state:
        st.session_state.column_types = None


def sidebar_config():
    """侧边栏配置"""
    st.sidebar.title("⚙️ 配置面板")
    
    # API密钥配置
    st.sidebar.subheader("🔑 API配置")
    api_key = st.sidebar.text_input(
        "通义千问 API 密钥",
        value=config.DASHSCOPE_API_KEY if config.DASHSCOPE_API_KEY != "your-api-key-here" else "",
        type="password",
        help="请输入你的通义千问API密钥，用于生成智能分析报告"
    )
    
    if api_key:
        st.session_state.api_key = api_key
    else:
        st.session_state.api_key = config.DASHSCOPE_API_KEY
    
    # 数据清洗配置
    st.sidebar.subheader("🧹 清洗配置")
    handle_missing = st.sidebar.checkbox("处理缺失值", value=True)
    remove_duplicates = st.sidebar.checkbox("删除重复值", value=True)
    handle_outliers = st.sidebar.checkbox("处理异常值", value=True)
    fix_data_types = st.sidebar.checkbox("修正数据类型", value=True)
    
    st.session_state.cleaning_config = {
        'handle_missing_values': handle_missing,
        'missing_strategy': 'auto',
        'remove_duplicates': remove_duplicates,
        'handle_outliers': handle_outliers,
        'outlier_method': 'iqr',
        'fix_data_types': fix_data_types
    }
    
    # 分析配置
    st.sidebar.subheader("📈 分析配置")
    correlation_threshold = st.sidebar.slider(
        "相关性阈值",
        min_value=0.5,
        max_value=0.9,
        value=0.7,
        step=0.05,
        help="高于此值视为强相关"
    )
    st.session_state.correlation_threshold = correlation_threshold
    
    # 模型配置
    st.sidebar.subheader("🤖 模型配置")
    model_choice = st.sidebar.selectbox(
        "选择大模型",
        options=["qwen-turbo", "qwen-plus", "qwen-max"],
        index=0,
        help="qwen-turbo: 快速经济（推荐）, qwen-plus: 平衡模式, qwen-max: 高质量模式"
    )
    st.session_state.model_choice = model_choice
    
    return api_key


def render_header():
    """渲染页面头部"""
    st.markdown('<p class="main-header">📊 AI数据分析平台</p>', unsafe_allow_html=True)
    st.markdown("---")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.info("📁 上传文件")
    with col2:
        st.info("🧹 自动清洗")
    with col3:
        st.info("📈 智能分析")
    with col4:
        st.info("📝 生成报告")


def handle_file_upload():
    """处理文件上传"""
    st.markdown('<p class="sub-header">📁 上传数据文件</p>', unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader(
        "选择数据文件 (支持 Excel 和 CSV 格式)",
        type=['xlsx', 'xls', 'csv'],
        help="支持 Excel (.xlsx, .xls) 和 CSV (.csv) 格式文件"
    )
    
    if uploaded_file is not None:
        try:
            with st.spinner('正在读取文件...'):
                # 获取文件扩展名
                file_extension = uploaded_file.name.split('.')[-1].lower()
                
                # 根据文件类型选择不同的读取方法
                if file_extension == 'csv':
                    # 读取CSV文件
                    # 尝试多种编码
                    for encoding in ['utf-8', 'gbk', 'gb2312', 'utf-8-sig', 'latin1']:
                        try:
                            uploaded_file.seek(0)  # 重置文件指针
                            df = pd.read_csv(uploaded_file, encoding=encoding)
                            st.success(f"✅ 成功读取CSV文件 (编码: {encoding})")
                            break
                        except UnicodeDecodeError:
                            continue
                        except Exception as e:
                            raise Exception(f"读取CSV文件失败: {str(e)}")
                    else:
                        raise Exception("无法识别CSV文件编码，请尝试使用UTF-8编码保存文件")
                else:
                    # 读取Excel文件
                    with tempfile.NamedTemporaryFile(delete=False, suffix=f'.{file_extension}') as tmp_file:
                        tmp_file.write(uploaded_file.getvalue())
                        tmp_file_path = tmp_file.name
                    
                    # 读取数据
                    df = pd.read_excel(tmp_file_path)
                    st.success(f"✅ 成功读取Excel文件")
                    
                    # 删除临时文件
                    os.unlink(tmp_file_path)
                
                # 保存数据到session state
                st.session_state.raw_data = df
                st.session_state.column_types = detect_column_types(df)
                
                st.success(f"✅ 成功读取数据: {df.shape[0]} 行 × {df.shape[1]} 列")
                
        except Exception as e:
            st.error(f"❌ 读取文件失败: {str(e)}")
            return False
    
    return True


def display_raw_data():
    """显示原始数据"""
    if st.session_state.raw_data is None:
        return
    
    st.markdown('<p class="sub-header">📋 原始数据预览</p>', unsafe_allow_html=True)
    
    # 显示数据统计
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("总行数", st.session_state.raw_data.shape[0])
    with col2:
        st.metric("总列数", st.session_state.raw_data.shape[1])
    with col3:
        missing_count = st.session_state.raw_data.isnull().sum().sum()
        st.metric("缺失值", missing_count)
    
    # 显示数据预览
    with st.expander("查看原始数据", expanded=True):
        st.dataframe(st.session_state.raw_data.head(50), use_container_width=True)
    
    # 显示数据信息
    with st.expander("查看数据信息"):
        data_info = generate_data_summary(st.session_state.raw_data, st.session_state.column_types)
        st.text(data_info)


def handle_data_cleaning():
    """处理数据清洗"""
    if st.session_state.raw_data is None:
        st.warning("⚠️ 请先上传数据文件")
        return
    
    st.markdown('<p class="sub-header">🧹 数据清洗</p>', unsafe_allow_html=True)
    
    if st.button("🚀 开始自动清洗", type="primary", use_container_width=True):
        with st.spinner('正在清洗数据...'):
            try:
                # 创建清洗器
                cleaner = DataCleaner(st.session_state.raw_data)
                
                # 执行自动清洗
                cleaning_report = cleaner.auto_clean(st.session_state.cleaning_config)
                
                # 保存结果
                st.session_state.cleaned_data = cleaner.get_cleaned_data()
                st.session_state.cleaning_report = cleaning_report
                st.session_state.column_types = cleaner.get_column_types()
                
                st.success("✅ 数据清洗完成!")
                
            except Exception as e:
                st.error(f"❌ 清洗失败: {str(e)}")
                return
    
    # 显示清洗报告
    if st.session_state.cleaning_report is not None:
        st.markdown('<p class="sub-header">📊 清洗报告</p>', unsafe_allow_html=True)
        
        # 清洗日志
        st.markdown("### 清洗过程")
        for log in st.session_state.cleaning_report['cleaning_log']:
            if log.startswith("="):
                st.markdown("---")
            else:
                st.text(log)
        
        # 显示清洗后数据
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("清洗前", f"{st.session_state.cleaning_report['original_shape'][0]} 行")
        with col2:
            st.metric("清洗后", f"{st.session_state.cleaning_report['cleaned_shape'][0]} 行")
        with col3:
            st.metric("删除行数", st.session_state.cleaning_report['rows_removed'])
        
        # 数据预览
        with st.expander("查看清洗后数据", expanded=True):
            st.dataframe(st.session_state.cleaned_data.head(50), use_container_width=True)
        
        # 下载清洗后数据
        csv = st.session_state.cleaned_data.to_csv(index=False)
        st.download_button(
            label="📥 下载清洗后的数据（CSV格式）",
            data=csv,
            file_name="清洗后的数据.csv",
            mime="text/csv"
        )


def handle_data_analysis():
    """处理数据分析"""
    if st.session_state.cleaned_data is None:
        st.warning("⚠️ 请先进行数据清洗")
        return
    
    st.markdown('<p class="sub-header">📈 数据分析</p>', unsafe_allow_html=True)
    
    if st.button("🔍 开始智能分析", type="primary", use_container_width=True):
        with st.spinner('正在分析数据...'):
            try:
                # 创建分析器
                analyzer = DataAnalyzer(st.session_state.cleaned_data)
                
                # 执行综合分析
                analysis_result = analyzer.comprehensive_analysis()
                
                # 保存结果
                st.session_state.analysis_result = analysis_result
                
                st.success("✅ 数据分析完成!")
                
            except Exception as e:
                st.error(f"❌ 分析失败: {str(e)}")
                return
    
    # 显示分析结果
    if st.session_state.analysis_result is not None:
        result = st.session_state.analysis_result
        
        # 描述性统计
        with st.expander("📊 描述性统计", expanded=True):
            if 'numeric' in result['descriptive_stats']:
                for col, stats in result['descriptive_stats']['numeric'].items():
                    st.markdown(f"**{col}**")
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("均值", f"{stats['mean']:.2f}")
                    with col2:
                        st.metric("中位数", f"{stats['50%']:.2f}")
                    with col3:
                        st.metric("标准差", f"{stats['std']:.2f}")
                    with col4:
                        st.metric("范围", f"[{stats['min']:.2f}, {stats['max']:.2f}]")
                    st.markdown("---")
        
        # 相关性分析
        with st.expander("🔗 相关性分析"):
            strong_corr = result['correlation_analysis'].get('strong_correlations', [])
            if strong_corr:
                st.warning(f"发现 {len(strong_corr)} 个强相关特征")
                for corr in strong_corr[:5]:
                    st.text(f"{corr['col1']} ↔ {corr['col2']}: r={corr['correlation']:.3f}")
            else:
                st.success("未发现强相关特征 (|r| >= 0.7)")
            
            # 显示热力图
            if result['correlation_analysis'].get('correlation_matrix') is not None:
                st.pyplot(plt.figure())
                import seaborn as sns
                corr_matrix = result['correlation_analysis']['correlation_matrix']
                sns.heatmap(corr_matrix, annot=True, cmap='RdBu_r', center=0, fmt='.2f')
                st.pyplot(plt.gcf())
                plt.close()
        
        # 占比分析
        with st.expander("📊 占比分析"):
            if result['proportion_analysis'].get('categories'):
                for col, cats in result['proportion_analysis']['categories'].items():
                    st.markdown(f"**{col}**")
                    for cat, info in list(cats.items())[:5]:
                        st.text(f"  - {cat}: {info['percentage']:.1f}% ({info['count']}条)")


def handle_chart_generation():
    """处理图表生成"""
    if st.session_state.cleaned_data is None:
        st.warning("⚠️ 请先进行数据清洗")
        return
    
    st.markdown('<p class="sub-header">📊 可视化图表</p>', unsafe_allow_html=True)
    
    if st.button("🎨 自动生成图表", type="primary", use_container_width=True):
        with st.spinner('正在生成图表...'):
            try:
                # 创建图表生成器
                chart_gen = ChartGenerator(st.session_state.cleaned_data)
                
                # 生成所有图表
                charts = chart_gen.generate_all_charts()
                
                # 保存结果
                st.session_state.charts = charts
                
                st.success(f"✅ 成功生成 {len(charts)} 个图表!")
                
            except Exception as e:
                st.error(f"❌ 图表生成失败: {str(e)}")
                return
    
    # 显示图表
    if st.session_state.charts:
        st.markdown(f"### 共生成 {len(st.session_state.charts)} 个图表")
        
        for i, chart_info in enumerate(st.session_state.charts, 1):
            st.markdown(f"**图表 {i}: {chart_info['title']}**")
            st.pyplot(chart_info['chart'])
            st.markdown("---")


def handle_report_generation():
    """处理报告生成"""
    if st.session_state.cleaned_data is None:
        st.warning("⚠️ 请先进行数据清洗")
        return
    
    if st.session_state.analysis_result is None:
        st.warning("⚠️ 请先进行数据分析")
        return
    
    st.markdown('<p class="sub-header">📝 智能分析报告</p>', unsafe_allow_html=True)
    
    # 检查API密钥
    if not st.session_state.get('api_key') or st.session_state.api_key == "your-api-key-here":
        st.warning("⚠️ 请在侧边栏配置API密钥")
        return
    
    if st.button("🤖 生成智能报告", type="primary", use_container_width=True):
        with st.spinner('正在调用大模型生成报告，这可能需要1-2分钟...'):
            try:
                # 准备数据信息
                data_info = {
                    'rows': st.session_state.cleaned_data.shape[0],
                    'columns': st.session_state.cleaned_data.shape[1],
                    'column_names': list(st.session_state.cleaned_data.columns),
                    'column_types_summary': str(st.session_state.column_types)
                }
                
                # 准备图表描述
                chart_descriptions = []
                for chart_info in st.session_state.charts:
                    chart_descriptions.append(
                        f"{chart_info['title']} (类型: {chart_info['type']})"
                    )
                
                # 创建报告生成器
                report_gen = ReportGenerator(api_key=st.session_state.api_key)
                
                # 生成报告
                report = report_gen.generate_report(
                    data_info=data_info,
                    cleaning_report=st.session_state.cleaning_report,
                    analysis_result=st.session_state.analysis_result,
                    chart_descriptions=chart_descriptions
                )
                
                # 保存结果
                st.session_state.final_report = report
                
                st.success("✅ 报告生成完成!")
                
            except Exception as e:
                st.error(f"❌ 报告生成失败: {str(e)}")
                return
    
    # 显示报告
    if st.session_state.final_report:
        st.markdown("### 📄 分析报告")
        
        # 复制按钮
        st.markdown(
            """
            <div style="background-color: #E8F5E9; padding: 10px; border-radius: 5px; margin-bottom: 10px;">
            💡 提示: 你可以直接复制下面的报告内容，用于论文、作业或工作汇报
            </div>
            """,
            unsafe_allow_html=True
        )
        
        # 显示报告 (Markdown格式)
        st.markdown(st.session_state.final_report)
        
        # 下载按钮
        st.download_button(
            label="📥 下载分析报告（Markdown格式）",
            data=st.session_state.final_report,
            file_name="数据分析报告.md",
            mime="text/markdown"
        )


def main():
    """主函数"""
    # 初始化
    initialize_session_state()
    
    # 侧边栏配置
    sidebar_config()
    
    # 页面头部
    render_header()
    
    # 主流程
    # 1. 文件上传
    handle_file_upload()
    
    if st.session_state.raw_data is not None:
        # 2. 显示原始数据
        display_raw_data()
        
        st.markdown("---")
        
        # 3. 数据清洗
        handle_data_cleaning()
        
        if st.session_state.cleaned_data is not None:
            st.markdown("---")
            
            # 4. 数据分析
            handle_data_analysis()
            
            st.markdown("---")
            
            # 5. 图表生成
            handle_chart_generation()
            
            st.markdown("---")
            
            # 6. 报告生成
            handle_report_generation()
    
    # 页脚
    st.markdown("---")
    st.markdown(
        """
        <div style="text-align: center; color: #757575; padding: 1rem;">
            <p>📊 AI数据分析平台 | 基于 Streamlit + Pandas + 通义千问大模型</p>
            <p>功能支持: 自动数据清洗 | 智能数据分析 | 可视化图表生成 | AI智能报告</p>
        </div>
        """,
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
