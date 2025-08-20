import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from datetime import datetime
import os

# Set page configuration
st.set_page_config(
    page_title="Tool Call Analysis Dashboard",
    page_icon="🔧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-container {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        text-align: center;
    }
    .success-rate {
        font-size: 2rem;
        font-weight: bold;
        color: #28a745;
    }
    .failure-rate {
        font-size: 2rem;
        font-weight: bold;
        color: #dc3545;
    }
    .timeout-rate {
        font-size: 2rem;
        font-weight: bold;
        color: #ffc107;
    }
    .upload-section {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #dee2e6;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data_from_file(file_path):
    """Load and preprocess data from file path"""
    try:
        df = pd.read_csv(file_path)
        return preprocess_data(df)
    except Exception as e:
        st.error(f"Error loading data from file: {e}")
        return None

@st.cache_data
def load_data_from_upload(uploaded_file):
    """Load and preprocess data from uploaded file"""
    try:
        df = pd.read_csv(uploaded_file)
        return preprocess_data(df)
    except Exception as e:
        st.error(f"Error loading uploaded data: {e}")
        return None

def preprocess_data(df):
    """Common data preprocessing function"""
    try:
        # Clean column names
        df.columns = df.columns.str.strip()
        
        # Handle missing values in key columns
        if 'Tested Language' in df.columns:
            df['Tested Language'] = df['Tested Language'].fillna('Unknown')
        
        if 'Expected Tool Call' in df.columns:
            df['Expected Tool Call'] = df['Expected Tool Call'].fillna('Unknown')
        
        # Convert boolean columns
        if 'Tool Call Matched' in df.columns:
            df['Tool Call Matched'] = df['Tool Call Matched'].map({'TRUE': True, 'FALSE': False, True: True, False: False})
            df['Tool Call Matched'] = df['Tool Call Matched'].fillna(False)
        
        if 'Timed Out' in df.columns:
            df['Timed Out'] = df['Timed Out'].map({'Yes': True, 'No': False, True: True, False: False})
            df['Timed Out'] = df['Timed Out'].fillna(False)
        
        # Parse timestamp
        if 'Timestamp' in df.columns:
            df['Timestamp'] = pd.to_datetime(df['Timestamp'], errors='coerce')
            df = df.dropna(subset=['Timestamp'])  # Remove rows with invalid timestamps
            df['Hour'] = df['Timestamp'].dt.hour
            df['Date'] = df['Timestamp'].dt.date
        
        # Clean tool names for better display
        if 'Expected Tool Call' in df.columns:
            df['Tool Name'] = df['Expected Tool Call'].str.replace('thinkar_device_tool_page_', '', regex=False)
            df['Tool Name'] = df['Tool Name'].str.replace('_', ' ', regex=False).str.title()
            df['Tool Name'] = df['Tool Name'].fillna('Unknown')
        
        return df
    except Exception as e:
        st.error(f"Error preprocessing data: {e}")
        return None

def create_summary_stats(df):
    """Calculate summary statistics"""
    total_tests = len(df)
    successful_calls = df['Tool Call Matched'].sum() if 'Tool Call Matched' in df.columns else 0
    timed_out_calls = df['Timed Out'].sum() if 'Timed Out' in df.columns else 0
    failed_calls = total_tests - successful_calls - timed_out_calls
    
    success_rate = (successful_calls / total_tests * 100) if total_tests > 0 else 0
    timeout_rate = (timed_out_calls / total_tests * 100) if total_tests > 0 else 0
    failure_rate = (failed_calls / total_tests * 100) if total_tests > 0 else 0
    
    return {
        'total_tests': total_tests,
        'successful_calls': successful_calls,
        'timed_out_calls': timed_out_calls,
        'failed_calls': failed_calls,
        'success_rate': success_rate,
        'timeout_rate': timeout_rate,
        'failure_rate': failure_rate
    }

def create_language_analysis(df):
    """Analyze results by language"""
    if 'Tested Language' not in df.columns:
        return None
    
    lang_stats = df.groupby('Tested Language').agg({
        'Tool Call Matched': ['count', 'sum'],
        'Timed Out': 'sum'
    }).round(2)
    
    lang_stats.columns = ['Total Tests', 'Successful', 'Timed Out']
    lang_stats['Failed'] = lang_stats['Total Tests'] - lang_stats['Successful'] - lang_stats['Timed Out']
    lang_stats['Success Rate (%)'] = (lang_stats['Successful'] / lang_stats['Total Tests'] * 100).round(1)
    lang_stats['Timeout Rate (%)'] = (lang_stats['Timed Out'] / lang_stats['Total Tests'] * 100).round(1)
    
    return lang_stats

def create_tool_analysis(df):
    """Analyze results by tool type"""
    if 'Tool Name' not in df.columns:
        return None
    
    tool_stats = df.groupby('Tool Name').agg({
        'Tool Call Matched': ['count', 'sum'],
        'Timed Out': 'sum'
    }).round(2)
    
    tool_stats.columns = ['Total Tests', 'Successful', 'Timed Out']
    tool_stats['Failed'] = tool_stats['Total Tests'] - tool_stats['Successful'] - tool_stats['Timed Out']
    tool_stats['Success Rate (%)'] = (tool_stats['Successful'] / tool_stats['Total Tests'] * 100).round(1)
    tool_stats['Timeout Rate (%)'] = (tool_stats['Timed Out'] / tool_stats['Total Tests'] * 100).round(1)
    
    return tool_stats.sort_values('Success Rate (%)', ascending=False)

def create_heatmap(df):
    """Create a heatmap of success rates by language and tool"""
    if 'Tested Language' not in df.columns or 'Tool Name' not in df.columns:
        return None
    
    # Create pivot table
    pivot_success = df.pivot_table(
        values='Tool Call Matched', 
        index='Tool Name', 
        columns='Tested Language', 
        aggfunc='mean'
    ) * 100
    
    pivot_count = df.pivot_table(
        values='Tool Call Matched', 
        index='Tool Name', 
        columns='Tested Language', 
        aggfunc='count'
    )
    
    # Create heatmap
    fig = go.Figure(data=go.Heatmap(
        z=pivot_success.values,
        x=pivot_success.columns,
        y=pivot_success.index,
        colorscale='RdYlGn',
        text=pivot_count.values,
        texttemplate="n=%{text}<br>%{z:.1f}%",
        textfont={"size": 10},
        colorbar=dict(title="Success Rate (%)")
    ))
    
    fig.update_layout(
        title="Success Rate Heatmap by Tool and Language",
        xaxis_title="Language",
        yaxis_title="Tool Type",
        height=max(400, len(pivot_success.index) * 50)
    )
    
    return fig

def main():
    st.markdown('<h1 class="main-header">🔧 Tool Call Analysis Dashboard</h1>', unsafe_allow_html=True)
    
    # Sidebar for file selection and filters
    st.sidebar.header("Data Source")
    
    # File upload section with improved styling
    st.sidebar.markdown('<div class="upload-section">', unsafe_allow_html=True)
    st.sidebar.subheader("📁 Upload CSV File")
    uploaded_file = st.sidebar.file_uploader(
        "Choose a CSV file", 
        type="csv",
        help="Upload your tool call analysis CSV file"
    )
    st.sidebar.markdown('</div>', unsafe_allow_html=True)
    
    # File path fallback
    st.sidebar.subheader("📂 Or Use File Path")
    use_file_path = st.sidebar.checkbox(
        "Use file path instead", 
        value=False,
        help="Check this to use a file path instead of upload"
    )
    
    df = None
    
    if uploaded_file is not None and not use_file_path:
        # Load data from uploaded file
        st.sidebar.success(f"✅ File uploaded: {uploaded_file.name}")
        df = load_data_from_upload(uploaded_file)
        
    elif use_file_path:
        # File path input (fallback option)
        file_path = st.sidebar.text_input(
            "CSV File Path", 
            value="tool_call_results/Tool Testing Framework Results @ 08.19.csv",
            help="Enter the path to your CSV file"
        )
        
        # Check if file exists
        if os.path.exists(file_path):
            st.sidebar.success(f"✅ File found: {os.path.basename(file_path)}")
            df = load_data_from_file(file_path)
        else:
            st.sidebar.error(f"❌ File not found: {file_path}")
            st.error(f"File not found: {file_path}")
            st.info("Please check the file path and make sure the file exists, or upload a file using the upload option above.")
    else:
        # No file selected
        st.info("👆 Please upload a CSV file using the sidebar or check 'Use file path instead' to enter a file path.")
        st.markdown("""
        ### Expected CSV Format
        Your CSV file should contain columns like:
        - `Tested Language` - Programming language being tested
        - `Expected Tool Call` - Name of the tool being called
        - `Tool Call Matched` - TRUE/FALSE indicating success
        - `Timed Out` - Yes/No indicating if the call timed out
        - `Timestamp` - When the test was performed
        """)
        return
    
    if df is None or len(df) == 0:
        st.warning("No valid data loaded. Please check your file.")
        return
    
    # Display data info
    st.sidebar.markdown("---")
    st.sidebar.subheader("📊 Data Info")
    st.sidebar.info(f"**Rows:** {len(df)}\n**Columns:** {len(df.columns)}")
    
    # Sidebar filters
    st.sidebar.subheader("🔍 Filters")
    
    # Language filter
    if 'Tested Language' in df.columns:
        # Filter out NaN values and convert to string
        unique_languages = df['Tested Language'].dropna().astype(str).unique()
        languages = ['All'] + sorted(unique_languages.tolist())
        selected_language = st.sidebar.selectbox("Select Language", languages)
        
        if selected_language != 'All':
            df = df[df['Tested Language'] == selected_language]
    
    # Tool filter
    if 'Tool Name' in df.columns:
        # Filter out NaN values and convert to string
        unique_tools = df['Tool Name'].dropna().astype(str).unique()
        tools = ['All'] + sorted(unique_tools.tolist())
        selected_tool = st.sidebar.selectbox("Select Tool", tools)
        
        if selected_tool != 'All':
            df = df[df['Tool Name'] == selected_tool]
    
    # Date range filter
    if 'Timestamp' in df.columns and len(df) > 0:
        try:
            date_range = st.sidebar.date_input(
                "Select Date Range",
                value=(df['Date'].min(), df['Date'].max()),
                min_value=df['Date'].min(),
                max_value=df['Date'].max()
            )
            
            if len(date_range) == 2:
                df = df[(df['Date'] >= date_range[0]) & (df['Date'] <= date_range[1])]
        except Exception as e:
            st.sidebar.warning(f"Date filter error: {e}")
            # Continue without date filtering
    
    # Display summary statistics
    stats = create_summary_stats(df)
    
    st.subheader("📊 Overall Performance Summary")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "Total Tests", 
            stats['total_tests'],
            help="Total number of tool call tests performed"
        )
    
    with col2:
        st.metric(
            "Success Rate", 
            f"{stats['success_rate']:.1f}%",
            help="Percentage of successful tool calls"
        )
    
    with col3:
        st.metric(
            "Timeout Rate", 
            f"{stats['timeout_rate']:.1f}%",
            help="Percentage of calls that timed out"
        )
    
    with col4:
        st.metric(
            "Failure Rate", 
            f"{stats['failure_rate']:.1f}%",
            help="Percentage of failed calls (excluding timeouts)"
        )
    
    # Create tabs for different views
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["📈 Overview", "🌍 By Language", "🔧 By Tool", "🎯 Heatmap", "📋 Raw Data"])
    
    with tab1:
        st.subheader("Performance Overview")
        
        # Pie chart for overall results
        col1, col2 = st.columns(2)
        
        with col1:
            labels = ['Successful', 'Timed Out', 'Failed']
            values = [stats['successful_calls'], stats['timed_out_calls'], stats['failed_calls']]
            colors = ['#28a745', '#ffc107', '#dc3545']
            
            fig_pie = go.Figure(data=[go.Pie(
                labels=labels, 
                values=values,
                marker_colors=colors,
                textinfo='label+percent',
                textposition='outside'
            )])
            fig_pie.update_layout(title="Overall Test Results Distribution")
            st.plotly_chart(fig_pie, use_container_width=True)
        
        with col2:
            # Timeline chart if timestamp is available
            if 'Timestamp' in df.columns:
                hourly_success = df.groupby('Hour')['Tool Call Matched'].mean() * 100
                
                fig_timeline = go.Figure()
                fig_timeline.add_trace(go.Scatter(
                    x=hourly_success.index,
                    y=hourly_success.values,
                    mode='lines+markers',
                    name='Success Rate',
                    line=dict(color='#28a745', width=3),
                    marker=dict(size=8)
                ))
                
                fig_timeline.update_layout(
                    title="Success Rate by Hour of Day",
                    xaxis_title="Hour",
                    yaxis_title="Success Rate (%)",
                    yaxis=dict(range=[0, 100])
                )
                st.plotly_chart(fig_timeline, use_container_width=True)
    
    with tab2:
        st.subheader("Performance by Language")
        lang_stats = create_language_analysis(df)
        
        if lang_stats is not None:
            st.dataframe(lang_stats, use_container_width=True)
            
            # Bar chart for language comparison
            fig_lang = go.Figure()
            
            languages = lang_stats.index
            fig_lang.add_trace(go.Bar(
                name='Successful',
                x=languages,
                y=lang_stats['Successful'],
                marker_color='#28a745'
            ))
            fig_lang.add_trace(go.Bar(
                name='Timed Out',
                x=languages,
                y=lang_stats['Timed Out'],
                marker_color='#ffc107'
            ))
            fig_lang.add_trace(go.Bar(
                name='Failed',
                x=languages,
                y=lang_stats['Failed'],
                marker_color='#dc3545'
            ))
            
            fig_lang.update_layout(
                title="Test Results by Language",
                xaxis_title="Language",
                yaxis_title="Number of Tests",
                barmode='stack'
            )
            st.plotly_chart(fig_lang, use_container_width=True)
    
    with tab3:
        st.subheader("Performance by Tool Type")
        tool_stats = create_tool_analysis(df)
        
        if tool_stats is not None:
            st.dataframe(tool_stats, use_container_width=True)
            
            # Horizontal bar chart for tool comparison
            fig_tool = go.Figure()
            
            fig_tool.add_trace(go.Bar(
                name='Success Rate',
                y=tool_stats.index,
                x=tool_stats['Success Rate (%)'],
                orientation='h',
                marker_color='#28a745'
            ))
            
            fig_tool.update_layout(
                title="Success Rate by Tool Type",
                xaxis_title="Success Rate (%)",
                yaxis_title="Tool Type",
                height=max(400, len(tool_stats) * 40)
            )
            st.plotly_chart(fig_tool, use_container_width=True)
    
    with tab4:
        st.subheader("Success Rate Heatmap")
        heatmap_fig = create_heatmap(df)
        
        if heatmap_fig is not None:
            st.plotly_chart(heatmap_fig, use_container_width=True)
        else:
            st.info("Heatmap requires both language and tool data")
    
    with tab5:
        st.subheader("Raw Data")
        st.dataframe(df, use_container_width=True)
        
        # Download button for filtered data
        csv_download = df.to_csv(index=False)
        st.download_button(
            label="📥 Download Filtered Data as CSV",
            data=csv_download,
            file_name=f"filtered_tool_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv"
        )
    
    # Footer
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: gray;'>"
        "Tool Call Analysis Dashboard | Built with Streamlit"
        "</div>",
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()
