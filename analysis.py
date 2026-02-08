import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from textblob import TextBlob
from collections import Counter
import re
import os

# --- Page Configuration ---
st.set_page_config(
    page_title="소셜 미디어 분석 대시보드",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- 1. Load Data ---
@st.cache_data
def load_data():
    # Try finding the file in the current directory or 'datasets' folder
    possible_paths = [
        'social_media_comments.csv',
        'datasets/social_media_comments.csv'
    ]
    file_path = None
    for path in possible_paths:
        if os.path.exists(path):
            file_path = path
            break
    
    if file_path is None:
        raise FileNotFoundError("데이터 파일(social_media_comments.csv)을 찾을 수 없습니다. 현재 디렉토리 또는 datasets 폴더에 파일을 넣어주세요.")

    df = pd.read_csv(file_path)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df['date'] = df['timestamp'].dt.date
    return df

try:
    df = load_data()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

# --- 2. Sentiment Analysis ---
def get_sentiment_korean(text):
    analysis = TextBlob(text)
    polarity = analysis.sentiment.polarity
    if polarity > 0.5: return '매우 긍정', 2, '#5C6BC0'  # Soft Indigo
    elif polarity > 0.1: return '긍정', 1, '#90CAF9'       # Soft Blue
    elif polarity > -0.1: return '중립', 0, '#E0E0E0'      # Soft Grey
    elif polarity > -0.5: return '부정', -1, '#FFAB91'     # Soft Orange
    else: return '매우 부정', -2, '#EF5350'               # Soft Red

# Adding sentiment columns
features = df['comment'].apply(get_sentiment_korean)
df['sentiment_label'] = [f[0] for f in features]
df['sentiment_score'] = [f[1] for f in features]
df['color'] = [f[2] for f in features]

# --- 3. Keyword Analysis ---
def get_top_keywords(texts, n=10):
    text = ' '.join(texts).lower()
    text = re.sub(r'[^\w\s]', '', text)
    words = text.split()
    stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'is', 'are', 'was', 'were', 'to', 'of', 'in', 'on', 'for', 'with', 'it', 'this', 'that', 'my', 'i', 'so', 'very', 'just', 'not', 'have', 'had', 'be', 'as', 'at', 'do', 'from', 'by', 'will', 'would', 'can', 'could'}
    words = [w for w in words if w not in stop_words and len(w) > 2]
    return Counter(words).most_common(n)

# --- Sidebar Filters ---
st.sidebar.header("필터 설정")
selected_platform = st.sidebar.multiselect(
    "플랫폼 선택",
    options=df['platform'].unique(),
    default=df['platform'].unique()
)

start_date = st.sidebar.date_input("시작 날짜", df['date'].min())
end_date = st.sidebar.date_input("종료 날짜", df['date'].max())

# Apply Filters
mask = (df['platform'].isin(selected_platform)) & \
       (df['date'] >= start_date) & \
       (df['date'] <= end_date)
filtered_df = df[mask]

# --- Main Dashboard ---
st.title("📊 소셜 미디어 분석 대시보드 (Streamlit Ver.)")
st.markdown("실제 데이터를 기반으로 한 **감성 분석** 및 **키워드 트렌드** 리포트입니다.")

# KPI Metrics
total_comments = len(filtered_df)
pos_count = len(filtered_df[filtered_df['sentiment_score'] > 0])
neg_count = len(filtered_df[filtered_df['sentiment_score'] < 0])
pos_ratio = (pos_count / total_comments * 100) if total_comments > 0 else 0
neg_ratio = (neg_count / total_comments * 100) if total_comments > 0 else 0

col1, col2, col3 = st.columns(3)
col1.metric("총 댓글 수", f"{total_comments} 건")
col2.metric("긍정 비율 (Positive)", f"{pos_ratio:.1f}%")
col3.metric("부정 비율 (Negative)", f"{neg_ratio:.1f}%")

st.markdown("---")

# Row 1: Sentiment Trend & Platform Share
col_left, col_right = st.columns([2, 1])

with col_left:
    st.subheader("📆 일자별 감성 트렌드")
    sentiment_trend = filtered_df.groupby(['date', 'sentiment_label']).size().unstack(fill_value=0)
    sentiment_colors = {'매우 긍정': '#5C6BC0', '긍정': '#90CAF9', '중립': '#E0E0E0', '부정': '#FFAB91', '매우 부정': '#EF5350'}
    
    fig_trend = go.Figure()
    for sentiment in ['매우 긍정', '긍정', '중립', '부정', '매우 부정']:
        if sentiment in sentiment_trend.columns:
            fig_trend.add_trace(go.Scatter(
                x=sentiment_trend.index, y=sentiment_trend[sentiment],
                mode='lines', name=sentiment,
                line=dict(color=sentiment_colors[sentiment], width=3),
                stackgroup='one'
            ))
    fig_trend.update_layout(height=400, margin=dict(l=20, r=20, t=30, b=20), xaxis_title="날짜", yaxis_title="댓글 수")
    st.plotly_chart(fig_trend, use_container_width=True)

with col_right:
    st.subheader("📱 플랫폼 점유율")
    plat_counts = filtered_df['platform'].value_counts()
    fig_pie = px.pie(
        values=plat_counts.values, names=plat_counts.index,
        color_discrete_sequence=px.colors.qualitative.Pastel
    )
    fig_pie.update_traces(textposition='inside', textinfo='percent+label')
    fig_pie.update_layout(height=400, margin=dict(l=20, r=20, t=30, b=20), showlegend=False)
    st.plotly_chart(fig_pie, use_container_width=True)

st.markdown("---")

# Row 2: Platform Sentiment & Keywords
col_left2, col_right2 = st.columns(2)

with col_left2:
    st.subheader("❤️ 플랫폼별 평균 감성 점수")
    plat_sentiment = filtered_df.groupby('platform')['sentiment_score'].mean().sort_values()
    colors = ['#EF5350' if x < 0 else '#5C6BC0' for x in plat_sentiment.values]
    
    fig_bar = go.Figure(go.Bar(
        x=plat_sentiment.index, y=plat_sentiment.values,
        marker_color=colors,
        text=[f"{x:.2f}" for x in plat_sentiment.values], textposition='auto'
    ))
    fig_bar.update_layout(height=350, yaxis_title="평균 감성 점수 (-2 ~ +2)")
    st.plotly_chart(fig_bar, use_container_width=True)

with col_right2:
    st.subheader("🔑 Top 10 키워드 (빈도)")
    top_keywords = get_top_keywords(filtered_df['comment'])
    if top_keywords:
        keywords, counts = zip(*top_keywords)
        fig_kw = px.bar(
            x=counts, y=keywords, orientation='h',
            labels={'x': '빈도', 'y': '키워드'},
            color=counts, color_continuous_scale='Teal'
        )
        fig_kw.update_layout(height=350, yaxis={'categoryorder':'total ascending'})
        st.plotly_chart(fig_kw, use_container_width=True)
    else:
        st.info("데이터가 충분하지 않아 키워드를 추출할 수 없습니다.")

st.markdown("---")

# Row 3: Recent Negative Comments Table
st.subheader("🚨 최근 주요 부정 댓글 (모니터링)")
neg_comments = filtered_df[filtered_df['sentiment_score'] < 0].sort_values('timestamp', ascending=False)
st.dataframe(
    neg_comments[['timestamp', 'platform', 'comment', 'sentiment_label']],
    column_config={
        "timestamp": "일시",
        "platform": "플랫폼",
        "comment": "댓글 내용",
        "sentiment_label": "감성"
    },
    use_container_width=True,
    height=300
)
