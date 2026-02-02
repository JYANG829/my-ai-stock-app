import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
from sklearn.ensemble import RandomForestClassifier

# --- 1. 基礎設定與持久化 ---
WATCHLIST_FILE = "my_watchlist.csv"
st.set_page_config(page_title="Joseph's AI Trading Hub", layout="wide")

def load_watchlist():
    if os.path.exists(WATCHLIST_FILE):
        return pd.read_csv(WATCHLIST_FILE)['ticker'].tolist()
    return ["2330.TW", "NVDA", "TSLA"]

def save_watchlist(tickers):
    pd.DataFrame(tickers, columns=['ticker']).to_csv(WATCHLIST_FILE, index=False)

def calculate_indicators(df):
    # 所有計算保持高精度，僅在顯示時取兩位
    df['MA20'] = df['Close'].rolling(window=20).mean()
    df['Bias'] = (df['Close'] - df['MA20']) / df['MA20']
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    df['RSI'] = 100 - (100 / (1 + gain/loss))
    low_min = df['Low'].rolling(window=9).min()
    high_max = df['High'].rolling(window=9).max()
    rsv = (df['Close'] - low_min) / (high_max - low_min) * 100
    df['K'] = rsv.ewm(com=2).mean()
    df['D'] = df['K'].ewm(com=2).mean()
    df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
    return df.dropna()

# --- 2. 初始化 Session State ---
if 'watchlist' not in st.session_state:
    st.session_state.watchlist = load_watchlist()
if 'master_data' not in st.session_state:
    st.session_state.master_data = {} # 存放所有計算結果的倉庫

# --- 3. 側邊欄：清單管理 ---
st.sidebar.header("📋 追蹤清單")
new_ticker = st.sidebar.text_input("輸入代號").upper().strip()
if st.sidebar.button("➕ 加入"):
    if new_ticker and new_ticker not in st.session_state.watchlist:
        st.session_state.watchlist.append(new_ticker)
        save_watchlist(st.session_state.watchlist)
        st.rerun()

for t in st.session_state.watchlist:
    cols = st.sidebar.columns([3, 1])
    cols[0].write(t)
    if cols[1].button("🗑️", key=f"del_{t}"):
        st.session_state.watchlist.remove(t)
        save_watchlist(st.session_state.watchlist)
        st.rerun()

# --- 4. 主畫面邏輯 ---
tab1, tab2 = st.tabs(["🚀 AI 多因子掃描", "📊 個股深度分析"])

with tab1:
    if st.button("執行全自動分析系統"):
        new_master_data = {}
        bar = st.progress(0)
        for i, ticker in enumerate(st.session_state.watchlist):
            bar.progress((i + 1) / len(st.session_state.watchlist))
            data = yf.download(ticker, period="2y", progress=False)
            if data.empty: continue
            
            # 強制處理 MultiIndex 格式
            df = data.xs(ticker, level=1, axis=1).copy() if isinstance(data.columns, pd.MultiIndex) else data.copy()
            df = calculate_indicators(df)
            
            # AI 模型訓練
            features = ['RSI', 'Bias', 'K', 'D']
            X, y = df[features], df['Target']
            model = RandomForestClassifier(n_estimators=100, random_state=42)
            model.fit(X[:-1], y[:-1])
            prob = model.predict_proba(X.tail(1))[0][1]
            
            # 存入大倉庫 (Master Data)
            new_master_data[ticker] = {
                "df": df,
                "model": model,
                "prob": prob,
                "importance": pd.DataFrame(model.feature_importances_, index=features, columns=['重要性'])
            }
        st.session_state.master_data = new_master_data

    if st.session_state.master_data:
        st.subheader("💡 AI 掃描排行榜")
        scan_list = []
        for t, val in st.session_state.master_data.items():
            scan_list.append({
                "股票": t,
                "最新價格": round(float(val['df']['Close'].iloc[-1]), 2),
                "AI 上漲勝率": f"{val['prob']*100:.2f}%"
            })
        st.dataframe(pd.DataFrame(scan_list).sort_values("AI 上漲勝率", ascending=False), use_container_width=True)
    else:
        st.info("請按下按鈕啟動掃描。")

with tab2:
    if not st.session_state.master_data:
        st.warning("請先在第一個分頁執行掃描，以載入數據。")
    else:
        selected_ticker = st.selectbox("選擇要分析的股票", options=list(st.session_state.master_data.keys()))
        stock_info = st.session_state.master_data[selected_ticker]
        df = stock_info['df']
        
        col_main, col_side = st.columns([3, 1])
        with col_main:
            fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.05, 
                               subplot_titles=('K線與月線', '技術指標 (RSI / KD)'), row_width=[0.4, 0.6])
            fig.add_trace(go.Candlestick(x=df.index, open=df['Open'], high=df['High'], low=df['Low'], close=df['Close'], name='K線'), row=1, col=1)
            fig.add_trace(go.Scatter(x=df.index, y=df['MA20'], line=dict(color='orange'), name='MA20'), row=1, col=1)
            fig.add_trace(go.Scatter(x=df.index, y=df['RSI'], name='RSI', line=dict(color='white')), row=2, col=1)
            fig.add_trace(go.Scatter(x=df.index, y=df['K'], name='K值', line=dict(color='royalblue')), row=2, col=1)
            fig.add_trace(go.Scatter(x=df.index, y=df['D'], name='D值', line=dict(color='orange')), row=2, col=1)
            fig.update_layout(height=700, xaxis_rangeslider_visible=False, template="plotly_dark")
            st.plotly_chart(fig, use_container_width=True)

        with col_side:
            st.subheader("🤖 AI 深度診斷")
            latest = df.iloc[-1]
            st.metric("明日上漲信心", f"{stock_info['prob']*100:.2f}%")
            
            # 指標數值 (取兩位)
            st.write(f"**收盤價:** {latest['Close']:.2f}")
            st.write(f"**RSI:** {latest['RSI']:.2f}")
            st.write(f"**K值:** {latest['K']:.2f}")
            
            st.divider()
            st.write("📊 **特徵重要性**")
            st.bar_chart(stock_info['importance'])