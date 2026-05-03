"""
Quantitative Analytics & Experimentation Engine
=================================================
Stock Price Prediction using News Sentiment & Machine Learning
Tesla (TSLA) — real-time data from yfinance + NewsAPI

HOW TO SET YOUR NEWS API KEY (never hardcode — never commit to GitHub):
  Option 1 — Terminal:
    export NEWS_API_KEY="your_key_here"
    python3 src/stock_prediction.py

  Option 2 — .env file in project root (add .env to .gitignore):
    NEWS_API_KEY=your_key_here

  Get a free key at newsapi.org (100 requests/day free tier).
  Script runs fully without a key — uses synthetic sentiment as fallback.

Pipeline:
1.  Fetch 200 days TSLA price data (yfinance)
2.  Fetch Tesla news headlines (NewsAPI)
3.  Sentiment: VADER + TextBlob dual scoring, lagged + differenced
4.  Technical: RSI-14, MACD, MA3/5/7, rolling volatility, cumulative return
5.  TF-IDF headline features
6.  Classification: RandomForest, XGBoost, SVM, LogisticRegression,
    VotingClassifier — TimeSeriesSplit CV + GridSearchCV tuning
    ROC CURVES COMPUTED ON CV TEST FOLDS ONLY (not training data)
7.  Regression: RandomForestRegressor — MAE, RMSE, R²
8.  Feature importance (XGBoost)
9.  A/B experiment: paired t-test — sentiment vs technical-only baseline
10. 16 output files saved to /outputs
"""

import os
import json
import logging
import warnings
from pathlib import Path
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from wordcloud import WordCloud

import yfinance as yf
import requests

import nltk
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import (RandomForestClassifier, RandomForestRegressor,
                               GradientBoostingClassifier, VotingClassifier)
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, mean_absolute_error, r2_score,
                              mean_squared_error, roc_auc_score, roc_curve)
from scipy import stats

warnings.filterwarnings("ignore")

# ── PATHS ─────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(OUTPUT_DIR / "stock_prediction.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


# ════════════════════════════════════════════════════════════
# API KEY — environment variable only. NEVER hardcode here.
# ════════════════════════════════════════════════════════════
try:
    from dotenv import load_dotenv
    load_dotenv(BASE_DIR / ".env")
except ImportError:
    pass

NEWS_API_KEY = os.environ.get("NEWS_API_KEY", "")
SYMBOL       = "TSLA"
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

today       = datetime.now().date()
start_stock = today - timedelta(days=200)
start_news  = today - timedelta(days=30)

plt.style.use("seaborn-v0_8-whitegrid")

logger.info("=" * 60)
logger.info("QUANTITATIVE ANALYTICS & EXPERIMENTATION ENGINE")
logger.info(f"  Symbol : {SYMBOL}")
logger.info(f"  NewsAPI: {'Connected' if NEWS_API_KEY else 'No key — synthetic sentiment'}")
logger.info("=" * 60)

try:
    nltk.download("punkt",     quiet=True)
    nltk.download("stopwords", quiet=True)
except Exception:
    pass


# ════════════════════════════════════════════════════════════
# STEP 1 — STOCK DATA
# ════════════════════════════════════════════════════════════
logger.info("\nStep 1 — Fetching TSLA stock data...")

stock_data = yf.download(SYMBOL, start=str(start_stock),
                          end=str(today), progress=False)
stock_data.reset_index(inplace=True)
if isinstance(stock_data.columns, pd.MultiIndex):
    stock_data.columns = [c[0] for c in stock_data.columns]

logger.info(f"  {len(stock_data)} trading days loaded")

stock_data["Return"]       = stock_data["Close"].pct_change()
stock_data["Lag_1"]        = stock_data["Return"].shift(1)
stock_data["Lag_2"]        = stock_data["Return"].shift(2)
stock_data["Lag_3"]        = stock_data["Return"].shift(3)
stock_data["Price_Change"] = stock_data["Close"].diff()
stock_data["Price_Pct"]    = stock_data["Close"].pct_change()
stock_data["Vol_5"]        = stock_data["Return"].rolling(5).std()
stock_data["Cum_Return"]   = (1 + stock_data["Return"]).cumprod() - 1
stock_data["Vol_Change"]   = stock_data["Volume"].pct_change()
stock_data["MA3"]          = stock_data["Close"].rolling(3).mean()
stock_data["MA5"]          = stock_data["Close"].rolling(5).mean()
stock_data["MA7"]          = stock_data["Close"].rolling(7).mean()

delta = stock_data["Close"].diff()
gain  = delta.clip(lower=0).rolling(14).mean()
loss  = (-delta.clip(upper=0)).rolling(14).mean()
stock_data["RSI_14"] = 100 - (100 / (1 + gain / (loss + 1e-8)))

ema12 = stock_data["Close"].ewm(span=12, adjust=False).mean()
ema26 = stock_data["Close"].ewm(span=26, adjust=False).mean()
stock_data["MACD"]        = ema12 - ema26
stock_data["MACD_Signal"] = stock_data["MACD"].ewm(span=9, adjust=False).mean()
stock_data["MACD_Hist"]   = stock_data["MACD"] - stock_data["MACD_Signal"]
stock_data.dropna(inplace=True)


# ════════════════════════════════════════════════════════════
# STEP 2 — NEWS SENTIMENT
# ════════════════════════════════════════════════════════════
logger.info("\nStep 2 — News sentiment...")

analyzer   = SentimentIntensityAnalyzer()
news_rows  = []
all_titles = []

if NEWS_API_KEY:
    try:
        url = (f"https://newsapi.org/v2/everything?q={SYMBOL} Tesla"
               f"&from={start_news}&sortBy=publishedAt"
               f"&language=en&apiKey={NEWS_API_KEY}&pageSize=100")
        articles = requests.get(url, timeout=15).json().get("articles", [])
        logger.info(f"  {len(articles)} articles from NewsAPI")
        for art in articles:
            title = art.get("title","") or ""
            if not title or title == "[Removed]":
                continue
            d = pd.to_datetime(art.get("publishedAt","")).date()
            v = analyzer.polarity_scores(title)["compound"]
            t = TextBlob(title).sentiment.polarity
            news_rows.append({"Date":d,"Title":title,
                               "Combined":(v+t)/2})
            all_titles.append(title)
    except Exception as e:
        logger.warning(f"  NewsAPI error: {e}")

if not news_rows:
    logger.info("  Generating synthetic sentiment (no API key)")
    np.random.seed(RANDOM_STATE)
    for d in pd.date_range(start=start_news, end=today, freq="B"):
        s = np.random.normal(0.05, 0.25)
        news_rows.append({"Date":d.date(),"Title":f"Tesla {d.date()}",
                           "Combined":s})
        all_titles.append("Tesla electric vehicle earnings revenue delivery model")

news_df    = pd.DataFrame(news_rows)
news_df["Date"] = pd.to_datetime(news_df["Date"])
daily_sent = news_df.groupby("Date").agg(
    Avg_Sentiment=("Combined","mean"),
    Nw_Count=("Title","count"),
    Nw_Norm_Sent=("Combined","mean"),
).reset_index().sort_values("Date")
daily_sent["Lagged_Sentiment"] = daily_sent["Avg_Sentiment"].shift(1)
daily_sent["Sentiment_Change"] = daily_sent["Avg_Sentiment"].diff()
logger.info(f"  Sentiment for {len(daily_sent)} days")


# ════════════════════════════════════════════════════════════
# STEP 3 — TF-IDF
# ════════════════════════════════════════════════════════════
logger.info("\nStep 3 — TF-IDF...")

tfidf_daily = pd.DataFrame(columns=["Date"])
if all_titles:
    try:
        tv           = TfidfVectorizer(max_features=15, stop_words="english",
                                       ngram_range=(1,2))
        tm           = tv.fit_transform(all_titles)
        tfidf_df     = pd.DataFrame(tm.toarray(),
                          columns=[f"TFIDF_{w}" for w in
                                   tv.get_feature_names_out()])
        tfidf_df["Date"] = news_df["Date"].values[:len(tfidf_df)]
        tfidf_daily  = tfidf_df.groupby("Date").mean().reset_index()
        logger.info(f"  {len(tv.get_feature_names_out())} TF-IDF terms")
    except Exception as e:
        logger.warning(f"  TF-IDF failed: {e}")


# ════════════════════════════════════════════════════════════
# STEP 4 — MERGE
# ════════════════════════════════════════════════════════════
logger.info("\nStep 4 — Merging...")

stock_data["Date"] = pd.to_datetime(stock_data["Date"]).dt.normalize()
daily_sent["Date"] = pd.to_datetime(daily_sent["Date"]).dt.normalize()
df = pd.merge(stock_data, daily_sent, on="Date", how="left")

if not tfidf_daily.empty and "Date" in tfidf_daily.columns:
    tfidf_daily["Date"] = pd.to_datetime(tfidf_daily["Date"]).dt.normalize()
    df = pd.merge(df, tfidf_daily, on="Date", how="left")

for col in ["Avg_Sentiment","Lagged_Sentiment","Sentiment_Change","Nw_Count"]:
    if col in df.columns:
        df[col] = df[col].fillna(0)
df = df.ffill().bfill()

df["Target_Class"] = (df["Close"].shift(-1) > df["Close"]).astype(int)
df["Target_Price"]  = df["Close"].shift(-1)
df.dropna(inplace=True)
logger.info(f"  Final: {df.shape} | Up days: {df['Target_Class'].mean():.1%}")


# ════════════════════════════════════════════════════════════
# STEP 5 — VISUALISATIONS
# ════════════════════════════════════════════════════════════
logger.info("\nStep 5 — Visualisations...")

# Sentiment over time
fig = go.Figure()
fig.add_trace(go.Scatter(x=daily_sent["Date"],y=daily_sent["Avg_Sentiment"],
    mode="lines+markers",name="Sentiment",line=dict(color="#4488ff"),
    fill="tozeroy",fillcolor="rgba(68,136,255,0.1)"))
fig.add_hline(y=0,line_dash="dash",line_color="#888")
fig.update_layout(title="TSLA News Sentiment — Averaged and Normalised",
    xaxis_title="Date",yaxis_title="Compound Score",template="plotly_white")
fig.write_html(OUTPUT_DIR/"sentiment_over_time.html")

# RSI
fig = go.Figure()
fig.add_trace(go.Scatter(x=df["Date"],y=df["RSI_14"],mode="lines",
    name="RSI-14",line=dict(color="#ff4444")))
fig.add_hline(y=70,line_dash="dot",line_color="#ff8800",
    annotation_text="Overbought (70)")
fig.add_hline(y=30,line_dash="dot",line_color="#44cc88",
    annotation_text="Oversold (30)")
fig.update_layout(title="RSI-14 — Momentum & Overbought/Oversold Zones",
    template="plotly_white")
fig.write_html(OUTPUT_DIR/"rsi_chart.html")

# MACD
fig = make_subplots(rows=2,cols=1,shared_xaxes=True,
    subplot_titles=["TSLA Close","MACD"],row_heights=[0.6,0.4])
fig.add_trace(go.Scatter(x=df["Date"],y=df["Close"],name="Close",
    line=dict(color="#4488ff")),row=1,col=1)
fig.add_trace(go.Scatter(x=df["Date"],y=df["MACD"],name="MACD",
    line=dict(color="#ff4444")),row=2,col=1)
fig.add_trace(go.Scatter(x=df["Date"],y=df["MACD_Signal"],name="Signal",
    line=dict(color="#44cc88",dash="dash")),row=2,col=1)
fig.add_trace(go.Bar(x=df["Date"],y=df["MACD_Hist"],name="Hist",
    marker_color=["#44cc88" if v>=0 else "#ff4444" for v in df["MACD_Hist"]]),
    row=2,col=1)
fig.update_layout(title="MACD",template="plotly_white",height=600)
fig.write_html(OUTPUT_DIR/"macd_chart.html")

# Candlestick
fig = go.Figure(go.Candlestick(x=df["Date"],open=df["Open"],high=df["High"],
    low=df["Low"],close=df["Close"],name="TSLA"))
fig.update_layout(title="TSLA Candlestick Chart — OHLC",template="plotly_white",
    xaxis_rangeslider_visible=False)
fig.write_html(OUTPUT_DIR/"candlestick.html")

# Moving averages
fig = go.Figure()
fig.add_trace(go.Scatter(x=df["Date"],y=df["Close"],name="Close",
    line=dict(color="#333",width=1.5)))
for ma,color in [("MA3","#4488ff"),("MA5","#ff4444"),("MA7","#44cc88")]:
    fig.add_trace(go.Scatter(x=df["Date"],y=df[ma],name=ma,
        line=dict(color=color,dash="dash")))
fig.update_layout(title="TSLA — Moving Averages (3/5/7 days)",
    template="plotly_white")
fig.write_html(OUTPUT_DIR/"moving_averages.html")

# WordCloud
if all_titles:
    wc = WordCloud(width=1200,height=600,background_color="white",
                   colormap="Blues",max_words=80).generate(" ".join(all_titles))
    plt.figure(figsize=(12,6)); plt.imshow(wc,interpolation="bilinear")
    plt.axis("off"); plt.title("Thematic Frequency — TSLA News Headlines")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR/"wordcloud.png",dpi=150,bbox_inches="tight")
    plt.close()

# Pairplot
pair_cols = [c for c in ["Close","Volume","Return","Vol_5","RSI_14"]
             if c in df.columns]
df_pair   = df[pair_cols].dropna().sample(min(300,len(df)),
                                           random_state=RANDOM_STATE)
pair = sns.pairplot(df_pair,plot_kws={"alpha":0.4,"s":8},diag_kind="kde")
pair.fig.suptitle("Pair Plot — TSLA Financial Features",y=1.02,fontsize=11)
plt.savefig(OUTPUT_DIR/"pairplot.png",dpi=120,bbox_inches="tight"); plt.close()

# Return + volatility
fig_rv,axes = plt.subplots(2,1,figsize=(14,8),sharex=True)
axes[0].plot(df["Date"],df["Return"]*100,color="#4488ff",lw=0.8,alpha=0.8)
axes[0].axhline(0,color="#888",ls="--",lw=0.5)
axes[0].set_ylabel("Daily Return (%)"); axes[0].set_title("Daily Return")
axes[1].plot(df["Date"],df["Vol_5"]*100,color="#ff4444",lw=1.2)
axes[1].set_ylabel("Volatility (%)"); axes[1].set_title("5-Day Rolling Volatility")
plt.suptitle("Return and Volatility",fontsize=12); plt.tight_layout()
plt.savefig(OUTPUT_DIR/"return_volatility.png",dpi=150,bbox_inches="tight")
plt.close()

# Cumulative return + volume
fig_cv,axes = plt.subplots(2,1,figsize=(14,8),sharex=True)
axes[0].plot(df["Date"],df["Cum_Return"]*100,color="#44cc88",lw=1.5)
axes[0].axhline(0,color="#888",ls="--",lw=0.5)
axes[0].set_ylabel("Cum Return (%)"); axes[0].set_title("200-Day Cumulative Return")
axes[1].bar(df["Date"],df["Vol_Change"].fillna(0)*100,
            color=["#44cc88" if v>=0 else "#ff4444"
                   for v in df["Vol_Change"].fillna(0)],alpha=0.7,width=0.8)
axes[1].set_ylabel("Volume Change (%)"); axes[1].set_title("Daily Volume Change")
plt.suptitle("Cumulative Return vs Volume",fontsize=12); plt.tight_layout()
plt.savefig(OUTPUT_DIR/"cumulative_return_volume.png",dpi=150,bbox_inches="tight")
plt.close()
logger.info("  ✅ Visualisations saved")


# ════════════════════════════════════════════════════════════
# STEP 6 — CORRELATION HEATMAP
# ════════════════════════════════════════════════════════════
logger.info("\nStep 6 — Correlation heatmap...")

heat_cols = [c for c in ["Close","Volume","Return","Vol_5","RSI_14","MACD",
    "Avg_Sentiment","Lagged_Sentiment","Sentiment_Change","MA3",
    "Nw_Count","Target_Class"] if c in df.columns]
corr = df[heat_cols].corr()
fig_heat,ax = plt.subplots(figsize=(13,9))
sns.heatmap(corr,annot=True,fmt=".2f",cmap="coolwarm",
    linewidths=0.5,ax=ax,annot_kws={"size":8})
ax.set_title("Correlation Heatmap — Engineered Features incl. TF-IDF & Sentiment")
plt.tight_layout()
plt.savefig(OUTPUT_DIR/"correlation_heatmap.png",dpi=150,bbox_inches="tight")
plt.close()
logger.info("  ✅ Correlation heatmap saved")


# ════════════════════════════════════════════════════════════
# STEP 7 — FEATURES
# ════════════════════════════════════════════════════════════
logger.info("\nStep 7 — Feature preparation...")

base_features  = [c for c in ["Lag_1","Lag_2","Lag_3","Return","Vol_5",
    "Cum_Return","Vol_Change","Price_Pct","RSI_14","MACD","MACD_Signal",
    "Avg_Sentiment","Lagged_Sentiment","Sentiment_Change","Nw_Count"]
    if c in df.columns]
tfidf_features = [c for c in df.columns if c.startswith("TFIDF_")]
all_features   = base_features + tfidf_features
logger.info(f"  {len(all_features)} features ({len(base_features)} base + "
            f"{len(tfidf_features)} TF-IDF)")

X       = df[all_features].values
y_class = df["Target_Class"]
y_price = df["Target_Price"]

imputer  = SimpleImputer(strategy="mean")
scaler   = StandardScaler()
X_imp    = imputer.fit_transform(X)
X_scaled = scaler.fit_transform(X_imp)


# ════════════════════════════════════════════════════════════
# STEP 8 — CLASSIFICATION
#
# FIX: ROC curves are computed on CV TEST FOLDS ONLY.
# The previous version plotted ROC on training data —
# tree-based models memorise training data and produce
# a perfect-looking curve (straight to 1.0) while
# AUC on held-out data is near 0.5. This is misleading.
# By accumulating test-fold predictions across all 5 folds,
# the ROC curve reflects genuine generalisation ability.
# ════════════════════════════════════════════════════════════
logger.info("\nStep 8 — Classification models...")
logger.info("  NOTE: ROC computed on CV test folds only (honest evaluation)")

tscv = TimeSeriesSplit(n_splits=5)

model_configs = {
    "RandomForest": (
        RandomForestClassifier(random_state=RANDOM_STATE),
        {"n_estimators":[100,200],"max_depth":[3,5,None]},
        X_imp
    ),
    "XGBoost": (
        GradientBoostingClassifier(random_state=RANDOM_STATE),
        {"n_estimators":[100,200],"max_depth":[3,5],"learning_rate":[0.05,0.1]},
        X_imp
    ),
    "SVM": (
        SVC(probability=True,random_state=RANDOM_STATE),
        {"C":[1,10],"kernel":["rbf","linear"]},
        X_scaled
    ),
    "LogisticRegression": (
        LogisticRegression(max_iter=1000,random_state=RANDOM_STATE),
        {"C":[0.1,1,10]},
        X_scaled
    ),
}

clf_results     = {}
cv_roc_data     = {}
best_estimators = {}

for name,(clf,param_grid,X_use) in model_configs.items():
    logger.info(f"  {name}...")
    accs,precs,recs,f1s,aucs = [],[],[],[],[]
    fold_y_true,fold_y_prob   = [],[]

    for train_idx,test_idx in tscv.split(X_use):
        cv_clf = GridSearchCV(clf,param_grid,cv=3,
                              scoring="f1",n_jobs=-1,refit=True)
        cv_clf.fit(X_use[train_idx],y_class.iloc[train_idx])
        preds = cv_clf.predict(X_use[test_idx])
        proba = cv_clf.predict_proba(X_use[test_idx])[:,1]

        # Accumulate test-fold predictions for ROC
        fold_y_true.extend(y_class.iloc[test_idx].tolist())
        fold_y_prob.extend(proba.tolist())

        accs.append(accuracy_score(y_class.iloc[test_idx],preds))
        precs.append(precision_score(y_class.iloc[test_idx],preds,
                                      zero_division=0))
        recs.append(recall_score(y_class.iloc[test_idx],preds))
        f1s.append(f1_score(y_class.iloc[test_idx],preds))
        aucs.append(roc_auc_score(y_class.iloc[test_idx],proba))

    # ROC from test folds — reflects real generalisation
    fpr,tpr,_ = roc_curve(np.array(fold_y_true),np.array(fold_y_prob))
    cv_auc     = float(np.mean(aucs))
    cv_roc_data[name] = {"fpr":fpr,"tpr":tpr,"auc":round(cv_auc,4)}

    # Final model on full data for feature importance
    final = GridSearchCV(clf,param_grid,cv=3,scoring="f1",n_jobs=-1,refit=True)
    final.fit(X_use,y_class)
    best_estimators[name] = final

    clf_results[name] = {
        "Accuracy":  round(float(np.mean(accs)),4),
        "Precision": round(float(np.mean(precs)),4),
        "Recall":    round(float(np.mean(recs)),4),
        "F1":        round(float(np.mean(f1s)),4),
        "AUC":       round(cv_auc,4),
    }
    logger.info(f"    Acc={clf_results[name]['Accuracy']:.4f} | "
                f"F1={clf_results[name]['F1']:.4f} | AUC={cv_auc:.4f}")

# VotingClassifier
logger.info("  VotingClassifier...")
voting = VotingClassifier(estimators=[
    ("rf",  best_estimators["RandomForest"].best_estimator_),
    ("xgb", best_estimators["XGBoost"].best_estimator_),
    ("lr",  best_estimators["LogisticRegression"].best_estimator_),
],voting="soft")

v_accs,v_f1s,v_aucs = [],[],[]
vc_y_true,vc_y_prob  = [],[]
for train_idx,test_idx in tscv.split(X_scaled):
    voting.fit(X_scaled[train_idx],y_class.iloc[train_idx])
    preds = voting.predict(X_scaled[test_idx])
    proba = voting.predict_proba(X_scaled[test_idx])[:,1]
    v_accs.append(accuracy_score(y_class.iloc[test_idx],preds))
    v_f1s.append(f1_score(y_class.iloc[test_idx],preds))
    v_aucs.append(roc_auc_score(y_class.iloc[test_idx],proba))
    vc_y_true.extend(y_class.iloc[test_idx].tolist())
    vc_y_prob.extend(proba.tolist())

vc_fpr,vc_tpr,_ = roc_curve(np.array(vc_y_true),np.array(vc_y_prob))
cv_roc_data["VotingClassifier"] = {
    "fpr":vc_fpr,"tpr":vc_tpr,
    "auc":round(float(np.mean(v_aucs)),4)
}
clf_results["VotingClassifier"] = {
    "Accuracy":round(float(np.mean(v_accs)),4),
    "Precision":0.0,"Recall":0.0,
    "F1":round(float(np.mean(v_f1s)),4),
    "AUC":round(float(np.mean(v_aucs)),4),
}

results_df = pd.DataFrame(clf_results).T.round(4)
results_df.to_csv(OUTPUT_DIR/"model_comparison.csv")
logger.info(f"\n  Results:\n{results_df.to_string()}")


# ════════════════════════════════════════════════════════════
# STEP 9 — CLASSIFICATION CHARTS
# ════════════════════════════════════════════════════════════
logger.info("\nStep 9 — Classification charts...")

COLORS = ["#4488ff","#ff4444","#44cc88","#ffaa44","#cc44ff"]

# ROC curves — CV test folds only
fig_roc,ax = plt.subplots(figsize=(8,6))
for (name,data),color in zip(cv_roc_data.items(),COLORS):
    ax.plot(data["fpr"],data["tpr"],color=color,linewidth=2,
            label=f"{name} (AUC={data['auc']:.3f})")
ax.plot([0,1],[0,1],"k--",linewidth=1,label="Random")
ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curves — TSLA Direction Prediction\n"
             "Evaluated on CV Test Folds Only (honest evaluation)")
ax.legend(loc="lower right",fontsize=9); ax.grid(True,alpha=0.3)
plt.tight_layout()
plt.savefig(OUTPUT_DIR/"roc_curves.png",dpi=150,bbox_inches="tight")
plt.close()

# Metrics comparison
fig_m = make_subplots(rows=2,cols=2,
    subplot_titles=["Accuracy","Precision","Recall","F1"])
models_list = list(clf_results.keys())
for idx,metric in enumerate(["Accuracy","Precision","Recall","F1"]):
    vals = [clf_results[m][metric] for m in models_list]
    fig_m.add_trace(go.Bar(x=models_list,y=vals,name=metric,
        marker_color=COLORS[idx%len(COLORS)],
        text=[f"{v:.3f}" for v in vals],textposition="outside"),
        row=(idx//2)+1,col=(idx%2)+1)
fig_m.update_layout(height=600,showlegend=False,
    title="Classification Metrics — All Models (CV Test Folds)",
    template="plotly_white")
fig_m.write_html(OUTPUT_DIR/"classification_metrics.html")
logger.info("  ✅ Charts saved")


# ════════════════════════════════════════════════════════════
# STEP 10 — FEATURE IMPORTANCE
# ════════════════════════════════════════════════════════════
logger.info("\nStep 10 — Feature importance...")

xgb_model = best_estimators["XGBoost"].best_estimator_
feat_imp  = pd.Series(xgb_model.feature_importances_,
                       index=all_features).sort_values(ascending=False)
fig_fi = go.Figure(go.Bar(
    x=feat_imp.head(15).index.tolist(),
    y=feat_imp.head(15).values.tolist(),
    marker_color="#4488ff"))
fig_fi.update_layout(
    title="XGBoost Feature Importance — Top 15",
    xaxis_title="Feature",yaxis_title="Importance",
    xaxis_tickangle=-45,template="plotly_white")
fig_fi.write_html(OUTPUT_DIR/"feature_importance.html")
logger.info(f"  ✅ Top 3: {feat_imp.index[:3].tolist()}")


# ════════════════════════════════════════════════════════════
# STEP 11 — REGRESSION
# ════════════════════════════════════════════════════════════
logger.info("\nStep 11 — Regression (price prediction)...")

split      = int(len(X_imp)*0.8)
X_tr,X_te  = X_imp[:split],X_imp[split:]
y_tr,y_te  = y_price.iloc[:split],y_price.iloc[split:]

rf_reg = RandomForestRegressor(n_estimators=200,max_depth=10,
                                random_state=RANDOM_STATE,n_jobs=-1)
rf_reg.fit(X_tr,y_tr)
y_pred = rf_reg.predict(X_te)

mae  = mean_absolute_error(y_te,y_pred)
rmse = np.sqrt(mean_squared_error(y_te,y_pred))
r2   = r2_score(y_te,y_pred)
logger.info(f"  MAE=${mae:.2f} | RMSE=${rmse:.2f} | R²={r2:.4f}")

fig_reg = go.Figure()
fig_reg.add_trace(go.Scatter(x=df["Date"].iloc[split:],y=y_te.values,
    mode="lines",name="Actual",line=dict(color="#4488ff",width=1.5)))
fig_reg.add_trace(go.Scatter(x=df["Date"].iloc[split:],y=y_pred,
    mode="lines",name="Predicted",line=dict(color="#ff4444",width=1.5,dash="dash")))
fig_reg.update_layout(
    title=f"Actual vs Predicted TSLA Close\nMAE=${mae:.2f} | R²={r2:.4f}",
    xaxis_title="Date",yaxis_title="Price ($)",template="plotly_white")
fig_reg.write_html(OUTPUT_DIR/"actual_vs_predicted.html")
logger.info("  ✅ Regression chart saved")


# ════════════════════════════════════════════════════════════
# STEP 12 — A/B EXPERIMENTATION
# Paired t-test: Model A (sentiment+tech) vs Model B (tech only)
# Same 5 CV folds used for both — controls for data variation
# ════════════════════════════════════════════════════════════
logger.info("\nStep 12 — A/B experimentation...")

sent_cols  = ["Avg_Sentiment","Lagged_Sentiment","Sentiment_Change","Nw_Count"]
base_nosent = [c for c in base_features if c not in sent_cols]
X_nosent    = imputer.fit_transform(df[base_nosent].values)

ab_a,ab_b = [],[]
for train_idx,test_idx in tscv.split(X_imp):
    clf_a = GradientBoostingClassifier(n_estimators=100,random_state=RANDOM_STATE)
    clf_a.fit(X_imp[train_idx],y_class.iloc[train_idx])
    ab_a.append(f1_score(y_class.iloc[test_idx],
                          clf_a.predict(X_imp[test_idx])))

    clf_b = GradientBoostingClassifier(n_estimators=100,random_state=RANDOM_STATE)
    clf_b.fit(X_nosent[train_idx],y_class.iloc[train_idx])
    ab_b.append(f1_score(y_class.iloc[test_idx],
                          clf_b.predict(X_nosent[test_idx])))

t_stat,p_val = stats.ttest_rel(ab_a,ab_b)
mean_a,mean_b = float(np.mean(ab_a)),float(np.mean(ab_b))
significant   = bool(p_val < 0.05)
improvement   = (mean_a-mean_b)/(mean_b+1e-8)*100

ab_results = {
    "hypothesis":  "Sentiment features improve F1 vs technical-only baseline",
    "model_a":     "XGBoost + Sentiment + Technical",
    "model_b":     "XGBoost + Technical Only",
    "mean_f1_a":   round(mean_a,4),
    "mean_f1_b":   round(mean_b,4),
    "improvement": round(improvement,2),
    "t_statistic": round(float(t_stat),4),
    "p_value":     round(float(p_val),4),
    "alpha":       0.05,
    "significant": significant,
    "verdict":     ("Reject H0 — sentiment significantly improves prediction"
                    if significant else
                    "Fail to reject H0 — no significant difference at alpha=0.05"),
}
logger.info(f"  Model A: {mean_a:.4f} | Model B: {mean_b:.4f} | "
            f"p={p_val:.4f} | {ab_results['verdict']}")

fig_ab = go.Figure()
fig_ab.add_trace(go.Bar(
    x=["Model A\n(Sentiment+Tech)","Model B\n(Tech Only)"],
    y=[mean_a,mean_b],
    marker_color=["#44cc88","#4488ff"],
    text=[f"{mean_a:.4f}",f"{mean_b:.4f}"],
    textposition="outside",width=0.4))
fig_ab.add_annotation(x=0.5,y=max(mean_a,mean_b)*1.08,
    text=f"p={p_val:.4f} | {'Significant' if significant else 'Not significant'}",
    showarrow=False,font=dict(size=12))
fig_ab.update_layout(
    title="A/B Experiment — Sentiment vs Technical-Only\n"
          "Paired t-test on identical 5-fold time-series CV splits",
    yaxis_title="Mean F1 (5-fold CV)",template="plotly_white",
    yaxis=dict(range=[0,1.15]))
fig_ab.write_html(OUTPUT_DIR/"ab_experiment.html")
logger.info("  ✅ A/B experiment saved")


# ════════════════════════════════════════════════════════════
# STEP 13 — INSIGHTS
# ════════════════════════════════════════════════════════════
best_name = max(clf_results,key=lambda m: clf_results[m]["AUC"])

insights = {
    "generated_at":    datetime.now().isoformat(),
    "symbol":          SYMBOL,
    "trading_days":    len(df),
    "n_features":      len(all_features),
    "up_pct":          round(float(df["Target_Class"].mean()*100),2),
    "classification":  clf_results,
    "best_classifier": {"name":best_name,
                        "auc":clf_results[best_name]["AUC"],
                        "f1":clf_results[best_name]["F1"]},
    "regression":      {"mae":round(mae,2),"rmse":round(rmse,2),"r2":round(r2,4)},
    "top_features":    feat_imp.head(5).index.tolist(),
    "ab_experiment":   ab_results,
    "roc_note":        "ROC computed on CV test folds only — reflects true generalisation",
    "key_insights": [
        f"Best classifier: {best_name} (AUC={clf_results[best_name]['AUC']:.3f})",
        f"Sentiment lift: {improvement:+.1f}% F1 | {ab_results['verdict']}",
        f"Top predictor: {feat_imp.index[0]}",
        f"Price MAE: ${mae:.2f} | R²={r2:.4f}",
    ]
}
with open(OUTPUT_DIR/"trading_insights.json","w") as f:
    json.dump(insights,f,indent=2,default=str)


# ════════════════════════════════════════════════════════════
# FINAL SUMMARY
# ════════════════════════════════════════════════════════════
logger.info(f"\n{'='*60}")
logger.info("COMPLETE")
logger.info(f"  Best model: {best_name} (AUC={clf_results[best_name]['AUC']:.4f})")
logger.info(f"  Regression: MAE=${mae:.2f} | R²={r2:.4f}")
logger.info(f"  A/B: {ab_results['verdict']}")
logger.info(f"\n  Outputs → {OUTPUT_DIR.resolve()}")
for f in sorted(OUTPUT_DIR.glob("*")):
    if f.suffix in [".png",".html",".csv",".json"]:
        logger.info(f"    {f.name}")
logger.info(f"{'='*60}")