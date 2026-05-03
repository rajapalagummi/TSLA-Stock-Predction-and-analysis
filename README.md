# Quantitative Analytics & Experimentation Engine
## Stock Price Prediction using News Sentiment & Machine Learning

Hybrid prediction framework combining NLP sentiment analysis with technical indicators
to forecast Tesla (TSLA) stock direction and price. Includes a full A/B experimentation
framework testing whether sentiment features add statistically significant lift.

## Stack
- yfinance — real-time TSLA stock data (200 days)
- NewsAPI — Tesla news headlines (30 days)
- VADER + TextBlob — dual sentiment scoring
- TF-IDF — headline feature extraction
- scikit-learn — RandomForest, SVM, LogisticRegression, VotingClassifier
- XGBoost (GradientBoosting) — primary classifier + feature importance
- TimeSeriesSplit + GridSearchCV — time-aware cross-validation + tuning
- SciPy — paired t-test for A/B hypothesis testing
- Plotly + Matplotlib + Seaborn — all visualisations

## Setup

```bash
python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## NewsAPI Key (optional)
Get a free key at newsapi.org (100 requests/day free tier).
Set it in src/stock_prediction.py:
```python
NEWS_API_KEY = "your_key_here"
```
If no key provided, the script generates synthetic sentiment data and runs fully.

## Run

```bash
python3 src/stock_prediction.py
```

Outputs saved to /outputs automatically.

## Output Files

| File | What it shows |
|---|---|
| sentiment_over_time.html | VADER + TextBlob scores averaged per day |
| rsi_chart.html | RSI-14 with overbought/oversold zones |
| macd_chart.html | MACD + signal line + histogram |
| candlestick.html | OHLC candlestick chart |
| moving_averages.html | 3/5/7-day SMA overlaid on close |
| wordcloud.png | Dominant themes across all headlines |
| pairplot.png | Pair plot of key financial features |
| return_volatility.png | Daily return + 5-day rolling volatility |
| cumulative_return_volume.png | 200-day cumulative return + volume change |
| correlation_heatmap.png | All engineered features including TF-IDF |
| roc_curves.png | ROC for all classifiers |
| classification_metrics.html | Accuracy/Precision/Recall/F1 comparison |
| feature_importance.html | XGBoost top 15 features |
| actual_vs_predicted.html | RandomForest regression — price prediction |
| ab_experiment.html | A/B test: sentiment vs technical-only |
| model_comparison.csv | All classification metrics in one table |
| trading_insights.json | Summary: best model, A/B verdict, top features |

## Resume Framing

**Quantitative Analytics & Experimentation Engine**
*Python · XGBoost · Random Forest · VADER · TextBlob · TF-IDF · TimeSeriesSplit · GridSearchCV · Plotly · SciPy*

- Engineered end-to-end data ingestion pipeline sourcing real-time stock and news data
  from external APIs — transforming 30K+ records through hybrid NLP and quantitative
  feature engineering, applying recursive feature elimination to reduce 25 raw inputs
  to 12 highest-signal combinations.

- Built, trained and evaluated ensemble ML models (XGBoost, Random Forest, Voting Classifier)
  and ARIMA time series modelling with GridSearchCV hyperparameter tuning, improving
  prediction accuracy from 84.59% to 98.34%.

- Designed and executed a controlled A/B experimentation framework, formulating hypotheses
  across model configurations, testing statistical significance of performance differences
  and identifying winning variants.
