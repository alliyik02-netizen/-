import ccxt
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# -----------------------------
# 1. 업비트에서 XRP/KRW 일봉 데이터 가져오기
# -----------------------------
exchange = ccxt.upbit()

symbol = "XRP/KRW"
timeframe = "1d"
limit = 200

ohlcv = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)

df = pd.DataFrame(
    ohlcv,
    columns=["timestamp", "open", "high", "low", "close", "volume"],
)

df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")

# -----------------------------
# 2. 기술적 지표 생성
# -----------------------------
df["ma5"] = df["close"].rolling(5).mean()
df["ma10"] = df["close"].rolling(10).mean()
df["ma20"] = df["close"].rolling(20).mean()

df["return_1"] = df["close"].pct_change(1)
df["return_3"] = df["close"].pct_change(3)
df["return_5"] = df["close"].pct_change(5)

df["volatility_5"] = df["close"].rolling(5).std()
df["volatility_10"] = df["close"].rolling(10).std()

# RSI 계산
delta = df["close"].diff()
gain = pd.Series(np.where(delta > 0, delta, 0), index=df.index)
loss = pd.Series(np.where(delta < 0, -delta, 0), index=df.index)

gain_14 = gain.rolling(14).mean()
loss_14 = loss.rolling(14).mean()

rs = gain_14 / loss_14
df["rsi14"] = 100 - (100 / (1 + rs))

# -----------------------------
# 3. 타겟 생성
# 다음 날 종가 예측용으로 다음 날 close를 target으로 설정
# -----------------------------
df["target"] = df["close"].shift(-1)

features = [
    "open",
    "high",
    "low",
    "close",
    "volume",
    "ma5",
    "ma10",
    "ma20",
    "return_1",
    "return_3",
    "return_5",
    "volatility_5",
    "volatility_10",
    "rsi14",
]

# 학습용 데이터는 target이 존재하는 구간만 사용
train_df = df.dropna().reset_index(drop=True)

X = train_df[features]
y = train_df["target"]

split_index = int(len(train_df) * 0.8)
X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]

# -----------------------------
# 4. 모델 학습
# -----------------------------
model = RandomForestRegressor(
    n_estimators=300,
    max_depth=8,
    random_state=42,
)

model.fit(X_train, y_train)

# -----------------------------
# 5. 테스트 성능 확인
# -----------------------------
pred_test = model.predict(X_test)
mae = mean_absolute_error(y_test, pred_test)
print(f"테스트 MAE: {mae:.2f}원")

# -----------------------------
# 6. 가장 최근 데이터로 다음 종가 예측
# -----------------------------
latest_features_df = df[features].dropna()
latest_row = latest_features_df.iloc[[-1]]

predicted_close = model.predict(latest_row)[0]
latest_index = latest_row.index[0]
latest_actual_close = df.loc[latest_index, "close"]
latest_date = df.loc[latest_index, "timestamp"]

print(f"최근 데이터 날짜: {latest_date}")
print(f"최근 실제 종가: {latest_actual_close:.2f}원")
print(f"예측 종가(다음 일봉 종가): {predicted_close:.2f}원")
