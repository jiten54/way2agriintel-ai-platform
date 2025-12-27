from fastapi import FastAPI
import pandas as pd
import numpy as np
import requests
import os
from statsmodels.tsa.statespace.sarimax import SARIMAX

app = FastAPI(
    title="Way2AgriIntel – Crop Price Intelligence",
    description="AI + Weather based crop price forecasting system",
    version="1.0"
)

# ---------------------------
# Load CSV safely
# ---------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(BASE_DIR, "price_data.csv")

df = pd.read_csv(CSV_PATH)
df["date"] = pd.to_datetime(df["date"])
df = df.set_index("date")

price = df["avg_monthly_price"]

# ---------------------------
# Train SARIMA
# ---------------------------
model = SARIMAX(price, order=(1,1,1), seasonal_order=(1,1,1,12))
model_fit = model.fit(disp=False)

# ---------------------------
# Weather API
# ---------------------------
def get_weather(lat=28.61, lon=77.20):
    url = (
        f"https://api.open-meteo.com/v1/forecast"
        f"?latitude={lat}&longitude={lon}"
        f"&daily=temperature_2m_max,precipitation_sum"
        f"&timezone=Asia/Kolkata"
    )
    data = requests.get(url).json()
    temp = data["daily"]["temperature_2m_max"][0]
    rain = data["daily"]["precipitation_sum"][0]
    return temp, rain

# ---------------------------
# Forecast utility
# ---------------------------
def get_forecast(months=12):
    return model_fit.forecast(months).round(2).tolist()

# ---------------------------
# 1️⃣ Forecast + Weather
# ---------------------------
@app.get("/predict")
def predict():
    future = get_forecast()
    temp, rain = get_weather()

    factor = 1
    if rain < 5:
        factor -= 0.1
    elif rain > 20:
        factor += 0.1
    if temp > 38:
        factor -= 0.1

    adjusted = [round(x*factor,2) for x in future]

    trend = "UP" if adjusted[-1] > adjusted[0] else "DOWN"

    advice = (
        "Good weather – hold stock and wait for higher prices."
        if factor > 1
        else "Weather risk – sell early or reduce exposure."
    )

    return {
        "temperature": temp,
        "rainfall": rain,
        "weather_factor": factor,
        "next_12_month_price_forecast": adjusted,
        "trend": trend,
        "advice": advice
    }

# ---------------------------
# 2️⃣ Risk API
# ---------------------------
@app.get("/risk")
def risk():
    future = get_forecast()
    vol = np.std(future)

    if vol > 200:
        level = "HIGH"
    elif vol > 100:
        level = "MEDIUM"
    else:
        level = "LOW"

    return {
        "price_volatility": round(float(vol),2),
        "risk_level": level
    }

# ---------------------------
# 3️⃣ Best Sell Month
# ---------------------------
@app.get("/best-sell")
def best_sell():
    future = get_forecast()
    months = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    best = months[np.argmax(future)]

    return {
        "best_month": best,
        "expected_price": max(future)
    }

# ---------------------------
# 4️⃣ Profit Calculator
# ---------------------------
@app.get("/profit")
def profit(quantity:int, cost_price:float):
    future = get_forecast()
    sell_price = max(future)

    profit = (sell_price - cost_price) * quantity

    return {
        "best_future_price": sell_price,
        "expected_profit": round(float(profit),2)
    }

# ---------------------------
# 5️⃣ Market Signal
# ---------------------------
@app.get("/signal")
def signal():
    future = get_forecast()

    if future[-1] > future[0]*1.1:
        s = "STRONG BUY"
    elif future[-1] > future[0]:
        s = "BUY"
    else:
        s = "SELL"

    return {"market_signal": s}


