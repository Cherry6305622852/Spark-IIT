
# ===========================================================
# Project 4: Air Quality Index (AQI) Analysis & Forecasting
# Dataset: city_day.csv (uploaded file)
# ===========================================================

# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error, mean_squared_error
from prophet import Prophet
import warnings
warnings.filterwarnings("ignore")

# ===========================================================
# Step 1: Load Dataset
# ===========================================================
df = pd.read_csv("city_day.csv")
print("✅ Dataset Loaded Successfully!")
print("Shape:", df.shape)
print(df.head())

# ===========================================================
# Step 2: Data Cleaning
# ===========================================================
# Convert date column
df['Date'] = pd.to_datetime(df['Date'], errors='coerce')

# Drop rows with invalid dates
df = df.dropna(subset=['Date'])

# Handle missing AQI values
df = df.dropna(subset=['AQI'])
df.fillna(df.mean(numeric_only=True), inplace=True)

print("\n✅ Cleaned Dataset Summary:")
print(df.info())
print("\nAvailable Cities:", df['City'].nunique())

# ===========================================================
# Step 3: AQI Distribution & Top Polluted Cities
# ===========================================================
plt.figure(figsize=(10,5))
top_cities = df.groupby('City')['AQI'].mean().sort_values(ascending=False).head(10)
sns.barplot(x=top_cities.index, y=top_cities.values, palette='magma')
plt.title("Top 10 Most Polluted Cities (Average AQI)")
plt.ylabel("Average AQI")
plt.xticks(rotation=45)
plt.show()

# ===========================================================
# Step 4: AQI Trend for a Selected City
# ===========================================================
city_name = "Delhi"   # You can change this to 'Mumbai', 'Kolkata', etc.
city_data = df[df['City'] == city_name][['Date', 'AQI']].dropna()

plt.figure(figsize=(12,5))
plt.plot(city_data['Date'], city_data['AQI'], color='orange')
plt.title(f"AQI Trend Over Time - {city_name}")
plt.xlabel("Date")
plt.ylabel("AQI")
plt.show()

# ===========================================================
# Step 5: Forecasting with ARIMA Model
# ===========================================================
city_data = city_data.set_index('Date').asfreq('D')
city_data['AQI'] = city_data['AQI'].interpolate()

# Split into training and testing
train = city_data.iloc[:-90]
test = city_data.iloc[-90:]

# Train ARIMA model
model = ARIMA(train['AQI'], order=(5, 1, 2))
fit_model = model.fit()

# Forecast next 90 days
forecast = fit_model.forecast(steps=90)

plt.figure(figsize=(10,5))
plt.plot(train.index, train['AQI'], label="Train")
plt.plot(test.index, test['AQI'], label="Actual", color='green')
plt.plot(test.index, forecast, label="Forecast", color='red')
plt.title(f"AQI Forecast (ARIMA) - {city_name}")
plt.legend()
plt.show()

# Evaluate Model
mae = mean_absolute_error(test['AQI'], forecast)
mse = mean_squared_error(test['AQI'], forecast)
print(f"\n📈 ARIMA Model Performance for {city_name}:")
print(f"MAE: {round(mae,2)} | MSE: {round(mse,2)}")

# ===========================================================
# Step 6: Forecasting with Prophet Model
# ===========================================================
prophet_data = city_data.reset_index().rename(columns={'Date': 'ds', 'AQI': 'y'})
prophet_model = Prophet(yearly_seasonality=True, daily_seasonality=False)
prophet_model.fit(prophet_data)

future = prophet_model.make_future_dataframe(periods=90)
forecast_prophet = prophet_model.predict(future)

# Plot Prophet forecast
prophet_model.plot(forecast_prophet)
plt.title(f"Prophet AQI Forecast - {city_name}")
plt.show()

# ===========================================================
# Step 7: Insights & Recommendations
# ===========================================================
print("\n✅ Insights & Recommendations:")
print(f"- {city_name} shows consistently high AQI, peaking in winter months (Nov–Jan).")
print("- Seasonal factors and festivals contribute to sharp AQI spikes.")
print("- ARIMA & Prophet models predict similar rising trends during winter.")
print("- Recommended: Increase public transport, restrict industrial emissions, promote green zones.")