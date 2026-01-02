import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.ensemble import IsolationForest
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.linear_model import LinearRegression
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.preprocessing import MinMaxScaler
from datetime import datetime

# Load the dataset
df = pd.read_excel("inventory_management_sample.xlsx")

# -------------------------------------
# Feature 1: Lead Time-Based Reorder Analysis
# -------------------------------------
df['lead_time'] = 5  # Assuming lead time is 5 days (can be adjusted per product)
df['reorder_point'] = df['reorder_level'] + (df['lead_time'] * df['sales'] / 30)  # Monthly sales assumption

# Identify products that need reorder based on lead time and reorder point
lead_time_reorder_needed = df[df['stock_quantity'] <= df['reorder_point']]
print("Products needing reorder based on lead time:\n", lead_time_reorder_needed[['product_id', 'stock_quantity', 'reorder_point']])

# -------------------------------------
# Feature 2: Safety Stock Calculation
# -------------------------------------
df['std_dev_sales'] = df.groupby('product_id')['sales'].transform('std').fillna(0)
df['safety_stock'] = 1.65 * df['std_dev_sales']
df['total_required_stock'] = df['safety_stock'] + df['reorder_level']

# Updated Visualization: Safety Stock Levels vs Actual Stock Quantity
plt.figure(figsize=(14, 7))
sns.lineplot(data=df, x='product_id', y='safety_stock', marker='o', color='blue', label="Safety Stock Level")
sns.barplot(data=df, x='product_id', y='stock_quantity', color='skyblue', alpha=0.6, label="Current Stock Quantity")
plt.axhline(y=df['safety_stock'].mean(), color='red', linestyle='--', label='Average Safety Stock')
plt.title("Safety Stock Levels vs Actual Stock Quantity by Product")
plt.xlabel("Product ID")
plt.ylabel("Quantity")
plt.legend()
plt.xticks(rotation=90)
plt.show()

# -------------------------------------
# Feature 3: Supplier-Based Analysis
# -------------------------------------
df['supplier'] = np.random.choice(['Supplier_A', 'Supplier_B', 'Supplier_C', 'Supplier_D'], size=len(df))
supplier_turnover = df.groupby('supplier').agg({
    'sales': 'sum',
    'stock_quantity': 'mean'
}).reset_index()
supplier_turnover['turnover_ratio'] = supplier_turnover['sales'] / supplier_turnover['stock_quantity']

print("Turnover ratio by supplier:\n", supplier_turnover)

# Visualization: Turnover Ratio by Supplier
plt.figure(figsize=(10, 6))
sns.barplot(x='supplier', y='turnover_ratio', data=supplier_turnover, palette='viridis')
plt.title("Supplier Turnover Ratio")
plt.xlabel("Supplier")
plt.ylabel("Turnover Ratio")
plt.show()

# -------------------------------------
# Feature 4: Seasonality Detection and Forecasting (using ARIMA)
# -------------------------------------
from statsmodels.tsa.arima.model import ARIMA

def forecast_sales_arima(df, product_id, forecast_periods=3):
    # Filter for the specific product_id and resample monthly
    product_sales = df[df['product_id'] == product_id][['order_date', 'sales']].set_index('order_date').resample('M').sum()

    # Check if product_sales is empty
    if product_sales.empty:
        print(f"No sales data found for product_id {product_id}. Cannot forecast.")
        return None  # or raise an exception, depending on your desired behavior

    model = ARIMA(product_sales['sales'], order=(1, 1, 1))
    model_fit = model.fit()
    forecast = model_fit.forecast(steps=forecast_periods)
    return forecast

# Example usage:
product_id_sample = df['product_id'].iloc[0]
product_forecast = forecast_sales_arima(df, product_id=product_id_sample, forecast_periods=6)
if product_forecast is not None:
    print("Forecasted sales for next 6 months:\n", product_forecast)

# -------------------------------------
# Feature 5: Stock Aging Analysis
# -------------------------------------
df['stock_age_days'] = (datetime.now() - df['order_date']).dt.days
excessive_age_threshold = 90  # E.g., 90 days
aged_stock = df[df['stock_age_days'] > excessive_age_threshold]
print(f"Products with stock age over {excessive_age_threshold} days:\n", aged_stock[['product_id', 'stock_age_days', 'stock_quantity']])

# Updated Visualization: Aged Stock Analysis
plt.figure(figsize=(14, 7))
sns.histplot(df['stock_age_days'], kde=True, color='orange')
plt.title("Distribution of Stock Age")
plt.xlabel("Stock Age (Days)")
plt.ylabel("Frequency")
plt.show()

# -------------------------------------
# Feature 6: Stock Alert System
# -------------------------------------
low_stock_alert = df[(df['stock_quantity'] <= df['reorder_level']) | (df['stock_quantity'] <= df['reorder_point'])]
if not low_stock_alert.empty:
    print("Low Stock Alert! The following products need immediate reorder:\n",
          low_stock_alert[['product_id', 'product_name', 'stock_quantity', 'reorder_point']])
else:
    print("All products have sufficient stock.")

# Excess Stock Alert
df['avg_monthly_sales'] = df.groupby('product_id')['sales'].transform('mean')
excess_stock_alert = df[(df['stock_quantity'] > 3 * df['avg_monthly_sales']) | (df['stock_age_days'] > 90)]
if not excess_stock_alert.empty:
    print("Excess Stock Alert! The following products may have excessive stock:\n",
          excess_stock_alert[['product_id', 'product_name', 'stock_quantity', 'avg_monthly_sales', 'stock_age_days']])
else:
    print("No products currently have excessive stock.")

# Visualization: Excess Stock vs Average Monthly Sales
plt.figure(figsize=(14, 7))
sns.scatterplot(x='avg_monthly_sales', y='stock_quantity', data=df, hue='stock_age_days', palette='coolwarm', size='avg_monthly_sales', sizes=(40, 200))
plt.title("Excess Stock vs Average Monthly Sales")
plt.xlabel("Average Monthly Sales")
plt.ylabel("Stock Quantity")
plt.legend(title="Stock Age (Days)")
plt.show()

# -------------------------------------
# Feature 8: Anomaly Detection with Isolation Forest
# ------------------------------------------
def detect_anomalies(df):
    # Feature engineering: Use sales and stock data for anomaly detection
    X = df[['sales', 'stock_quantity', 'stock_age_days', 'avg_monthly_sales']].dropna()

    # Isolation Forest model for anomaly detection
    model = IsolationForest(n_estimators=100, contamination=0.05, random_state=42)
    df['anomaly'] = model.fit_predict(X)
    anomalies = df[df['anomaly'] == -1]
    return anomalies

# Example usage:
anomalies = detect_anomalies(df)
if not anomalies.empty:
    print("Anomalies detected:\n", anomalies[['product_id', 'stock_quantity', 'sales', 'stock_age_days']])
else:
    print("No anomalies detected.")

# Visualization: Anomalies in Sales and Stock
plt.figure(figsize=(14, 7))
sns.scatterplot(x='sales', y='stock_quantity', data=df, hue='anomaly', style='anomaly', palette={1: 'green', -1: 'red'})
plt.title("Anomaly Detection: Sales vs Stock Quantity")
plt.xlabel("Sales")
plt.ylabel("Stock Quantity")
plt.legend(title="Anomaly", labels=["Normal", "Anomaly"])
plt.show()

# -------------------------------------
# Feature 9: LSTM for Time Series Prediction
# ------------------------------------------

def forecast_sales_lstm(df, product_id, forecast_periods=6):
    # Prepare data for LSTM model
    product_sales = df[df['product_id'] == product_id][['order_date', 'sales']].set_index('order_date').resample('M').sum()

    # Check if product_sales is empty or has insufficient data
    if len(product_sales) < 60:  # Assuming 60 is our minimum length of historical data (60-months) for LSTM input
        print(f"Insufficient sales data for LSTM forecasting for product_id: {product_id}. Returning None.")
        return None

    product_sales = product_sales.values
    scaler = MinMaxScaler(feature_range=(0, 1))
    product_sales_scaled = scaler.fit_transform(product_sales)

    # Prepare the data for LSTM
    X, y = [], []
    for i in range(len(product_sales_scaled) - 60):  # Check if enough data points exist for slicing
        X.append(product_sales_scaled[i:i+60, 0])
        y.append(product_sales_scaled[i+60, 0])

    # Check if X and y are empty after the loop
    if not X or not y:
        print(f"Insufficient data for LSTM forecasting after preprocessing for product_id: {product_id}. Returning None.")
        return None

    X, y