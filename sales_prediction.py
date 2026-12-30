
# =====================================================
# MONTHLY SALES PREDICTION AND FORECASTING PROJECT
# Algorithm: Linear Regression
# Dataset: Historical_Sales_Data(4).xlsx
# =====================================================

import os
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# 1. CREATE OUTPUT FOLDER
os.makedirs("Project_Results", exist_ok=True)

# 2. LOAD DATASET
print("\nLOADING HISTORICAL SALES DATA...")

df = pd.read_excel("Historical_Sales_Data.xlsx")

print("\nOriginal Dataset:")
print(df.head())

# 3. DATA CLEANING
print("\nCLEANING DATA...")

df.columns = df.columns.str.strip()

df["Month"] = pd.to_datetime(
    df["Month"],
    format="%b-%Y",
    errors="coerce"
)

df["Sales"] = pd.to_numeric(
    df["Sales"],
    errors="coerce"
)

df = df.dropna(subset=["Month", "Sales"])
df = df[df["Sales"] >= 0]
df = df.drop_duplicates()
df = df.sort_values("Month")

df = df.groupby("Month", as_index=False)["Sales"].sum()

print("Data cleaning completed!")
print("Total records:", len(df))

# 4. HISTORICAL SALES VISUALIZATION
plt.figure(figsize=(12, 5))

plt.plot(
    df["Month"],
    df["Sales"],
    marker="o",
    label="Historical Sales"
)

plt.title("Historical Monthly Sales")
plt.xlabel("Month")
plt.ylabel("Sales")
plt.legend()
plt.grid(True)
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("Project_Results/Historical_Sales.png")
plt.close()

# 5. PREPARE DATA FOR MACHINE LEARNING
df["Time"] = np.arange(len(df))

X = df[["Time"]]
y = df["Sales"]

# Chronological 80:20 split
split = int(len(df) * 0.8)

X_train = X.iloc[:split]
X_test = X.iloc[split:]

y_train = y.iloc[:split]
y_test = y.iloc[split:]

# 6. TRAIN LINEAR REGRESSION MODEL
print("\nTRAINING PREDICTIVE MODEL...")

model = LinearRegression()
model.fit(X_train, y_train)

# 7. PREDICT TEST DATA
y_pred = model.predict(X_test)

# 8. MODEL EVALUATION
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nMODEL EVALUATION RESULTS")
print("------------------------")
print("MAE:", round(mae, 2))
print("MSE:", round(mse, 2))
print("RMSE:", round(rmse, 2))
print("R2 Score:", round(r2, 3))

# 9. ACTUAL VS PREDICTED GRAPH
plt.figure(figsize=(12, 5))

plt.plot(
    df["Month"].iloc[split:],
    y_test,
    marker="o",
    label="Actual Sales"
)

plt.plot(
    df["Month"].iloc[split:],
    y_pred,
    marker="s",
    linestyle="--",
    label="Predicted Sales"
)

plt.title("Actual vs Predicted Sales")
plt.xlabel("Month")
plt.ylabel("Sales")
plt.legend()
plt.grid(True)
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("Project_Results/Actual_vs_Predicted.png")
plt.close()

# 10. FORECAST NEXT SIX MONTHS
future_time = np.arange(len(df), len(df) + 6)

future_X = pd.DataFrame({
    "Time": future_time
})

future_predictions = model.predict(future_X)

future_months = pd.date_range(
    start=df["Month"].max() + pd.offsets.MonthBegin(1),
    periods=6,
    freq="MS"
)

forecast_df = pd.DataFrame({
    "Month": future_months,
    "Predicted_Sales": future_predictions
})

print("\nNEXT SIX MONTHS SALES FORECAST")
print(forecast_df.to_string(index=False))

# 11. FUTURE FORECAST GRAPH
plt.figure(figsize=(12, 5))

plt.plot(
    df["Month"],
    df["Sales"],
    marker="o",
    label="Historical Sales"
)

plt.plot(
    forecast_df["Month"],
    forecast_df["Predicted_Sales"],
    marker="s",
    linestyle="--",
    label="Future Forecast"
)

plt.title("Future Monthly Sales Forecast")
plt.xlabel("Month")
plt.ylabel("Sales")
plt.legend()
plt.grid(True)
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("Project_Results/Future_Sales_Forecast.png")
plt.close()

# 12. SAVE FORECAST RESULTS FOR POWER BI
historical_results = df[["Month", "Sales"]].copy()

historical_results.rename(
    columns={"Sales": "Actual_Sales"},
    inplace=True
)

historical_results["Predicted_Sales"] = np.nan
historical_results["Type"] = "Historical"

historical_results.loc[
    split:, "Predicted_Sales"
] = y_pred

historical_results.loc[
    split:, "Type"
] = "Test Prediction"

future_results = forecast_df.copy()
future_results["Actual_Sales"] = np.nan
future_results["Type"] = "Future Forecast"

future_results = future_results[
    ["Month", "Actual_Sales", "Predicted_Sales", "Type"]
]

results = pd.concat(
    [historical_results, future_results],
    ignore_index=True
)

results.to_csv(
    "Project_Results/Forecast_Results.csv",
    index=False
)

# 13. SAVE MODEL ACCURACY
metrics = pd.DataFrame({
    "Metric": ["MAE", "MSE", "RMSE", "R2 Score"],
    "Value": [mae, mse, rmse, r2]
})

metrics.to_csv(
    "Project_Results/Model_Accuracy.csv",
    index=False
)

# 14. SAVE CLEANED DATA
df.to_excel(
    "Project_Results/Cleaned_Sales_Data.xlsx",
    index=False
)

# 15. FINAL MESSAGE
print("\n====================================")
print("PROJECT COMPLETED SUCCESSFULLY!")
print("====================================")

print("\nFiles created inside Project_Results:")
print("1. Historical_Sales.png")
print("2. Actual_vs_Predicted.png")
print("3. Future_Sales_Forecast.png")
print("4. Forecast_Results.csv")
print("5. Model_Accuracy.csv")
print("6. Cleaned_Sales_Data.xlsx")

print("\nYou can now use Forecast_Results.csv in Power BI.")
