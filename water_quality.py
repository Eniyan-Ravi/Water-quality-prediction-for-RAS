import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, AdaBoostRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor
import streamlit as st

# Load the dataset
data = pd.read_csv("aquaculture.csv")

# Define features and target outputs
feature_columns = data.drop(
    ["Water Quality Index", "Ammonia and Nitrite Levels", "pH Stability", "Algal Bloom Risk"],
    axis=1
).columns

X = data[feature_columns]

# Define multiple models for comparison
model_candidates = {
    "RandomForest": RandomForestRegressor(random_state=42),
    "GradientBoosting": GradientBoostingRegressor(random_state=42),
    "AdaBoost": AdaBoostRegressor(n_estimators=50, random_state=42),
    "KNeighbors": KNeighborsRegressor(n_neighbors=5),
    "SVR": SVR(),
    "LinearRegression": LinearRegression(),
    "XGBoost": XGBRegressor(random_state=42),
}

# Train and evaluate models for each target
metrics = {}
best_models = {}

for target in ["Water Quality Index", "Ammonia and Nitrite Levels", "pH Stability", "Algal Bloom Risk"]:
    y = data[target]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    # Store evaluation results
    target_metrics = []
    predictions_comparison = {}

    for model_name, model in model_candidates.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        predictions_comparison[model_name] = y_pred  # Store predictions for plotting

        mse = mean_squared_error(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
        accuracy = 100 - mape

        target_metrics.append({
            "Model": model_name,
            "MSE": mse,
            "MAE": mae,
            "R²": r2,
            "MAPE": mape,
            "Accuracy (%)": accuracy
        })

    # Determine the best model based on MSE
    best_model = sorted(target_metrics, key=lambda x: x["MSE"])[0]
    best_models[target] = {
        "Model": model_candidates[best_model["Model"]],
        "Metrics": best_model
    }

    metrics[target] = target_metrics

    # Plot prediction differences
    plt.figure(figsize=(10, 6))
    for model_name, preds in predictions_comparison.items():
        plt.plot(range(len(y_test)), y_test.values, label="Actual Values", color="black", linewidth=1.5)
        plt.plot(range(len(preds)), preds, label=f"{model_name} Predictions", alpha=0.7)
    
    plt.title(f"Prediction Comparison for {target}")
    plt.xlabel("Sample Index")
    plt.ylabel(target)
    plt.legend()
    st.pyplot(plt)
    plt.clf()

# Streamlit App
st.title("Aquaculture Water Quality Prediction App")

# Sidebar for user input
st.sidebar.header("Enter Input Values or Upload Batch Data")

def user_input_features():
    input_data = {}
    for col in feature_columns:
        min_val = float(data[col].min())
        max_val = float(data[col].max())
        default_val = float(data[col].mean())

        input_data[col] = st.sidebar.slider(
            f"{col}", min_value=min_val, max_value=max_val, value=default_val, step=0.1
        )
    return pd.DataFrame(input_data, index=[0])

# Upload CSV File
uploaded_file = st.sidebar.file_uploader("Upload your input CSV file", type=["csv"])

if uploaded_file is not None:
    input_df = pd.read_csv(uploaded_file)
    input_df = input_df[feature_columns]
    st.subheader("Uploaded Batch Data")
    st.write(input_df)
else:
    input_df = user_input_features()

# Display predictions for each target output
st.subheader("Predictions for All Outputs")

predictions = {}
for target, model_info in best_models.items():
    prediction = model_info["Model"].predict(input_df)
    predictions[target] = prediction

# Create a DataFrame for predictions
predictions_df = pd.DataFrame(predictions)

# Display predictions as a table
st.subheader("Prediction Table")
st.write(predictions_df)

# Display Model Comparison Table
st.subheader("Model Comparison Metrics for Each Target")

for target, target_metrics in metrics.items():
    st.write(f"**{target}**")
    target_df = pd.DataFrame(target_metrics)
    st.write(target_df)

    # Bar plot for model comparison
    plt.figure(figsize=(12, 6))
    target_df.set_index("Model")[["MSE", "R²", "Accuracy (%)"]].plot(kind="bar", figsize=(12, 6))
    plt.title(f"Model Performance for {target}")
    plt.ylabel("Metric Value")
    plt.xticks(rotation=45)
    plt.tight_layout()
    st.pyplot(plt)
