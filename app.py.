import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

st.set_page_config(
    page_title="Gold Price Prediction",
    page_icon="💰",
    layout="wide"
)

st.title("💰 Gold Price Prediction")
st.subheader("Machine Learning Based Gold Price Prediction")

st.write(
    "Predict gold prices using historical data and "
    "Machine Learning algorithms."
)


# Convert volume values such as 1.5K and 2M into numbers
def convert_volume(value):
    if pd.isna(value):
        return 0.0

    value = str(value).strip().replace(",", "")

    if value in ["", "-", "nan"]:
        return 0.0

    multiplier = 1

    if value.upper().endswith("K"):
        multiplier = 1000
        value = value[:-1]
    elif value.upper().endswith("M"):
        multiplier = 1000000
        value = value[:-1]

    try:
        return float(value) * multiplier
    except ValueError:
        return 0.0


# Dataset upload
st.header("1. Upload Gold Price Dataset")

uploaded_file = st.file_uploader(
    "Upload your gold_price.csv file",
    type=["csv"]
)

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

else:
    try:
        df = pd.read_csv("gold_price.csv")
        st.success("Gold price dataset loaded successfully!")
    except FileNotFoundError:
        st.info("Please upload your gold_price.csv file.")
        st.stop()


st.write("Dataset Preview")
st.dataframe(df.head())

# Check required columns
required_columns = [
    "Date", "Price", "Open", "High",
    "Low", "Vol.", "Change %"
]

missing = [
    col for col in required_columns
    if col not in df.columns
]

if missing:
    st.error(f"Missing columns: {missing}")
    st.stop()


# Data preprocessing
st.header("2. Data Preprocessing")

df = df.copy()

price_columns = ["Price", "Open", "High", "Low"]

for col in price_columns:
    df[col] = pd.to_numeric(
        df[col].astype(str)
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False),
        errors="coerce"
    )

df["Vol."] = df["Vol."].apply(convert_volume)

df["Change %"] = pd.to_numeric(
    df["Change %"].astype(str).str.replace("%", "", regex=False),
    errors="coerce"
)

df = df.dropna(
    subset=["Price", "Open", "High", "Low", "Change %"]
)

if len(df) < 5:
    st.error("Not enough valid dataset rows for training.")
    st.stop()

st.success("Data preprocessing completed!")

st.write("Dataset size:", df.shape)


# Features and target
features = [
    "Open", "High", "Low", "Vol.", "Change %"
]

X = df[features]
y = df["Price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# Model selection
st.header("3. Train Machine Learning Models")

model_choice = st.selectbox(
    "Select Machine Learning Algorithm",
    [
        "Linear Regression",
        "Random Forest",
        "Gradient Boosting"
    ]
)

if model_choice == "Linear Regression":
    model = LinearRegression()

elif model_choice == "Random Forest":
    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )

else:
    model = GradientBoostingRegressor(
        random_state=42
    )


if st.button("Train Model"):
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    st.session_state["model"] = model
    st.session_state["model_name"] = model_choice

    mse = mean_squared_error(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    st.success("Model trained successfully!")

    col1, col2, col3 = st.columns(3)

    col1.metric("Mean Squared Error", f"{mse:.2f}")
    col2.metric("Mean Absolute Error", f"{mae:.2f}")
    col3.metric("R-squared", f"{r2:.4f}")


# Compare all three algorithms
st.header("4. Model Performance Comparison")

if st.button("Compare All Models"):

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=100, random_state=42
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            random_state=42
        )
    }

    results = []

    for name, algorithm in models.items():

        algorithm.fit(X_train, y_train)

        pred = algorithm.predict(X_test)

        results.append({
            "Model": name,
            "MSE": mean_squared_error(y_test, pred),
            "MAE": mean_absolute_error(y_test, pred),
            "R2 Score": r2_score(y_test, pred)
        })

    result_df = pd.DataFrame(results)

    st.dataframe(result_df, use_container_width=True)


# Prediction
st.header("5. Predict Gold Price")

if "model" not in st.session_state:
    st.warning("Please train a model before predicting.")
else:
    st.write(
        f"Selected model: {st.session_state['model_name']}"
    )

    col1, col2 = st.columns(2)

    with col1:
        open_price = st.number_input(
            "Open Price ($)",
            min_value=0.0,
            value=float(df["Open"].median())
        )

        high_price = st.number_input(
            "High Price ($)",
            min_value=0.0,
            value=float(df["High"].median())
        )

        low_price = st.number_input(
            "Low Price ($)",
            min_value=0.0,
            value=float(df["Low"].median())
        )

    with col2:
        volume = st.number_input(
            "Trading Volume",
            min_value=0.0,
            value=float(df["Vol."].median())
        )

        change = st.number_input(
            "Change Percentage (%)",
            value=float(df["Change %"].median())
        )

    if st.button("Predict Gold Price"):

        input_data = pd.DataFrame(
            [[
                open_price,
                high_price,
                low_price,
                volume,
                change
            ]],
            columns=features
        )

        predicted_price = st.session_state[
            "model"
        ].predict(input_data)[0]

        st.success(
            f"Predicted Gold Price: ${predicted_price:.2f}"
        )

st.divider()

st.caption("Gold Price Prediction | Machine Learning Project")
