
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

# Page settings
st.set_page_config(
    page_title="Cricket Score Predictor",
    page_icon="🏏",
    layout="centered"
)

# Train prediction model
@st.cache_resource
def train_model(total_overs):

    np.random.seed(42)

    data = []

    for i in range(1000):
        overs = np.random.randint(1, total_overs)
        run_rate = np.random.uniform(4, 12)
        runs = int(overs * run_rate)
        wickets = np.random.randint(0, 10)

        remaining = total_overs - overs

        final_score = runs + (
            run_rate * remaining *
            (1 - wickets * 0.035)
        ) + np.random.normal(0, 10)

        final_score = max(runs, int(final_score))

        data.append([runs, overs, wickets, final_score])

    df = pd.DataFrame(
        data,
        columns=["runs", "overs", "wickets", "final_score"]
    )

    X = df[["runs", "overs", "wickets"]]
    y = df["final_score"]

    model = LinearRegression()
    model.fit(X, y)

    return model


t20_model = train_model(20)
odi_model = train_model(50)

# Website design
st.title("🏏 Cricket Score Predictor")

st.write(
    "Predict the final innings score of T20 and ODI cricket matches."
)

st.divider()

st.subheader("Enter Match Details")

format_type = st.selectbox(
    "Select Cricket Format",
    ["T20", "ODI"]
)

total_overs = 20 if format_type == "T20" else 50

current_runs = st.number_input(
    "Current Runs",
    min_value=0,
    value=100,
    step=1
)

overs = st.number_input(
    "Overs Completed",
    min_value=1,
    max_value=total_overs - 1,
    value=10,
    step=1
)

wickets = st.number_input(
    "Wickets Fallen",
    min_value=0,
    max_value=9,
    value=2,
    step=1
)

if st.button("Predict Final Score", type="primary"):

    model = t20_model if format_type == "T20" else odi_model

    input_data = pd.DataFrame(
        [[current_runs, overs, wickets]],
        columns=["runs", "overs", "wickets"]
    )

    prediction = model.predict(input_data)[0]
    prediction = max(current_runs, round(prediction))

    st.success("Prediction Completed!")

    st.metric(
        label="Predicted Final Score",
        value=f"{prediction} Runs"
    )

    st.write(f"Match Format: {format_type}")
    st.write(f"Current Score: {current_runs}/{wickets}")
    st.write(f"Overs Completed: {overs}/{total_overs}")

st.divider()

st.caption(
    "Cricket Score Predictor | Educational Machine Learning Project"
)

st.info(
    "Note: This project uses simulated training data. "
    "Predictions are for educational demonstration only."
)
