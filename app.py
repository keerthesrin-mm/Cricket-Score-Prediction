
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

# Page configuration
st.set_page_config(
    page_title="Cricket Insight",
    page_icon="🏏",
    layout="wide"
)

# Custom styling
st.markdown("""
<style>
.stApp {
    background-color: #F7FAF8;
    color: #19352A;
}

.main-title {
    font-size: 48px;
    font-weight: 800;
    color: #147D50;
    text-align: center;
}

.subtitle {
    text-align: center;
    color: #718078;
    font-size: 18px;
    margin-bottom: 35px;
}

.section-title {
    font-size: 25px;
    font-weight: 700;
    color: #19352A;
}

div.stButton > button {
    background-color: #168653;
    color: white;
    border-radius: 12px;
    border: none;
    padding: 12px;
    font-weight: bold;
    width: 100%;
}

div.stButton > button:hover {
    background-color: #106B41;
    color: white;
}

.result-card {
    background-color: #E4F5EA;
    padding: 30px;
    border-radius: 18px;
    text-align: center;
    border: 1px solid #C8E8D3;
}

.result-label {
    color: #47765B;
    font-size: 17px;
}

.result-number {
    color: #087443;
    font-size: 48px;
    font-weight: 800;
}
</style>
""", unsafe_allow_html=True)


# Train model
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

        data.append([
            runs, overs, wickets, final_score
        ])

    df = pd.DataFrame(
        data,
        columns=[
            "runs", "overs",
            "wickets", "final_score"
        ]
    )

    X = df[["runs", "overs", "wickets"]]
    y = df["final_score"]

    model = LinearRegression()
    model.fit(X, y)

    return model


t20_model = train_model(20)
odi_model = train_model(50)


# Website header
st.markdown(
    '<div class="main-title">🏏 CRICKET INSIGHT</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Predict the game. Understand the numbers.'
    '</div>',
    unsafe_allow_html=True
)

st.divider()

# Introduction
st.markdown(
    '<div class="section-title">Match Prediction</div>',
    unsafe_allow_html=True
)

st.write(
    "Enter the current match details to estimate "
    "the final innings score."
)

st.write("")

# Match format
format_type = st.radio(
    "SELECT MATCH FORMAT",
    ["T20", "ODI"],
    horizontal=True
)

total_overs = 20 if format_type == "T20" else 50

st.markdown("### Match Details")

col1, col2, col3 = st.columns(3)

with col1:
    current_runs = st.number_input(
        "Current Runs",
        min_value=0,
        value=100
    )

with col2:
    overs = st.number_input(
        "Overs Completed",
        min_value=1,
        max_value=total_overs - 1,
        value=10
    )

with col3:
    wickets = st.number_input(
        "Wickets Fallen",
        min_value=0,
        max_value=9,
        value=2
    )

st.write("")

# Prediction
if st.button("🏏 Predict Final Score"):

    model = (
        t20_model if format_type == "T20"
        else odi_model
    )

    input_data = pd.DataFrame(
        [[current_runs, overs, wickets]],
        columns=["runs", "overs", "wickets"]
    )

    prediction = model.predict(input_data)[0]
    prediction = max(current_runs, round(prediction))

    st.write("")

    st.markdown(
        f"""
        <div class="result-card">
            <div class="result-label">
                PREDICTED FINAL SCORE
            </div>
            <div class="result-number">
                {prediction} Runs
            </div>
            <p>{format_type} Cricket Prediction</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.write("")
    st.success(
        f"Current score: {current_runs}/{wickets} "
        f"after {overs} overs."
    )

st.divider()

st.markdown(
    "<center>CRICKET INSIGHT | Powered by Machine Learning</center>",
    unsafe_allow_html=True
)

st.caption(
    "Educational demonstration using simulated cricket data. "
    "Predictions are not guaranteed real-match forecasts."
)
