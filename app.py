
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

# -----------------------------------
# PAGE SETTINGS
# -----------------------------------

st.set_page_config(
    page_title="Cricket Insight",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# -----------------------------------
# CUSTOM WEBSITE DESIGN
# -----------------------------------

st.markdown("""
<style>

#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

header {
    visibility: hidden;
}

[data-testid="stToolbar"] {
    visibility: hidden;
}

[data-testid="stDecoration"] {
    visibility: hidden;
}

[data-testid="stSidebar"] {
    display: none;
}

.stApp {
    background: #F7FAF8;
    color: #19352A;
    font-family: Arial, sans-serif;
}

.block-container {
    max-width: 1100px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

.main-title {
    font-size: 46px;
    font-weight: 800;
    color: #147D50;
    text-align: center;
    margin-bottom: 5px;
}

.subtitle {
    text-align: center;
    font-size: 17px;
    color: #65776D;
    margin-bottom: 35px;
}

.section-title {
    color: #19352A;
    font-size: 23px;
    font-weight: 700;
    margin-top: 25px;
    margin-bottom: 15px;
}

.result-card {
    background: #E5F5EB;
    border: 1px solid #B9E2C9;
    border-radius: 18px;
    padding: 30px;
    text-align: center;
    margin-top: 25px;
}

.result-label {
    color: #397454;
    font-size: 17px;
}

.result-number {
    color: #147D50;
    font-size: 52px;
    font-weight: 800;
}

.stButton > button {
    background: #147D50;
    color: white;
    border: none;
    border-radius: 10px;
    height: 48px;
    font-weight: 700;
    width: 100%;
}

.stButton > button:hover {
    background: #0D603C;
    color: white;
}

div[data-testid="stNumberInput"] input {
    border-radius: 9px;
}

div[data-testid="stRadio"] label {
    color: #19352A;
    font-weight: 600;
}

@media (max-width: 768px) {
    .main-title {
        font-size: 32px;
    }

    .subtitle {
        font-size: 14px;
    }

    .result-number {
        font-size: 40px;
    }

    .block-container {
        padding: 1rem;
    }
}

</style>
""", unsafe_allow_html=True)


# -----------------------------------
# MACHINE LEARNING MODEL
# -----------------------------------

@st.cache_resource
def train_model(total_overs):

    np.random.seed(42)

    samples = 1500

    overs = np.random.uniform(
        1,
        total_overs,
        samples
    )

    wickets = np.random.randint(
        0,
        10,
        samples
    )

    run_rate = np.random.uniform(
        4,
        11,
        samples
    )

    current_runs = (
        run_rate * overs
        + np.random.normal(0, 5, samples)
    )

    current_runs = np.maximum(current_runs, 0)

    remaining_overs = total_overs - overs

    future_run_rate = (
        run_rate * (1 - 0.045 * wickets)
    )

    future_run_rate = np.maximum(
        future_run_rate,
        2.5
    )

    final_score = (
        current_runs
        + remaining_overs * future_run_rate
        + np.random.normal(0, 8, samples)
    )

    final_score = np.maximum(final_score, current_runs)

    data = pd.DataFrame({
        "runs": current_runs,
        "overs": overs,
        "wickets": wickets,
        "final_score": final_score
    })

    X = data[["runs", "overs", "wickets"]]
    y = data["final_score"]

    model = LinearRegression()
    model.fit(X, y)

    return model


# -----------------------------------
# WEBSITE HEADER
# -----------------------------------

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

st.markdown("---")

# -----------------------------------
# MATCH FORMAT
# -----------------------------------

st.markdown(
    '<div class="section-title">Match Information</div>',
    unsafe_allow_html=True
)

match_format = st.radio(
    "Select Match Format",
    ["T20", "ODI"],
    horizontal=True
)

total_overs = 20 if match_format == "T20" else 50

st.caption(
    f"You selected {match_format} cricket "
    f"({total_overs} overs)."
)

# -----------------------------------
# USER INPUT
# -----------------------------------

st.markdown(
    '<div class="section-title">Current Match Details</div>',
    unsafe_allow_html=True
)

col1, col2, col3 = st.columns(3)

with col1:
    current_runs = st.number_input(
        "Current Runs",
        min_value=0,
        max_value=500,
        value=80,
        step=1
    )

with col2:
    current_overs = st.number_input(
        "Overs Completed",
        min_value=0.1,
        max_value=float(total_overs),
        value=10.0,
        step=0.1
    )

with col3:
    wickets = st.number_input(
        "Wickets Fallen",
        min_value=0,
        max_value=10,
        value=2,
        step=1
    )

st.write("")

# -----------------------------------
# PREDICTION
# -----------------------------------

if st.button("Predict Final Score", use_container_width=True):

    model = train_model(total_overs)

    input_data = pd.DataFrame({
        "runs": [current_runs],
        "overs": [current_overs],
        "wickets": [wickets]
    })

    prediction = model.predict(input_data)[0]

    prediction = max(
        current_runs,
        round(prediction)
    )

    st.markdown(
        f"""
        <div class="result-card">
            <div class="result-label">
                Predicted Final Score
            </div>
            <div class="result-number">
                {prediction} Runs
            </div>
            <p style="color:#397454;">
                {match_format} Match Prediction
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.success(
        "Your cricket score prediction is ready!"
    )

# -----------------------------------
# FOOTER
# -----------------------------------

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center; color:#718078;
    font-size:13px; padding:15px;">
        © 2027 Cricket Insight | Built with Python & Machine Learning
        <br><br>
        Educational project using simulated cricket data.
        Predictions are estimates, not actual match forecasts.
    </div>
    """,
    unsafe_allow_html=True
)
