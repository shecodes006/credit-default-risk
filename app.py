import joblib, shap
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

CUTOFF = 0.17  # replace with your "Best cutoff"

def add_features(d):
    d = d.copy()
    pay = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
    d["max_delay"] = d[pay].max(axis=1)
    d["months_late"] = (d[pay] > 0).sum(axis=1)
    d["utilisation"] = d["BILL_AMT1"] / d["LIMIT_BAL"]
    d["pay_ratio"] = (d["PAY_AMT1"] / d["BILL_AMT2"].clip(lower=1)).clip(0, 1)
    return d

# --- Page config & Theme CSS ---
st.set_page_config(
    page_title="Credit Default Risk",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Inter:wght@400;500;600&display=swap');

    :root {
        color-scheme: light !important;
        --bg-canvas: #E8EEF2;
        --card-bg: #FFFFFF;
        --text-primary: #1B2329;
        --text-muted: #6C7680;
        --lime-start: #E4F87D;
        --lime-end: #F4FCA9;
        --danger-bg: #FCEAEA;
        --danger-text: #B84242;
        --border-soft: rgba(27, 35, 41, 0.08);
    }

    .stApp {
        background-color: var(--bg-canvas) !important;
        color: var(--text-primary) !important;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    #MainMenu, footer, header[data-testid="stHeader"] {
        visibility: hidden;
        height: 0;
    }

    .block-container {
        max-width: 1040px;
        padding-top: 1.6rem;
        padding-bottom: 2.5rem;
    }

    .page-title {
        font-family: 'Instrument Serif', Georgia, serif !important;
        font-size: 2.85rem;
        line-height: 1.02;
        font-weight: 400;
        color: var(--text-primary);
        margin: 0;
        letter-spacing: -0.01em;
    }

    .page-subtitle {
        font-family: 'Inter', sans-serif;
        font-size: 0.9rem;
        color: var(--text-muted);
        margin: 0.25rem 0 1.2rem 0;
    }

    .ui-card {
        background: var(--card-bg);
        border: 1px solid var(--border-soft);
        border-radius: 24px;
        padding: 1.35rem 1.75rem;
        box-shadow: 0 10px 28px rgba(27, 35, 41, 0.045);
        margin-bottom: 1rem;
        position: relative;
        overflow: hidden;
    }

    .hero-strip {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1.5rem;
        padding: 1.25rem 2rem;
    }

    .hero-left {
        display: flex;
        align-items: center;
        gap: 1.75rem;
        z-index: 2;
        flex-wrap: wrap;
    }

    .hero-label {
        font-family: 'Instrument Serif', Georgia, serif;
        font-style: italic;
        font-size: 1.05rem;
        color: var(--text-muted);
        margin-bottom: 0.05rem;
    }

    .hero-value {
        font-family: 'Instrument Serif', Georgia, serif;
        font-style: italic;
        font-size: 3.6rem;
        line-height: 0.95;
        color: var(--text-primary);
        letter-spacing: -0.02em;
    }

    .hero-meta {
        display: flex;
        flex-direction: column;
        gap: 0.45rem;
    }

    .pill {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        padding: 0.42rem 1.1rem;
        border-radius: 999px;
        font-family: 'Inter', sans-serif;
        font-size: 0.85rem;
        font-weight: 600;
        width: fit-content;
    }

    .pill-approve {
        background: linear-gradient(90deg, var(--lime-start) 0%, var(--lime-end) 100%);
        color: #1F2D19;
        box-shadow: 0 5px 14px rgba(212, 238, 100, 0.45);
    }

    .pill-decline {
        background: var(--danger-bg);
        color: var(--danger-text);
        border: 1px solid rgba(184, 66, 66, 0.16);
    }

    .hero-chips {
        display: flex;
        gap: 1.35rem;
        z-index: 2;
        flex-wrap: wrap;
    }

    .chip { text-align: right; }

    .chip-label {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: var(--text-muted);
    }

    .chip-val {
        font-family: 'Instrument Serif', Georgia, serif;
        font-style: italic;
        font-size: 1.45rem;
        color: var(--text-primary);
        line-height: 1.1;
    }

    .hero-wave {
        position: absolute;
        right: -20px;
        bottom: -18px;
        width: 340px;
        height: 130px;
        pointer-events: none;
        z-index: 1;
        opacity: 0.55;
    }

    /* Soft light card styling (overrides Streamlit dark-mode container border) */
    div[data-testid="stVerticalBlockBorderWrapper"],
    div[data-testid="stVerticalBlockBorderWrapper"] > div {
        background: var(--card-bg) !important;
        border: none !important;
        border-radius: 24px !important;
        box-shadow: none !important;
    }

    div[data-testid="stVerticalBlockBorderWrapper"] {
        border: 1px solid var(--border-soft) !important;
        box-shadow: 0 10px 28px rgba(27, 35, 41, 0.045) !important;
        padding: 1.25rem 1.5rem !important;
    }

    /* Fix dark-mode black input bars completely */
    div[data-testid="stNumberInput"] label,
    div[data-testid="stNumberInput"] label p {
        font-family: 'Inter', sans-serif !important;
        font-size: 0.76rem !important;
        font-weight: 500 !important;
        color: #6C7680 !important;
        letter-spacing: 0.03em;
    }

    div[data-testid="stNumberInputContainer"],
    div[data-testid="stNumberInput"] div[data-baseweb="input"],
    div[data-testid="stNumberInput"] div[data-baseweb="base-input"] {
        background-color: #F3F6F9 !important;
        border: 1px solid #DDE4EA !important;
        border-radius: 12px !important;
        box-shadow: none !important;
        color: #1B2329 !important;
    }

    div[data-testid="stNumberInput"] div[data-baseweb="base-input"] {
        border: none !important;
    }

    div[data-testid="stNumberInput"] input {
        background-color: #F3F6F9 !important;
        color: #1B2329 !important;
        -webkit-text-fill-color: #1B2329 !important;
        caret-color: #1B2329 !important;
        font-family: 'Inter', sans-serif !important;
        font-weight: 600 !important;
        border: none !important;
        box-shadow: none !important;
    }

    div[data-testid="stNumberInput"] button {
        background-color: #F3F6F9 !important;
        border: none !important;
        border-left: 1px solid #DDE4EA !important;
        color: #1B2329 !important;
        fill: #1B2329 !important;
        border-radius: 0 !important;
        box-shadow: none !important;
    }

    div[data-testid="stNumberInput"] button svg {
        fill: #1B2329 !important;
        color: #1B2329 !important;
    }

    div[data-testid="stNumberInput"] button:last-child {
        border-top-right-radius: 12px !important;
        border-bottom-right-radius: 12px !important;
    }

    div[data-testid="stNumberInput"] button:hover {
        background-color: #E7EDF2 !important;
    }

    /* Center the SHAP plot at its natural size */
    div[data-testid="stImage"],
    div[data-testid="stPyplotChart"] {
        display: flex;
        justify-content: center;
    }

    .card-title {
        font-family: 'Instrument Serif', Georgia, serif;
        font-size: 1.65rem;
        font-weight: 400;
        color: var(--text-primary);
        margin: 0;
        line-height: 1.1;
    }

    .card-desc {
        font-size: 0.82rem;
        color: var(--text-muted);
        margin: 0.15rem 0 0.75rem 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Load model & data (unchanged) ---
model = joblib.load("model.joblib")
data = pd.read_csv("data/test_customers.csv")

# --- Header ---
st.markdown(
    """
    <div class="page-title">Credit Default Risk</div>
    <div class="page-subtitle">Predicts whether a credit card customer will default next month.</div>
    """,
    unsafe_allow_html=True,
)

# --- Compact single-row inputs bar ---
with st.container(border=True):
    col1, col2, col3, col4 = st.columns(4, gap="medium")
    with col1:
        i = st.number_input("Customer number", 0, len(data) - 1, 0)
    row = data.iloc[[i]].copy()

    with col2:
        row["LIMIT_BAL"] = st.number_input(
            "LIMIT_BAL",
            value=int(row["LIMIT_BAL"].iloc[0]),
            min_value=1,
            key=f"LIMIT_BAL_{i}",
        )
    with col3:
        row["BILL_AMT1"] = st.number_input(
            "BILL_AMT1",
            value=int(row["BILL_AMT1"].iloc[0]),
            min_value=None,
            key=f"BILL_AMT1_{i}",
        )
    with col4:
        row["PAY_0"] = st.number_input(
            "PAY_0",
            value=int(row["PAY_0"].iloc[0]),
            min_value=None,
            key=f"PAY_0_{i}",
        )

# --- Prediction & features (unchanged) ---
X = add_features(row)
risk = model.predict_proba(X)[0, 1]
is_approve = risk < CUTOFF
decision_text = "Approve" if is_approve else "Decline"

util = float(X["utilisation"].iloc[0])
pay_ratio = float(X["pay_ratio"].iloc[0])
max_delay = int(X["max_delay"].iloc[0])
months_late = int(X["months_late"].iloc[0])

pill_class = "pill-approve" if is_approve else "pill-decline"
pill_icon = "✓" if is_approve else "✕"
wave_top = "#CDE6A6" if is_approve else "#E6C7C7"
wave_mid = "#98B48E" if is_approve else "#B08989"

# --- Compact Horizontal Hero Banner ---
st.markdown(
    f"""
    <div class="ui-card hero-strip">
        <div class="hero-left">
            <div>
                <div class="hero-label">Default risk</div>
                <div class="hero-value">{risk:.0%}</div>
            </div>
            <div class="hero-meta">
                <span class="pill {pill_class}">{pill_icon}&nbsp; Decision: {decision_text}</span>
                <span style="font-size:0.78rem; color:#6C7680;">
                    Customer #{i} &nbsp;·&nbsp; Cutoff {CUTOFF:.0%}
                </span>
            </div>
        </div>
        <div class="hero-chips">
            <div class="chip">
                <div class="chip-label">Utilisation</div>
                <div class="chip-val">{util:.0%}</div>
            </div>
            <div class="chip">
                <div class="chip-label">Pay Ratio</div>
                <div class="chip-val">{pay_ratio:.0%}</div>
            </div>
            <div class="chip">
                <div class="chip-label">Max Delay</div>
                <div class="chip-val">{max_delay} mo</div>
            </div>
            <div class="chip">
                <div class="chip-label">Months Late</div>
                <div class="chip-val">{months_late}/6</div>
            </div>
        </div>
        <svg class="hero-wave" viewBox="0 0 360 130" preserveAspectRatio="none" xmlns="http://www.w3.org/2000/svg">
            <defs>
                <linearGradient id="moundSoft" x1="0%" y1="0%" x2="0%" y2="100%">
                    <stop offset="0%" stop-color="{wave_top}" stop-opacity="0.9"/>
                    <stop offset="65%" stop-color="{wave_mid}" stop-opacity="0.55"/>
                    <stop offset="100%" stop-color="#FFFFFF" stop-opacity="0"/>
                </linearGradient>
                <filter id="blurWave" x="-15%" y="-15%" width="130%" height="130%">
                    <feGaussianBlur stdDeviation="10"/>
                </filter>
            </defs>
            <path d="M 40 130 C 120 110, 175 18, 250 18 C 310 18, 335 80, 360 110 L 360 130 Z"
                  fill="url(#moundSoft)" filter="url(#blurWave)"/>
        </svg>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- SHAP Waterfall Graph (original size & proportions) ---
with st.container(border=True):
    st.markdown(
        '<div class="card-title">Why this prediction?</div>'
        '<div class="card-desc">SHAP waterfall breakdown showing each feature’s push toward or away from default.</div>',
        unsafe_allow_html=True,
    )

    plt.clf()
    shap.plots.waterfall(shap.TreeExplainer(model)(X)[0], show=False)
    fig = plt.gcf()
    fig.patch.set_facecolor("#FFFFFF")
    ax = plt.gca()
    ax.set_facecolor("#FFFFFF")
    st.pyplot(fig, use_container_width=False)
    plt.close(fig)