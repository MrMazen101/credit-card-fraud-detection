from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

SCORES_PATH = Path(__file__).resolve().parent / "results" / "test_scores.csv.gz"

st.set_page_config(page_title="Credit Card Fraud Detection", page_icon="💳", layout="wide")


@st.cache_data
def load_scores():
    return pd.read_csv(SCORES_PATH)


def outcome(scores, threshold):
    """Count what happens when every transaction at or above the threshold raises an alarm."""
    alarms = scores[scores["probability"] >= threshold]
    fraud = scores[scores["fraud"] == 1]
    caught = alarms[alarms["fraud"] == 1]
    return {
        "alarms": len(alarms),
        "false_alarms": len(alarms) - len(caught),
        "caught": len(caught),
        "fraud": len(fraud),
        "saved": caught["amount"].sum(),
        "lost": fraud["amount"].sum() - caught["amount"].sum(),
    }


scores = load_scores()
st.title("💳 Credit Card Fraud Detection")
st.write(f"Results on {len(scores):,} real transactions the model did not train on.")

threshold = st.slider("Raise an alarm when the fraud probability is at least", 0.05, 0.95, 0.5, 0.05)
result = outcome(scores, threshold)
cells = st.columns(4)
cells[0].metric("Fraud caught", f"{result['caught']} of {result['fraud']}")
cells[1].metric("False alarms", f"{result['false_alarms']:,}")
cells[2].metric("Fraud stopped", f"€{result['saved']:,.0f}")
cells[3].metric("Fraud missed", f"€{result['lost']:,.0f}")

steps = np.arange(0.05, 0.96, 0.05).round(2)
table = pd.DataFrame([outcome(scores, step) for step in steps], index=steps)
chart = table[["caught", "false_alarms"]].rename(columns={"caught": "Fraud caught", "false_alarms": "False alarms"})
st.line_chart(chart, x_label="Alarm threshold", y_label="Transactions", color=["#2563eb", "#f97316"], height=380)
st.caption("A low threshold catches more fraud but bothers more honest customers.")
