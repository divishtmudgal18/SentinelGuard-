import os
from datetime import datetime, timezone

import altair as alt
import pandas as pd
import requests
import streamlit as st

from sentinel.features import MERCHANTS, TYPES

API_URL = os.getenv("SENTINEL_API_URL", "http://127.0.0.1:8000").rstrip("/")
DEMO = {
    "Routine payment": {"amount": 820.0, "device_risk": 0.11, "ip_risk": 0.08, "transaction_type": "card",
                        "merchant_category": "grocery", "country": "IN"},
    "High-risk transfer": {"amount": 24000.0, "device_risk": 0.92, "ip_risk": 0.89, "transaction_type": "transfer",
                           "merchant_category": "digital", "country": "GB"},
}


def api(method, path, **kwargs):
    response = requests.request(method, f"{API_URL}{path}", timeout=8, **kwargs)
    response.raise_for_status()
    return response.json()


def percent(value):
    return f"{value:.1%}" if value is not None else "—"


def show_score(result):
    review = result["decision"] == "review"
    (st.warning if review else st.success)("Send to manual review" if review else "Clear transaction")
    cols = st.columns(3)
    cols[0].metric("Estimated fraud risk", percent(result["risk_score"]))
    cols[1].metric("Review threshold", percent(result["threshold"]))
    cols[2].metric("Inference time", f'{result["inference_ms"]:.1f} ms')
    explanation = result["explanation"]
    if explanation:
        data = pd.DataFrame(explanation["features"])
        data["Feature"] = data["feature"].str.replace("_", " ").str.title()
        data["Direction"] = data["contribution"].map(lambda value: "Raises risk" if value >= 0 else "Lowers risk")
        st.altair_chart(
            alt.Chart(data).mark_bar(cornerRadiusEnd=3).encode(
                x=alt.X("contribution:Q", title="Contribution to raw log odds"),
                y=alt.Y("Feature:N", sort=data["Feature"].tolist(), title=None),
                color=alt.Color("Direction:N", scale=alt.Scale(
                    domain=["Raises risk", "Lowers risk"], range=["#e6a753", "#50cdbb"],
                ), legend=None),
                tooltip=["Feature:N", "Direction:N", alt.Tooltip("contribution:Q", format=".3f")],
            ).properties(height=240),
            width="stretch",
        )
        st.caption("Tree SHAP shows how each field moved the raw model score away from its baseline.")
    st.caption(f'Scoring ID  {result["scoring_id"]}')


def score_page():
    left, right = st.columns([1, 1.08], gap="large")
    with left:
        st.subheader("Transaction")
        preset = st.radio("Example", list(DEMO), horizontal=True)
        values = DEMO[preset]
        with st.form(f"transaction-{preset}", border=True):
            amount = st.number_input("Amount (INR)", min_value=0.01, max_value=10_000_000.0, value=values["amount"])
            type_col, merchant_col = st.columns(2)
            kind = type_col.selectbox("Transaction type", TYPES, TYPES.index(values["transaction_type"]))
            merchant = merchant_col.selectbox("Merchant category", MERCHANTS, MERCHANTS.index(values["merchant_category"]))
            country = st.text_input("Country code", values["country"], max_chars=2)
            device = st.slider("Device risk", 0.0, 1.0, values["device_risk"], 0.01)
            ip = st.slider("IP risk", 0.0, 1.0, values["ip_risk"], 0.01)
            submitted = st.form_submit_button("Score transaction", type="primary", width="stretch")
        if submitted:
            payload = {
                "amount": amount, "timestamp": datetime.now(timezone.utc).isoformat(), "transaction_type": kind,
                "merchant_category": merchant, "country": country.upper().strip(), "device_risk": device, "ip_risk": ip,
            }
            st.session_state["last_score"] = None
            try:
                st.session_state["last_score"] = api("POST", "/score", json=payload)
            except requests.HTTPError as error:
                if error.response.status_code == 422:
                    st.error("Enter a two-letter country code and valid transaction values.")
                else:
                    st.error(f"Scoring returned HTTP {error.response.status_code}.")
    with right:
        st.subheader("Risk assessment")
        result = st.session_state.get("last_score")
        if result:
            show_score(result)
        else:
            with st.container(border=True):
                st.info("Score a transaction to see its decision and the factors behind it.")


def monitor_page():
    st.subheader("Review queue")
    st.button("Refresh monitoring data")
    data = api("GET", "/monitor")
    if data["recent_alerts"]:
        alert_rows = [
            {"Scoring ID": row["scoring_id"], "Scored at (UTC)": row["scored_at"],
             "Fraud risk": percent(row["risk_score"]), "Outcome": {True: "Fraud", False: "Legitimate", None: "Pending"}[row["confirmed_fraud"]]}
            for row in data["recent_alerts"]
        ]
        st.dataframe(pd.DataFrame(alert_rows), hide_index=True, width="stretch")
    else:
        st.info("Transactions sent to manual review appear here.")
    last_score = st.session_state.get("last_score") or {}
    with st.form("outcomes"):
        scoring_id = st.text_input("Scoring ID", last_score.get("scoring_id", ""))
        outcome = st.selectbox("Confirmed outcome", ["Legitimate", "Fraud"])
        if st.form_submit_button("Save outcome", disabled=not (last_score or data["window_size"])):
            try:
                api("PUT", f"/outcomes/{scoring_id.strip()}", json={"is_fraud": outcome == "Fraud"})
            except requests.HTTPError as error:
                st.error(f"Outcome could not be saved (HTTP {error.response.status_code}).")
            else:
                st.session_state["outcome_saved"] = True
                st.rerun()
    if st.session_state.pop("outcome_saved", False):
        st.success("Outcome saved.")
    st.subheader("Live model monitoring")
    a, b, c = st.columns(3)
    count = data["labeled_fraud"] + data["labeled_legitimate"]
    a.metric("Labeled transactions", f"{count} / {data['window_size']}")
    b.metric("Observed fraud recall", percent(data["recall"]))
    c.metric("Observed false-positive rate", percent(data["false_positive_rate"]))
    st.caption("Live performance uses submitted outcomes and can be biased if only alerts receive labels.")
    if not data["drift_psi"]:
        st.info(f"Feature drift is calculated after {data['minimum_drift_sample']} scores.")
    else:
        if data["drift_alerts"]:
            fields = ", ".join(name.replace("_", " ") for name in data["drift_alerts"])
            st.warning(f"Feature drift alert for {fields}")
        st.dataframe(
            pd.DataFrame([{"Feature": name.replace("_", " ").title(), "PSI": round(value, 3)}
                          for name, value in data["drift_psi"].items()]),
            hide_index=True, width="stretch",
        )


def evaluation_page():
    report = api("GET", "/evaluation")
    test = report["test"]
    st.subheader("Held-out evaluation")
    st.caption(f"{report['source'].capitalize()} · {test['rows']:,} test rows · {test['fraud_count']} fraud cases")
    a, b, c = st.columns(3)
    a.metric("Fraud recall", percent(test["recall"]), help="Brief target above 80%")
    b.metric("False-positive rate", percent(test["false_positive_rate"]), help="Brief target below 5%")
    c.metric("Average precision", f'{test["average_precision"]:.3f}')
    rows = []
    for name, model in {"Calibrated XGBoost": test, **report["baselines"]}.items():
        rows.append({"Model": name, "Recall": percent(model["recall"]), "False positives": percent(model["false_positive_rate"]),
                     "Precision": percent(model["precision"]), "Average precision": round(model["average_precision"], 3)})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    cm = test["confusion_matrix"]
    st.write(f"{cm['tp']} fraud cases caught, {cm['fn']} missed, and {cm['fp']} legitimate transactions flagged.")
    st.caption("Chronological held-out evaluation. Synthetic results depend on the assumptions used to generate the data.")


st.set_page_config(page_title="SentinelGuard", page_icon="🛡️", layout="wide")
st.markdown("""
<style>
.block-container { max-width: 1200px; padding-top: 2.5rem; }
.sg-brand { border-bottom: 1px solid #2a3a4b; margin-bottom: 1.4rem; padding: 0 0 1.15rem; }
.sg-name { font-size: clamp(2rem, 5vw, 3.1rem); font-weight: 760; letter-spacing: -.06em; line-height: 1.12; }
.sg-mark { color: #63dbc0; margin-right: .3em; font-size: .75em; }
.sg-sub { color: #b3c1d0; margin: .35rem 0 0; }
[data-testid="stMetric"] { border: 1px solid #2a3a4b; border-radius: .75rem; padding: .8rem; }
</style>
<div class="sg-brand">
  <div class="sg-name"><span class="sg-mark" aria-hidden="true">◈</span>SentinelGuard</div>
  <p class="sg-sub">Transaction fraud review and model monitoring</p>
</div>
""", unsafe_allow_html=True)
page = st.radio("Workspace", ("Score transaction", "Review & monitoring", "Model evaluation"), horizontal=True, label_visibility="collapsed")
page_renderers = {"Score transaction": score_page, "Review & monitoring": monitor_page, "Model evaluation": evaluation_page}
try:
    page_renderers[page]()
except requests.RequestException:
    st.error("The scoring API is unavailable. Start the API service and refresh this page.")
