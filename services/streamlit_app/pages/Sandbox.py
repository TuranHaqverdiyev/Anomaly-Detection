import json, os, io, streamlit as st, plotly.express as px
import numpy as np
import pandas as pd

st.set_page_config(page_title="Sandbox", layout="wide")
st.title("Sandbox")

col_left, col_right = st.columns([1,3])

with col_left:
    st.subheader("Model settings")
    model = st.selectbox("Model", ["EMA", "ZScoreLocal"], index=0)
    uploaded = st.file_uploader("Input file (JSON)", type=["json"], help="List of {ts,value} or {timestamp,value}")
    set_threshold = st.number_input("set_threshold", value=3.5, step=0.1)
    set_window = st.number_input("set_window", value=50, min_value=5, step=5)
    submit = st.button("Submit")

with col_right:
    st.subheader("Result")
    if submit and uploaded:
        try:
            raw = json.loads(uploaded.read().decode("utf-8"))
            if isinstance(raw, dict):
                # maybe wrapped
                raw = raw.get("data") or raw.get("values") or []
            # Normalize into DataFrame
            records = []
            for r in raw:
                if isinstance(r, dict):
                    ts = r.get("ts") or r.get("timestamp")
                    v = r.get("value")
                    if ts is not None and v is not None:
                        records.append((ts, float(v)))
            if not records:
                st.warning("No usable records found.")
            else:
                df = pd.DataFrame(records, columns=["ts","value"])
                if model == "EMA":
                    alpha = 2 / (set_window + 1)
                    ema = df["value"].ewm(alpha=alpha).mean()
                    resid = (df["value"] - ema).abs().ewm(alpha=alpha).mean()
                    upper = ema + set_threshold * resid
                    lower = ema - set_threshold * resid
                    is_anom = (df["value"] > upper) | (df["value"] < lower)
                else:  # ZScoreLocal
                    roll = df["value"].rolling(int(set_window), min_periods=5)
                    mu = roll.mean()
                    sigma = roll.std().fillna(0) + 1e-9
                    z = (df["value"] - mu).abs() / sigma
                    upper = mu + set_threshold * sigma
                    lower = mu - set_threshold * sigma
                    is_anom = z >= set_threshold
                fig = px.line(df, x="ts", y="value", labels={"value":"Value"})
                fig.add_scatter(x=df["ts"], y=upper, mode="lines", name="Upper bound")
                fig.add_scatter(x=df["ts"], y=lower, mode="lines", name="Lower bound")
                if is_anom.any():
                    fig.add_scatter(x=df["ts"][is_anom], y=df["value"][is_anom], mode="markers", name="Anomaly", marker=dict(color="red", size=6))
                st.plotly_chart(fig, use_container_width=True, height=600)
        except Exception as e:
            st.error(str(e))
    else:
        st.caption("Upload a JSON file and click Submit to analyze.")

st.caption("EMA bounds: ema ± threshold * EMA(|residual|). ZScore bounds: rolling mean ± threshold*std.")
