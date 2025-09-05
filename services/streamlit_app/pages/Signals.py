import os, threading, time
from datetime import datetime
import streamlit as st, plotly.express as px, requests
from collections import deque

try:
    from streamlit_app import MSGS, SCORES, MSGS_LOCK, SCORES_LOCK  # type: ignore
except Exception:
    MSGS, SCORES = deque(maxlen=2000), deque(maxlen=2000)
    MSGS_LOCK = SCORES_LOCK = threading.Lock()

st.set_page_config(page_title="Signals", layout="wide")
st.title("Live Signals")

with MSGS_LOCK:
    devices = sorted({m.get("device_id") for m in MSGS if m.get("device_id")})
device = st.selectbox("Device", devices or ["(none)"])
feature = st.selectbox("Feature", ["t","p"])  

limit = st.slider("Points", 50, 1000, 400)
with MSGS_LOCK:
    data = [m for m in MSGS if (not device or m.get("device_id") == device)][-limit:]

if data:
    xs = [m.get("ts") for m in data]
    ys = [m.get("features",{}).get(feature) for m in data]
    fig = px.line(x=xs, y=ys, labels={"x":"ts","y":feature})
    # Overlay anomalies for this device
    try:
        backend_url = os.getenv("BACKEND_URL", "http://localhost:8000")
        alerts = requests.get(f"{backend_url}/alerts?limit=400", timeout=3).json()
        device_alerts = [a for a in alerts if a.get("device_id") == device and a.get("is_anom")]
        if device_alerts:
            ax = []
            ay = []
            for a in device_alerts:
                feats = a.get("features") or {}
                val = feats.get(feature)
                if val is not None:
                    ax.append(a.get("ts"))
                    ay.append(val)
            if ax:
                fig.add_scatter(x=ax, y=ay, mode="markers", name="Anomalies", marker=dict(color="red", size=8))
    except Exception:
        pass
    st.plotly_chart(fig, use_container_width=True)

with SCORES_LOCK:
    sdata = [s for s in SCORES][-limit:]
if sdata:
    fig2 = px.line(x=[s['ts'] for s in sdata], y=[s['score'] for s in sdata], labels={"x":"ts","y":"score"})
    st.plotly_chart(fig2, use_container_width=True)

st.caption("Data sourced from MQTT and backend score stream.")

# Adaptive auto-refresh based on arrival rate
with MSGS_LOCK:
    snapshot = list(MSGS)[-40:]
msg_total = len(MSGS)
if "_sig_prev" not in st.session_state:
    st.session_state._sig_prev = msg_total
if "_sig_last" not in st.session_state:
    st.session_state._sig_last = time.time()
median_gap = 1.5
if len(snapshot) > 5:
    from statistics import median
    ts_list = []
    for m in snapshot:
        ts = m.get("ts")
        if isinstance(ts, str):
            try:
                dt = datetime.fromisoformat(ts.replace("Z","+00:00"))
                ts_list.append(dt.timestamp())
            except Exception:
                pass
    ts_list = sorted(ts_list)
    gaps = [b-a for a,b in zip(ts_list, ts_list[1:]) if b>a]
    if gaps:
        median_gap = max(0.2, min(5.0, median(gaps)))
if msg_total > st.session_state._sig_prev and time.time() - st.session_state._sig_last > 0.15:
    st.session_state._sig_prev = msg_total
    st.session_state._sig_last = time.time()
    st.rerun()
elif time.time() - st.session_state._sig_last > median_gap:
    st.session_state._sig_last = time.time()
    st.rerun()
