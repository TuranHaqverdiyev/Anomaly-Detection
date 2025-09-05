import json, time, threading, os
from datetime import datetime
from collections import deque
import streamlit as st
import plotly.express as px
import requests

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

# Reuse global buffers from main app (import side effects)
try:
    from streamlit_app import MSGS, SCORES, MSGS_LOCK, SCORES_LOCK  # type: ignore
except Exception:
    # Fallback local buffers if direct run
    MSGS, SCORES = deque(maxlen=1000), deque(maxlen=1000)
    MSGS_LOCK = SCORES_LOCK = threading.Lock()

st.set_page_config(page_title="Anomaly Detection - Home", layout="wide")
st.title("Overview")

# --- Control panel + main area layout ---
outer_left, outer_right = st.columns([1.1, 4.0])
with outer_left:
    st.markdown("### Data generator")
    st.caption("Local synthetic helper (UI placeholder – real generator runs as a service).")
    if "chart_refresh_ms" not in st.session_state:
        st.session_state.chart_refresh_ms = 1500
    freq_ms = st.number_input("Data frequency (ms)", 200, 5000, int(st.session_state.chart_refresh_ms), step=100,
                              help="Controls chart auto-refresh interval")
    outlier_pct = st.slider("Outlier frequency %", 0, 50, 5, help="Chance synthetic add is anomaly")
    period = st.number_input("Period", 10, 5000, 240, step=10, help="Cycles for synthetic sine baseline")
    duration = st.number_input("Duration (points)", 10, 2000, 200, step=10)
    add_btn = st.button("Add data +", use_container_width=True)
    if add_btn:
        # Generate one synthetic point appended to global buffer
        import math, random, time as _t
        ts = datetime.utcnow().isoformat() + "Z"
        idx = int(_t.time()*1000) // max(1,int(freq_ms))
        base = 10 + 2*math.sin(idx / max(1, period) * 2*math.pi)
        val = base
        is_out = random.random()*100 < outlier_pct
        if is_out:
            val += random.choice([6,-6]) * random.random()
        msg = {"ts": ts, "device_id": "synthetic-1", "features": {"t": float(val)}, "score": 0.0}
        with MSGS_LOCK:
            MSGS.append(msg)
        st.success("Synthetic point added" + (" (outlier)" if is_out else ""))
    # Persist refresh interval choice
    if freq_ms != st.session_state.chart_refresh_ms:
        st.session_state.chart_refresh_ms = freq_ms
    st.markdown("---")
    st.markdown("### Detector config")
    # (Config form inserted later moves here logically)

with outer_right:
    col_status = st.container()
    col_kpis = st.container()
    col_charts = st.container()
    col_tables = st.container()

def fetch_json(path, timeout=3, default=None):
    try:
        r = requests.get(f"{BACKEND_URL}{path}", timeout=timeout)
        return r.json()
    except Exception:
        return default

with st.spinner("Loading stats..."):
    stats = fetch_json("/stats", default={})
    config = fetch_json("/config", default={})
    alerts = fetch_json("/alerts?limit=50", default=[]) or []

# Status badges
def badge(ok: bool, label: str):
    color = "#2e7d32" if ok else "#c62828"
    st.markdown(f"<span style='background:{color};padding:4px 10px;border-radius:12px;font-size:0.8rem'>{label}</span>", unsafe_allow_html=True)

cols = st.columns(5)
with cols[0]:
    badge(bool(config), "Backend")
with cols[1]:
    badge("active_devices_count" in stats, f"Devices: {stats.get('active_devices_count','–')}")
with cols[2]:
    badge(True, "Streamlit")
with cols[3]:
    badge(stats.get("influx_write_success_rate") is not None, "Influx")
with cols[4]:
    badge(True, "MQTT")

# KPIs
k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    with MSGS_LOCK:
        st.metric("Messages (buffer)", len(MSGS))
with k2:
    st.metric("Anomalies (1h)", stats.get("anomalies_last_1h", 0))
with k3:
    st.metric("Anomalies (24h)", stats.get("anomalies_last_24h", 0))
with k4:
    st.metric("Active devices", stats.get("active_devices_count", 0))
with k5:
    sr = stats.get("influx_write_success_rate")
    st.metric("Influx success %", f"{sr*100:.1f}%" if sr is not None else "–")

# Charts
c1, c2, c3 = st.columns([2,2,1])
with c1:
    st.caption("Feature t (recent)")
    with MSGS_LOCK:
        msgs = list(MSGS)[-300:]
    if msgs:
        xs = [m.get("ts") for m in msgs]
        ys = [m.get("features",{}).get("t") for m in msgs]
        fig = px.line(x=xs, y=ys, labels={"x":"ts","y":"t"})
        st.plotly_chart(fig, use_container_width=True, height=260)
with c2:
    st.caption("Scores (recent)")
    with SCORES_LOCK:
        sc = list(SCORES)[-300:]
    if sc:
        fig2 = px.line(x=[s['ts'] for s in sc], y=[s['score'] for s in sc], labels={"x":"ts","y":"score"})
        # threshold line if config present
        if config and config.get("method","" ).startswith("zscore"):
            import numpy as np
            thr = config.get("thresh", 0)
            fig2.add_hline(y=thr, line_dash="dot", line_color="red")
        st.plotly_chart(fig2, use_container_width=True, height=260)
with c3:
    st.caption("Anomaly buckets (10m)")
    if alerts:
        from collections import Counter
        bucket = lambda ts: ts[:15]  # rough (YYYY-MM-DDTHH:MM)
        ctr = Counter(bucket(a.get("ts","")) for a in alerts if a.get("is_anom"))
        bxs = list(sorted(ctr.keys()))[-12:]
        fig3 = px.bar(x=bxs, y=[ctr[k] for k in bxs], labels={"x":"bucket","y":"count"})
        st.plotly_chart(fig3, use_container_width=True, height=260)

st.subheader("Recent anomalies")
if alerts:
    anoms = [a for a in alerts if a.get("is_anom")][-10:]
    if anoms:
        st.dataframe(anoms)
    else:
        st.caption("No anomalies yet.")
else:
    st.caption("No alert data available.")

with outer_left:
    with st.form("cfg_form"):
        method = str(config.get("method") if config and config.get("method") else "zscore")
        methods = ["zscore","river_hst","ema","iforest","ocsvm"]
        try:
            sel_index = methods.index(method)
        except ValueError:
            sel_index = 0
        new_method = st.selectbox("Method", methods, index=sel_index)
        # Conditional parameters
        colw, colth, colot = st.columns(3)
        with colw:
            show_window = new_method in ("zscore","ema")
            window_default = int(config.get("window",200)) if config else 200
            window = st.number_input("Window", value=window_default, min_value=5, step=5, help="Sliding window size (zscore / ema)" ) if show_window else None
        with colth:
            show_thresh = new_method in ("zscore","ema","iforest","ocsvm")
            thresh_default = float(config.get("thresh",3.0)) if config else 3.0
            thresh = st.number_input("Threshold", value=thresh_default, step=0.1, help="Score threshold for anomaly flag") if show_thresh else None
        with colot:
            online_training_enabled = bool(config.get("online_training_enabled")) if config else True
            new_online_training = st.toggle("Online train", value=online_training_enabled, help="Enable incremental updates (river_hst only)")
        submitted = st.form_submit_button("Apply")
        if submitted:
            payload = {"new_method": new_method, "online_training": new_online_training}
            if window is not None:
                payload["new_window"] = window
            if thresh is not None:
                payload["new_thresh"] = thresh
            try:
                r = requests.post(f"{BACKEND_URL}/config/update", json=payload, timeout=8)
                st.success(r.json())
            except Exception as e:
                st.error(str(e))

with outer_right:
    st.subheader("Live multi-sensor view")
    with MSGS_LOCK:
        latest = list(MSGS)[-800:]
    devices = sorted({m.get("device_id") for m in latest if m.get("device_id")})
    # Build anomaly map by device
    anomaly_by_device = {}
    if alerts:
        for a in alerts:
            if not a.get("is_anom"):
                continue
            anomaly_by_device.setdefault(a.get("device_id"), []).append(a)
    if not devices:
        st.caption("No device data yet.")
    else:
        cols_per_row = 3 if len(devices) >= 3 else len(devices)
        rows = [devices[i:i+cols_per_row] for i in range(0, len(devices), cols_per_row)]
        # Threshold for severity (if available)
        global_thresh = (config or {}).get("thresh")
        for row in rows:
            cols = st.columns(len(row))
            for c, dev in zip(cols, row):
                with c:
                    dev_msgs = [m for m in latest if m.get("device_id") == dev][-250:]
                    if not dev_msgs:
                        st.caption(f"{dev}: no data")
                        continue
                    feat_keys = sorted({k for m in dev_msgs for k in (m.get("features") or {}).keys()})
                    import plotly.graph_objects as go
                    figm = go.Figure()
                    xs = [m.get("ts") for m in dev_msgs]
                    for fk in feat_keys[:4]:
                        ys = [(m.get("features") or {}).get(fk) for m in dev_msgs]
                        figm.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name=fk))
                    # Overlay anomalies if any
                    dev_anoms = anomaly_by_device.get(dev, [])
                    if dev_anoms:
                        ax = [a.get("ts") for a in dev_anoms]
                        ay = []
                        sev_major_x, sev_major_y, sev_minor_x, sev_minor_y = [], [], [], []
                        for a in dev_anoms:
                            feats = a.get("features") or {}
                            val = None
                            # choose first feature key for location (e.g., 't')
                            if feat_keys:
                                val = feats.get(feat_keys[0])
                            if val is None:
                                continue
                            score = a.get("score", 0.0)
                            if global_thresh:
                                if score >= 1.5 * float(global_thresh):
                                    sev_major_x.append(a.get("ts")); sev_major_y.append(val)
                                else:
                                    sev_minor_x.append(a.get("ts")); sev_minor_y.append(val)
                            else:
                                sev_major_x.append(a.get("ts")); sev_major_y.append(val)
                        if sev_minor_x:
                            figm.add_trace(go.Scatter(x=sev_minor_x, y=sev_minor_y, mode="markers", name="Anom (mod)", marker=dict(color="yellow", size=7, line=dict(color="#444", width=0.5))))
                        if sev_major_x:
                            figm.add_trace(go.Scatter(x=sev_major_x, y=sev_major_y, mode="markers", name="Anom (sev)", marker=dict(color="red", size=8)))
                    figm.update_layout(margin=dict(l=10,r=10,t=30,b=10), height=240, title=dev, legend=dict(orientation="h", y=1.02, x=0))
                    st.plotly_chart(figm, use_container_width=True)

st.caption("Go to Signals page for per-device drill-down; Sandbox for offline experimentation.")

# Adaptive auto-update: estimate median inter-arrival time and adjust refresh interval
with MSGS_LOCK:
    msg_snapshot = list(MSGS)[-30:]
msg_count = len(MSGS)
if "prev_msg_count" not in st.session_state:
    st.session_state.prev_msg_count = msg_count
if "last_refresh" not in st.session_state:
    st.session_state.last_refresh = time.time()
auto_update = True  # could expose as toggle if needed

median_interval = 1.5  # default seconds
if len(msg_snapshot) > 5:
    from statistics import median
    times = []
    for m in msg_snapshot:
        ts = m.get("ts")
        if isinstance(ts, str):
            try:
                dt = datetime.fromisoformat(ts.replace("Z","+00:00"))
                times.append(dt.timestamp())
            except Exception:
                pass
    times = sorted(times)
    if len(times) > 5:
        gaps = [t2 - t1 for t1, t2 in zip(times, times[1:]) if t2 > t1]
        if gaps:
            median_interval = max(0.2, min(5.0, median(gaps)))

# If message rate high, shorten; else lengthen a bit
adaptive_interval = median_interval

# Force immediate rerun if new messages arrived since last render and last rerun > small debounce
if auto_update and msg_count > st.session_state.prev_msg_count:
    st.session_state.prev_msg_count = msg_count
    if time.time() - st.session_state.last_refresh > 0.15:  # debounce
        st.session_state.last_refresh = time.time()
        st.rerun()
else:
    # Periodic poll using adaptive interval
    if auto_update and time.time() - st.session_state.last_refresh > adaptive_interval:
        st.session_state.last_refresh = time.time()
        st.rerun()
