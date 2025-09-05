import os
import json
import logging
import threading
from datetime import datetime, timedelta
from typing import Dict, Any, List

try:
    import orjson  # type: ignore
except Exception:  # pragma: no cover
    orjson = None  # type: ignore
from fastapi import FastAPI, Request, Body, HTTPException, UploadFile, File, Form
from fastapi.responses import JSONResponse
import paho.mqtt.client as mqtt

from detector import (
    RollingZScoreDetector,
    RiverHalfSpaceTreesDetector,
    CustomModelDetector,
    EMADetector,
    SKLearnIsolationForestDetector,
    SKLearnOneClassSVMDetector,
)
import joblib
from datetime import timezone
from pathlib import Path

INFLUX_URL = os.getenv("INFLUX_URL")
INFLUX_TOKEN = os.getenv("INFLUX_TOKEN")
INFLUX_ORG = os.getenv("INFLUX_ORG")
INFLUX_BUCKET = os.getenv("INFLUX_BUCKET")
influx_client = None
write_api = None
query_api = None
if INFLUX_URL and INFLUX_TOKEN and INFLUX_ORG and INFLUX_BUCKET:
    try:
        from influxdb_client import InfluxDBClient, Point  # type: ignore
        influx_client = InfluxDBClient(url=INFLUX_URL, token=INFLUX_TOKEN, org=INFLUX_ORG)
        write_api = influx_client.write_api()
        query_api = influx_client.query_api()
    except Exception:
        influx_client = None
        write_api = None
        query_api = None

from common.email_alert import send_email_alert

MQTT_HOST = os.getenv("MQTT_HOST", "localhost")
MQTT_PORT = int(os.getenv("MQTT_PORT", "1883"))
MQTT_USERNAME = os.getenv("MQTT_USERNAME")
MQTT_PASSWORD = os.getenv("MQTT_PASSWORD")
TOPIC = os.getenv("MQTT_TOPIC", "sensors/+/telemetry")

method = os.getenv("DETECTOR_METHOD", "zscore")
window = int(os.getenv("DETECTOR_WINDOW", "200"))
thresh = float(os.getenv("DETECTOR_THRESH", "3.0"))
online_training_enabled = os.getenv("ONLINE_TRAINING", "true").lower() == "true"

if method == "river_hst":
    try:
        DETECTOR = RiverHalfSpaceTreesDetector()
        dynamic_threshold = True
    except Exception:
        DETECTOR = RollingZScoreDetector(window=window, thresh=thresh)
        dynamic_threshold = False
elif method == "ema":
    DETECTOR = EMADetector(alpha=2/(window+1), thresh=thresh)
    dynamic_threshold = False
elif method == "iforest":
    DETECTOR = SKLearnIsolationForestDetector(threshold=thresh)
    dynamic_threshold = False
elif method == "ocsvm":
    DETECTOR = SKLearnOneClassSVMDetector(threshold=thresh)
    dynamic_threshold = False
else:
    DETECTOR = RollingZScoreDetector(window=window, thresh=thresh)
    dynamic_threshold = False

recent_scores = []
recent_scores_max = 500
alerts = []
# Online training tracking
last_update_time: datetime | None = None
update_count = 0
total_messages = 0
total_anomalies = 0
influx_writes_ok = 0
influx_writes_fail = 0
backend_start_time = datetime.now(timezone.utc)
device_last_ts: Dict[str, datetime] = {}

# Email recipients management (simple in-memory + file persistence)
NOTIFY_DIR = Path(os.getenv("NOTIFY_DIR", "/app/notify"))
NOTIFY_DIR.mkdir(parents=True, exist_ok=True)
EMAILS_FILE = NOTIFY_DIR / "emails.json"
if EMAILS_FILE.exists():
    try:
        email_recipients: List[str] = json.loads(EMAILS_FILE.read_text())
    except Exception:
        email_recipients = []
else:
    email_recipients = []

# Batch alert state: only send an email if >2 anomalies within 1 hour window
anom_window: List[datetime] = []
ANOM_THRESHOLD = 3  # strictly more than 2
ANOM_WINDOW_SECONDS = 3600

# Simple in-memory model registry
MODEL_DIR = Path(os.getenv("MODEL_DIR", "/app/models"))
MODEL_DIR.mkdir(parents=True, exist_ok=True)
model_registry: Dict[str, Dict[str, Any]] = {}
active_model_name: str | None = None

app = FastAPI()

# Basic logging config
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")
log = logging.getLogger("backend")


def on_connect(client, userdata, flags, reason_code, properties=None):
    try:
        client.subscribe(TOPIC, qos=1)
        log.info("Subscribed to MQTT topic '%s'", TOPIC)
    except Exception as e:
        log.exception("Failed to subscribe to %s: %s", TOPIC, e)


def on_message(client, userdata, msg):
    global last_update_time, update_count, total_messages, total_anomalies, influx_writes_ok, influx_writes_fail
    try:
        if orjson is not None:
            payload = orjson.loads(msg.payload)
        else:
            raise ValueError("orjson not available")
    except Exception:
        try:
            payload = json.loads(msg.payload)
        except Exception as e:
            log.warning("Invalid JSON payload on %s: %s", msg.topic, e)
            return
    ts = payload.get("ts") or datetime.utcnow().isoformat()
    device_id = payload.get("device_id", "unknown")
    device_last_ts[device_id] = datetime.now(timezone.utc)
    features_raw = payload.get("features") or {
        k: v for k, v in payload.items() if isinstance(v, (int, float))
    }
    # Coerce to floats
    features = {str(k): float(v) for k, v in features_raw.items() if isinstance(v, (int, float))}
    score, is_anom = DETECTOR.score(features)

    # Track online training updates for streaming models
    if online_training_enabled and isinstance(DETECTOR, RiverHalfSpaceTreesDetector):
        if online_training_enabled:
            update_count += 1
            last_update_time = datetime.now(timezone.utc)

    # keep rolling list of scores
    recent_scores.append(score)
    if len(recent_scores) > recent_scores_max:
        recent_scores.pop(0)

    if dynamic_threshold:
        # Example dynamic threshold: 99th percentile
        import numpy as np
        thr = float(np.percentile(recent_scores, 99)) if recent_scores else 0.0
        is_anom = score >= thr and len(recent_scores) > 50

    record = {
        "ts": ts,
        "device_id": device_id,
        "topic": msg.topic,
        "score": score,
        "is_anom": is_anom,
        "features": features,
    }

    # Write raw telemetry to InfluxDB
    if write_api is not None:
        try:
            from influxdb_client import Point  # type: ignore
            ts_dt = None
            try:
                tss = ts.replace("Z", "+00:00")
                ts_dt = datetime.fromisoformat(tss)
            except Exception:
                ts_dt = datetime.utcnow()
            p = Point("telemetry").tag("device_id", device_id)
            for fk, fv in features.items():
                try:
                    p = p.field(f"f_{fk}", float(fv))
                except Exception:
                    pass
            p = p.field("score", float(score)).time(ts_dt)
            write_api.write(bucket=INFLUX_BUCKET, org=INFLUX_ORG, record=p)
            influx_writes_ok += 1
        except Exception as e:
            influx_writes_fail += 1
            log.debug("Failed writing telemetry to InfluxDB: %s", e)
    if is_anom:
        alerts.append(record)
        total_anomalies += 1
        # Write anomaly record to InfluxDB as well
        if write_api is not None:
            try:
                from influxdb_client import Point  # type: ignore
                try:
                    ts_dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
                except Exception:
                    ts_dt = datetime.utcnow()
                p = Point("anomaly").tag("device_id", device_id).field("score", float(score)).time(ts_dt)
                # include feature fields
                for fk, fv in features.items():
                    try:
                        p = p.field(f"f_{fk}", float(fv))
                    except Exception:
                        pass
                write_api.write(bucket=INFLUX_BUCKET, org=INFLUX_ORG, record=p)
                influx_writes_ok += 1
            except Exception as e:
                influx_writes_fail += 1
                log.debug("Failed writing anomaly to InfluxDB: %s", e)

        # Batch notification rule: only send if >2 anomalies within 1 hour
        now_dt = datetime.now(timezone.utc)
        # maintain window
        anom_window.append(now_dt)
        cutoff = now_dt - timedelta(seconds=ANOM_WINDOW_SECONDS)
        while anom_window and anom_window[0] < cutoff:
            anom_window.pop(0)
        if len(anom_window) >= ANOM_THRESHOLD:
            # prepare summary and send then reset window
            start = anom_window[0]
            end = anom_window[-1]
            summary = {
                "count": len(anom_window),
                "start": start.isoformat(),
                "end": end.isoformat(),
                "last": record,
            }
            subj = f"Anomaly burst: {len(anom_window)} events between {start.strftime('%H:%M:%S')} and {end.strftime('%H:%M:%S')}"
            body = json.dumps(summary, indent=2)
            # Send to all registered emails, if any
            if email_recipients:
                for addr in email_recipients:
                    send_email_alert(subj, body, override_to=addr)
            else:
                send_email_alert(subj, body)
            anom_window.clear()

    # Republish scored message to scored topic for consumers (e.g., Streamlit)
    try:
        scored_payload = {
            "ts": ts,
            "device_id": device_id,
            "score": score,
            "is_anom": is_anom,
            "features": features,
        }
        scored_topic = f"sensors/{device_id}/scored"
        client.publish(scored_topic, json.dumps(scored_payload), qos=0)
    except Exception as e:
        log.debug("Failed to republish scored message: %s", e)
    finally:
        total_messages += 1



def mqtt_thread():
    # Use MQTT v5 protocol to align with latest client behavior
    client = mqtt.Client(protocol=mqtt.MQTTv5)
    if MQTT_USERNAME:
        client.username_pw_set(MQTT_USERNAME, MQTT_PASSWORD or "")
    client.on_connect = on_connect
    client.on_message = on_message
    try:
        client.connect(MQTT_HOST, MQTT_PORT, keepalive=60)
        log.info("Connected to MQTT broker %s:%s", MQTT_HOST, MQTT_PORT)
    except Exception as e:
        log.exception("Failed to connect to MQTT broker %s:%s: %s", MQTT_HOST, MQTT_PORT, e)
    client.loop_forever()


threading.Thread(target=mqtt_thread, daemon=True).start()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ingest")
async def ingest(
    data: Dict[str, Any] | None = Body(
        default=None,
        example={
            "device_id": "api-1",
            "ts": "2025-09-02T18:30:00Z",
            "features": {"t": 1.23, "p": 0.56},
        },
        description=(
            "JSON body is required. Provide either a 'features' object mapping feature"
            " names to numeric values, or include numeric fields at the top level."
        ),
    )
):
    """Score a single sample.

    Accepts the same payload as MQTT messages. Prevents 500s when the body is empty
    by validating and returning a clear 400 error instead.
    """
    if not data:
        raise HTTPException(status_code=400, detail="Request body is required and must be JSON.")

    # Accept same payload format as MQTT
    ts = data.get("ts") or datetime.utcnow().isoformat()
    device_id = data.get("device_id", "api")

    # 'features' preferred; otherwise lift numeric top-level keys as features
    raw = data.get("features") or {k: v for k, v in data.items() if isinstance(v, (int, float))}
    try:
        features: Dict[str, float] = {str(k): float(v) for k, v in raw.items()}
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid features payload: {e}")

    if not features:
        raise HTTPException(status_code=400, detail="No numeric features provided.")

    score, is_anom = DETECTOR.score(features)
    rec = {"ts": ts, "device_id": device_id, "score": score, "is_anom": is_anom}
    return JSONResponse(rec)


@app.get("/alerts")
def get_alerts(limit: int = 100):
    return alerts[-limit:]


@app.get("/scores")
def get_scores(limit: int = 500):
    return recent_scores[-limit:]


@app.get("/config")
def get_config():
    return {
        "method": method,
        "window": window,
        "thresh": thresh,
        "topic": TOPIC,
        "dynamic_threshold": dynamic_threshold,
        "active_model": active_model_name,
        "available_models": list(model_registry.keys()),
    "online_training_updates": update_count,
    "online_training_enabled": online_training_enabled,
    }


@app.post("/config/update")
def update_config(
    new_method: str | None = Body(default=None, embed=True),
    new_window: int | None = Body(default=None, embed=True),
    new_thresh: float | None = Body(default=None, embed=True),
    online_training: bool | None = Body(default=None, embed=True),
):
    """Update detector settings at runtime.

    Only supports switching between zscore and river_hst (custom models must be uploaded & selected separately).
    """
    global method, window, thresh, DETECTOR, dynamic_threshold, online_training_enabled
    changed = {}
    if new_method and new_method != method:
        if new_method == "zscore":
            DETECTOR = RollingZScoreDetector(window=new_window or window, thresh=new_thresh or thresh)
            dynamic_threshold = False
            method = "zscore"
            changed["method"] = method
        elif new_method == "river_hst":
            try:
                DETECTOR = RiverHalfSpaceTreesDetector()
                dynamic_threshold = True
                method = "river_hst"
                changed["method"] = method
            except Exception as e:
                raise HTTPException(status_code=400, detail=f"Failed to init river model: {e}")
        elif new_method == "ema":
            DETECTOR = EMADetector(alpha=2/((new_window or window)+1), thresh=new_thresh or thresh)
            dynamic_threshold = False
            method = "ema"
            changed["method"] = method
        elif new_method == "iforest":
            DETECTOR = SKLearnIsolationForestDetector(threshold=new_thresh or thresh)
            dynamic_threshold = False
            method = "iforest"
            changed["method"] = method
        elif new_method == "ocsvm":
            DETECTOR = SKLearnOneClassSVMDetector(threshold=new_thresh or thresh)
            dynamic_threshold = False
            method = "ocsvm"
            changed["method"] = method
        else:
            raise HTTPException(status_code=400, detail="Unsupported method")
    if new_window is not None and isinstance(DETECTOR, RollingZScoreDetector):
        window = int(new_window)
        DETECTOR.window = window
        changed["window"] = window
    if new_thresh is not None and isinstance(DETECTOR, RollingZScoreDetector):
        thresh = float(new_thresh)
        DETECTOR.thresh = thresh
        changed["thresh"] = thresh
    if online_training is not None:
        online_training_enabled = bool(online_training)
        changed["online_training_enabled"] = online_training_enabled
    return {"updated": changed, "config": get_config()}


# -------- Model management endpoints --------
@app.get("/models")
def list_models():
    return {"active": active_model_name, "models": model_registry}


@app.post("/models/upload")
async def upload_model(
    file: UploadFile = File(...),
    name: str = Form(...),
    threshold: float | None = Form(default=None),
    feature_order: str | None = Form(default=None),
):
    """Upload a .joblib file and register it under the provided name.
    feature_order should be a comma-separated list if provided.
    """
    fname = file.filename or ""
    if not fname.lower().endswith((".joblib", ".pkl")):
        raise HTTPException(status_code=400, detail="File must be .joblib or .pkl")
    dest = MODEL_DIR / f"{name}.joblib"
    content = await file.read()
    dest.write_bytes(content)
    try:
        model = joblib.load(dest)
    except Exception as e:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Failed to load model: {e}")
    model_registry[name] = {
        "path": str(dest),
        "threshold": threshold,
        "feature_order": [s.strip() for s in feature_order.split(",")] if feature_order else None,
        "uploaded_at": datetime.now(timezone.utc).isoformat(),
    }
    return {"status": "uploaded", "name": name}


@app.post("/models/select")
def select_model(name: str = Body(..., embed=True)):
    global DETECTOR, method, active_model_name, dynamic_threshold
    meta = model_registry.get(name)
    if not meta:
        raise HTTPException(status_code=404, detail="Model not found")
    try:
        model = joblib.load(meta["path"])
        DETECTOR = CustomModelDetector(
            model=model,
            feature_order=meta.get("feature_order"),
            threshold=meta.get("threshold"),
        )
        method = f"custom:{name}"
        active_model_name = name
        dynamic_threshold = False
        return {"status": "selected", "active": name}
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to activate model: {e}")


# -------- InfluxDB query endpoints --------
@app.get("/historical/anomalies")
def historical_anomalies(limit: int = 200):
    if query_api is None:
        raise HTTPException(status_code=503, detail="InfluxDB not configured")
    try:
        q = f'from(bucket:"{INFLUX_BUCKET}") |> range(start: -30d) |> filter(fn: (r) => r._measurement == "anomaly" and r._field == "score") |> sort(columns:["_time"], desc:true) |> limit(n:{limit})'
        tables = query_api.query(org=INFLUX_ORG, query=q)
        out = []
        for table in tables:
            for rec in table.records:
                out.append({
                    "ts": rec.get_time().isoformat(),
                    "device_id": rec.values.get("device_id"),
                    "score": rec.get_value(),
                })
        return out
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# -------- Online training status and trigger --------

@app.get("/training/status")
def training_status():
    return {
        "last_update": last_update_time.isoformat() if last_update_time else None,
        "updates": update_count,
        "method": method,
    }


@app.post("/training/trigger")
def training_trigger():
    global last_update_time, update_count
    # For simple detectors, nothing to do; for river model, mark a synthetic update
    if isinstance(DETECTOR, RiverHalfSpaceTreesDetector):
        update_count += 1
        last_update_time = datetime.now(timezone.utc)
        return {"status": "ok", "message": "Triggered noop update for river model"}
    # For zscore and custom model, we can't incrementally train; just acknowledge
    update_count += 1
    last_update_time = datetime.now(timezone.utc)
    return {"status": "ok", "message": "Marked training update (noop)"}


# -------- Notification recipients management --------
@app.get("/notifications/emails")
def get_emails():
    return {"emails": email_recipients}


@app.post("/notifications/emails")
def add_email(email: str = Body(..., embed=True)):
    if not email or "@" not in email:
        raise HTTPException(status_code=400, detail="Invalid email")
    if email not in email_recipients:
        email_recipients.append(email)
        try:
            EMAILS_FILE.write_text(json.dumps(email_recipients))
        except Exception:
            pass
    return {"emails": email_recipients}


@app.delete("/notifications/emails")
def delete_email(email: str = Body(..., embed=True)):
    if email in email_recipients:
        email_recipients.remove(email)
        try:
            EMAILS_FILE.write_text(json.dumps(email_recipients))
        except Exception:
            pass
    return {"emails": email_recipients}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)


@app.get("/stats")
def stats():
    """Operational stats for dashboard."""
    now = datetime.now(timezone.utc)
    # Active devices in last 15 minutes
    active_cutoff = now - timedelta(minutes=15)
    active_devices = [d for d, ts in device_last_ts.items() if ts >= active_cutoff]
    # Anomalies last 1h / 24h
    def _count_in_window(seconds: int) -> int:
        cutoff = now - timedelta(seconds=seconds)
        c = 0
        for rec in reversed(alerts):  # alerts already only anomalies
            try:
                tss = rec.get("ts", "").replace("Z", "+00:00")
                dt = datetime.fromisoformat(tss)
            except Exception:
                continue
            if dt < cutoff:
                break
            c += 1
        return c
    anom_1h = _count_in_window(3600)
    anom_24h = _count_in_window(86400)
    write_total = influx_writes_ok + influx_writes_fail
    write_success_rate = (influx_writes_ok / write_total) if write_total else None
    return {
        "messages_total": total_messages,
        "anomalies_total": total_anomalies,
        "anomalies_last_1h": anom_1h,
        "anomalies_last_24h": anom_24h,
        "active_devices": active_devices,
        "active_devices_count": len(active_devices),
        "influx_write_success_rate": write_success_rate,
        "influx_writes_ok": influx_writes_ok,
        "influx_writes_fail": influx_writes_fail,
        "backend_start_time": backend_start_time.isoformat(),
        "server_time": now.isoformat(),
    }
