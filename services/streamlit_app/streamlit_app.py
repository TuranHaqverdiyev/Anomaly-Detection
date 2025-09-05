"""Bootstrap module providing shared MQTT buffers for multipage app.

This file intentionally contains no UI; pages under pages/ implement
the visual interface. We keep the MQTT subscription here so all pages
share the same deques via import.
"""

import json
import threading
from collections import deque
import os
import paho.mqtt.client as mqtt
import streamlit as st
try:
    import orjson  # type: ignore
except Exception:  # pragma: no cover
    orjson = None  # type: ignore

MQTT_HOST = os.getenv("MQTT_HOST", "localhost")
MQTT_PORT = int(os.getenv("MQTT_PORT", "1883"))
MQTT_USERNAME = os.getenv("MQTT_USERNAME")
MQTT_PASSWORD = os.getenv("MQTT_PASSWORD")

# Module-level shared buffers and locks (avoid using st.* in background thread)
MSGS: deque = deque(maxlen=2000)
SCORES: deque = deque(maxlen=2000)
MSGS_LOCK = threading.Lock()
SCORES_LOCK = threading.Lock()
MQTT_THREAD_STARTED = False  # unused marker; thread start tracked via session_state

def on_message(client, userdata, msg):
    try:
        if orjson is not None:
            payload = orjson.loads(msg.payload)
        else:
            raise ValueError("orjson not available")
    except Exception:
        payload = json.loads(msg.payload)
    payload["_topic"] = msg.topic
    with MSGS_LOCK:
        MSGS.append(payload)
    if "score" in payload:
        with SCORES_LOCK:
            SCORES.append({"ts": payload.get("ts"), "score": payload["score"]})

def on_connect(client, userdata, flags, reason_code, properties=None):
    try:
        client.subscribe("sensors/+/telemetry")
        client.subscribe("sensors/+/scored")
    except Exception:
        pass

def mqtt_thread():
    # MQTT v5 client
    client = mqtt.Client(protocol=mqtt.MQTTv5)
    if MQTT_USERNAME:
        client.username_pw_set(MQTT_USERNAME, MQTT_PASSWORD or "")
    client.on_connect = on_connect
    client.on_message = on_message
    client.connect(MQTT_HOST, MQTT_PORT, keepalive=60)
    client.loop_forever()

if "_mqtt_started" not in st.session_state:
    threading.Thread(target=mqtt_thread, daemon=True).start()
    st.session_state["_mqtt_started"] = True

# No UI elements here; pages import MSGS / SCORES.
