import os
import time
import json
import random
from datetime import datetime, timezone
from typing import Dict, Any, Deque

import yaml
import numpy as np
import paho.mqtt.client as mqtt

MQTT_HOST = os.getenv("MQTT_HOST", "localhost")
MQTT_PORT = int(os.getenv("MQTT_PORT", "1883"))
MQTT_USERNAME = os.getenv("MQTT_USERNAME")
MQTT_PASSWORD = os.getenv("MQTT_PASSWORD")
CONFIG_PATH = os.getenv("GEN_CONFIG", "/app/config/scenario.yaml")


def now_iso():
    return datetime.now(timezone.utc).isoformat()


def load_config(path: str) -> Dict[str, Any]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except FileNotFoundError:
        return {}


def make_signal(t, cfg):
    # baseline: sinusoid + trend + noise
    base = cfg.get("base", {})
    amp = float(base.get("amp", 1.0))
    freq = float(base.get("freq", 0.01))
    trend = float(base.get("trend", 0.0))
    noise = float(base.get("noise", 0.1))

    val = amp * np.sin(2 * np.pi * freq * t) + trend * t + np.random.normal(0, noise)
    return val


def _init_anom_state(state: Dict[str, Any]):
    # Initialize sliding window deque for anomaly timestamps and cooldown marker
    if "anom_times" not in state:
        from collections import deque
        state["anom_times"] = deque(maxlen=10000)  # large cap; window logic filters
    state.setdefault("cooldown_until", -1)
    state.setdefault("coll_left", 0)


def _allowed_by_rate_limits(t: int, state: Dict[str, Any], a_cfg: Dict[str, Any]) -> bool:
    # Cooldown check
    cooldown = int(a_cfg.get("cooldown_steps", 0))
    if cooldown > 0 and t < int(state.get("cooldown_until", -1)):
        return False

    # Sliding window limiter
    max_per_window = int(a_cfg.get("max_per_window", 0))
    window_steps = int(a_cfg.get("window_steps", 0))
    if max_per_window > 0 and window_steps > 0:
        anom_times: Deque[int] = state["anom_times"]
        # drop outside window
        while anom_times and anom_times[0] <= t - window_steps:
            anom_times.popleft()
        if len(anom_times) >= max_per_window:
            return False
    return True


def _record_anomaly_event(t: int, state: Dict[str, Any], a_cfg: Dict[str, Any]):
    cooldown = int(a_cfg.get("cooldown_steps", 0))
    if cooldown > 0:
        state["cooldown_until"] = t + cooldown
    anom_times: Deque[int] = state["anom_times"]
    anom_times.append(t)


def apply_anomaly(val, t, state, cfg):
    a = cfg.get("anomaly", {})
    _init_anom_state(state)

    # Collective state machine continues regardless of rate limits once started
    coll_len = int(a.get("collective_len", 10))
    mag = float(a.get("magnitude", 3.0))

    if state.get("coll_left", 0) > 0:
        state["coll_left"] -= 1
        return val + np.random.normal(mag, 0.2 * mag), "collective"

    # Enforce cooldown and sliding-window rate limiting
    if not _allowed_by_rate_limits(int(t), state, a):
        return val, None

    # Backward-compatible probabilities
    p_point = float(a.get("point_prob", 0.01))
    p_context = float(a.get("context_prob", 0.005))
    p_collective = float(a.get("collective_prob", 0.003))

    # Optional type weights override
    weights = a.get("type_weights") or {}
    if isinstance(weights, dict) and weights:
        p_point = float(weights.get("point", p_point))
        p_context = float(weights.get("context", p_context))
        p_collective = float(weights.get("collective", p_collective))

    total = max(p_point + p_context + p_collective, 1e-12)
    p_point, p_context, p_collective = p_point/total, p_context/total, p_collective/total

    r = random.random()
    choice = None
    if r < p_point:
        choice = "point"
    elif r < p_point + p_context:
        choice = "context"
    elif r < p_point + p_context + p_collective:
        choice = "collective"

    if choice == "point":
        _record_anomaly_event(int(t), state, a)
        # Smoother spikes: add short triangular pulse with noise instead of single tick
        # Represent by one-time offset now; consumers see only sampled points
        return val + np.random.normal(mag, 0.3 * mag), "point"
    if choice == "context":
        _record_anomaly_event(int(t), state, a)
        # Contextual: temporary level shift using a duty cycle window
        width = int(a.get("context_width", 50))
        phase = int(t) % max(width, 1)
        offset = mag if phase < width // 5 else 0.0
        return val + offset, "context"
    if choice == "collective":
        _record_anomaly_event(int(t), state, a)
        state["coll_left"] = coll_len
        return val + np.random.normal(mag, 0.2 * mag), "collective"
    return val, None


def main():
    cfg = load_config(CONFIG_PATH)
    devices = cfg.get("devices", ["dev-001"])
    rate_hz = float(cfg.get("rate_hz", 2))
    sleep_s = 1.0 / max(rate_hz, 0.1)

    client = mqtt.Client(protocol=mqtt.MQTTv5)
    if MQTT_USERNAME:
        client.username_pw_set(MQTT_USERNAME, MQTT_PASSWORD or "")
    client.connect(MQTT_HOST, MQTT_PORT, keepalive=60)
    client.loop_start()

    t = 0
    state = {}
    try:
        while True:
            for device_id in devices:
                # two features example: temperature and pressure
                v1 = make_signal(t, cfg)
                v1, a1 = apply_anomaly(v1, t, state, cfg)
                v2 = make_signal(t + 10, cfg) * 0.5 + 1.0
                v2, a2 = apply_anomaly(v2, t, state, cfg)

                payload = {
                    "device_id": device_id,
                    "ts": now_iso(),
                    "features": {"t": float(v1), "p": float(v2)},
                    "meta": {"anomaly": a1 or a2},
                }
                topic = f"sensors/{device_id}/telemetry"
                client.publish(topic, json.dumps(payload), qos=1)
            t += 1
            time.sleep(sleep_s)
    finally:
        client.loop_stop()
        client.disconnect()


if __name__ == "__main__":
    main()
