# Anomaly Detection MVP (MQTT -> FastAPI -> Streamlit)

This MVP simulates sensor data, publishes to an MQTT broker, ingests and scores anomalies in a FastAPI backend, and visualizes live data in Streamlit. Email alerts can be sent for detected anomalies.

## Services
- Mosquitto (MQTT broker)
- Generator (Python paho-mqtt) — configurable via YAML
- Backend (FastAPI) — detectors: rolling z-score, EMA deviation, River Half-Space Trees, Isolation Forest, One-Class SVM, plus uploaded custom models
- Streamlit dashboard (multipage) — Home (KPIs & multi-sensor grid), Signals (per-device drill-down), Sandbox (offline experimentation)

## Quick start

1. (Optional) Copy `.env.example` to `.env` and fill values for email alerts.
2. Start the stack:

```powershell
# from repo root
docker compose up --build
```

- Streamlit: http://localhost:8501
- Backend: http://localhost:8000/health
- Mosquitto: tcp://localhost:1883

## Generator config
Edit `services/generator/config/scenario.yaml` to change devices, rate, signal shape, and anomaly probabilities.
Additional anomaly realism controls:
- cooldown_steps: enforce normal gap after anomaly
- window_steps / max_per_window: sliding window anomaly rate limiting
- type_weights: weight anomaly types
- context_width: contextual amplitude scaling

## Notes
- Mosquitto allows anonymous connections by default in this MVP for quick start. To require auth/TLS, set `allow_anonymous false` in `mosquitto/config/mosquitto.conf`, create users in `passwd`, and provide `MQTT_USERNAME/MQTT_PASSWORD` to generator and backend (via `.env`).
- Email alerts require a Gmail app password when 2FA is enabled; avoid using your main password.
- Online training toggle (for river_hst) adjustable live via UI.
- /config/update endpoint allows hot-swapping detector methods.

## Next steps (stretch)
- Persist data (SQLite/Postgres) and expose Prometheus metrics.
- Add dynamic thresholding & drift detection (ADWIN/KS).
- Add labeling UI and replay mode in Streamlit.
