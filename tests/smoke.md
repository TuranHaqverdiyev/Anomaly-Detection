Manual smoke test plan:

1) docker compose up --build
2) Check http://localhost:8000/health returns {"status":"ok"}
3) Open http://localhost:8501 and see live messages table filling
4) Temporarily set anomaly magnitude to 6.0 and observe email alert triggered (if env set)
