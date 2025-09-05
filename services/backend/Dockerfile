FROM python:3.11-slim

WORKDIR /app

COPY services/backend/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY services/common /app/common
COPY services/backend /app

EXPOSE 8000

CMD ["python", "main.py"]
