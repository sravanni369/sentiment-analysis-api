FROM python:3.12-slim

WORKDIR /app

# Dependencies first so code edits don't invalidate the pip layer.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY models/ ./models/

ENV PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1

EXPOSE 8000

# The image ships with the trained model, so the container is ready on start.
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
  CMD python -c "import urllib.request,sys,json; \
      d=json.load(urllib.request.urlopen('http://localhost:8000/health')); \
      sys.exit(0 if d['model_loaded'] else 1)"

CMD ["uvicorn", "sentiment_api.api:app", "--host", "0.0.0.0", "--port", "8000"]
