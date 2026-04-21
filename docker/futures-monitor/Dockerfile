FROM python:3.11-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip && \
    pip install -r requirements.txt

# Copy application code
COPY ./app /app

# Create state directory for SQLite (volume-mounted in production)
RUN mkdir -p /app/data

# Health check — verify Python can import the module
HEALTHCHECK --interval=60s --timeout=10s --start-period=30s --retries=3 \
    CMD python -c "import futures_monitor" || exit 1

ENTRYPOINT ["python", "-m", "futures_monitor.main"]
