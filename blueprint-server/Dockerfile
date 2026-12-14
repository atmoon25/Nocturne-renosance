FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt requirements-pro.txt ./

# Set INSTALL_PRO=1 at build time to include Demucs + faster-whisper (larger image, best vocal isolation)
ARG INSTALL_PRO=0
RUN pip install --no-cache-dir -r requirements.txt && \
    if [ "$INSTALL_PRO" = "1" ]; then pip install --no-cache-dir -r requirements-pro.txt; fi

COPY blueprint_engine.py server.py ./

ENV PORT=7860
EXPOSE 7860

CMD ["sh", "-c", "uvicorn server:app --host 0.0.0.0 --port ${PORT}"]
