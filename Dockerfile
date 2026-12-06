# Transcription pipeline: HTTP service (default) or CLI.
#
#   docker build -t transcription .
#   docker run -p 8000:8000 transcription                         # API, docs at :8000/docs
#   docker run -v "$PWD/samples:/data" transcription transcribe /data/meeting_en.mp3 -f srt
#
# No system ffmpeg is installed: audio decoding uses PyAV, whose wheels bundle
# the FFmpeg libraries.

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models

WORKDIR /app

# Dependencies first, so code changes do not invalidate this layer.
COPY pyproject.toml ./
RUN mkdir -p src/transcription && touch src/transcription/__init__.py \
    && pip install . && pip uninstall -y transcription-pipeline

# Bake the model into the image: containers start without a ~1 GB download
# and work without internet access.
ARG MODEL=small
ENV STT_MODEL_SIZE=${MODEL}
RUN python -c "from faster_whisper import download_model; download_model('${MODEL}')" \
    && chmod -R a+rX /models

COPY src ./src
RUN pip install --no-deps .

RUN useradd --create-home --uid 1000 app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "transcription.api:app", "--host", "0.0.0.0", "--port", "8000"]
