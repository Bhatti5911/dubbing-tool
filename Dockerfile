FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg fonts-dejavu-core && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && pip install --no-cache-dir --no-deps argostranslate
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download('Systran/faster-whisper-base', local_dir='/app/models/faster-whisper-base')"
COPY dubbing_tool.py app.py stanza.py ./
ENV WHISPER_MODEL=/app/models/faster-whisper-base PORT=10000
EXPOSE 10000
CMD ["python", "app.py"]
