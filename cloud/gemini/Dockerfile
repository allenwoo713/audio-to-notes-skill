FROM python:3.12-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg ca-certificates && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY worker.py gemini_job.py ./
RUN chmod 0755 /app && chmod 0444 worker.py gemini_job.py
USER 65532:65532
RUN python -B -c "import worker"
ENTRYPOINT ["python","-B","worker.py"]
