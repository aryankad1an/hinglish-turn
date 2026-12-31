# build from the repo root: docker build -f serve/Dockerfile -t hinglish-turn .   (works on x86 and Arm)
FROM python:3.12-slim
RUN pip install --no-cache-dir fastapi "uvicorn[standard]" onnxruntime numpy tokenizers && useradd -m app
WORKDIR /app
COPY serve ./serve
USER app
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/healthz')"
CMD ["uvicorn", "serve.app:app", "--host", "0.0.0.0", "--port", "8000"]
