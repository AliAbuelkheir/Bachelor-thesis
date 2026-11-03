FROM python:3.13-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --timeout 30 --retries 2 -r requirements.txt
COPY sources.py store.py fetch.py ./
USER 10001:10001
ENTRYPOINT ["python", "fetch.py"]
