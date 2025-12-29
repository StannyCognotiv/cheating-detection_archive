FROM python:3.10-slim

COPY --from=public.ecr.aws/awsguru/aws-lambda-adapter:0.9.1 /lambda-adapter /opt/extensions/lambda-adapter

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libstdc++6 \
    libgcc-s1 \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /var/task

COPY requirements.container.txt .
RUN pip install --no-cache-dir -r requirements.container.txt

RUN pip install --no-cache-dir --no-deps ultralytics==8.3.240

COPY main.py ./main.py
COPY build_ctx/src ./src
COPY build_ctx/models ./models

ENV PORT=8080
EXPOSE 8080
CMD ["python", "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080"]

