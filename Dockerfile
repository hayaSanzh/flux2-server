FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_ENABLE_HF_TRANSFER=1

# --- базовые утилиты + python ---
RUN apt-get update && apt-get install -y \
    python3 python3-venv python3-pip \
    git curl ca-certificates && \
    ln -s /usr/bin/python3 /usr/bin/python && \
    ln -s /usr/bin/pip3 /usr/bin/pip && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# --- ставим PyTorch под CUDA 12.1 + зависимости для FLUX 2 ---
RUN pip install --upgrade pip && \
    pip install "torch==2.5.1+cu121" "torchvision==0.20.1+cu121" --index-url https://download.pytorch.org/whl/cu121 && \
    pip install fastapi uvicorn[standard] diffusers transformers accelerate pillow safetensors

# --- сам сервис ---
COPY service.py /app/service.py

# Можешь переопределить снаружи:
# - FLUX2_MODEL_ID (по умолчанию diffusers/FLUX.2-dev-bnb-4bit)
ENV FLUX2_MODEL_ID="diffusers/FLUX.2-dev-bnb-4bit"

EXPOSE 5000

CMD ["uvicorn", "service:app", "--host", "0.0.0.0", "--port", "5000"]