FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_ENABLE_HF_TRANSFER=1

RUN apt-get update && apt-get install -y \
    python3 python3-venv python3-pip \
    git curl ca-certificates && \
    ln -s /usr/bin/python3 /usr/bin/python && \
    ln -s /usr/bin/pip3 /usr/bin/pip && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN pip install --upgrade pip && \
    pip install "torch==2.5.1+cu121" "torchvision==0.20.1+cu121" \
        --index-url https://download.pytorch.org/whl/cu121 && \
    pip install \
        git+https://github.com/huggingface/diffusers.git@main \
        transformers \
        accelerate \
        fastapi \
        uvicorn[standard] \
        pillow \
        safetensors

COPY service.py /app/service.py

ENV FLUX2_MODEL_ID="black-forest-labs/FLUX.2-dev"

EXPOSE 5000

CMD ["uvicorn", "service:app", "--host", "0.0.0.0", "--port", "5000"]