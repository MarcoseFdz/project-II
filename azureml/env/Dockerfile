# Environment for azureml_job.sh: CUDA 12.4, Python 3.10 and the packages from requirements.txt.
FROM nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 CUDA_HOME=/usr/local/cuda

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        git curl tar ca-certificates build-essential \
        python3.10 python3.10-venv python3-pip \
    && rm -rf /var/lib/apt/lists/*

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124
RUN python3.10 -m venv /opt/venv
ENV PATH=/opt/venv/bin:/usr/local/cuda/bin:$PATH PYTHON_BIN=/opt/venv/bin/python

COPY requirements.txt /tmp/requirements.txt
RUN pip install --upgrade pip \
    && pip install "torch==2.5.1" --index-url "$TORCH_INDEX_URL" \
    && pip install -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt \
    && python -c "import torch; assert torch.version.cuda == '12.4', torch.version.cuda; print('torch', torch.__version__, 'CUDA', torch.version.cuda)"
