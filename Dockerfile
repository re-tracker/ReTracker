# syntax=docker/dockerfile:1.6

ARG PYTHON_VERSION=3.10
FROM python:${PYTHON_VERSION}-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    ffmpeg \
    git \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

RUN python -m pip install --upgrade pip uv

WORKDIR /workspace/retracker

COPY pyproject.toml README.md LICENSE CHANGELOG.md CITATION.cff ./
COPY retracker ./retracker
COPY configs ./configs
COPY scripts ./scripts
COPY requirements ./requirements

# Optional: install CUDA-enabled torch/torchvision from a custom index.
# Example: --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu121
ARG TORCH_INDEX_URL=""
RUN if [ -n "${TORCH_INDEX_URL}" ]; then \
      uv pip install --system --index-url "${TORCH_INDEX_URL}" torch torchvision; \
    fi

# Optional extras: train,eval,apps,dev
# Example: --build-arg INSTALL_EXTRAS=train,eval,apps
ARG INSTALL_EXTRAS="apps,eval"
RUN if [ -n "${INSTALL_EXTRAS}" ]; then \
      uv pip install --system -e ".[${INSTALL_EXTRAS}]"; \
    else \
      uv pip install --system -e .; \
    fi

ENTRYPOINT ["retracker"]
CMD ["--help"]

