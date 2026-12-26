# Phase 1 P0 Side Track Container: emb-jepa-lewm:cu124
# Lightweight, 100% MIT/Apache-2.0/BSD commercial-safe container for:
#   - lucas-maes/le-wm (MIT) LeWorldModel (JEPA + SIGReg)
#   - Fork-JEPA counterfactual same-state fork probe on MuJoCo / Gymnasium
ARG BASE_IMAGE=ubuntu:22.04
FROM ${BASE_IMAGE}

ARG DEBIAN_FRONTEND=noninteractive
ARG PIP_INDEX_URL=https://pypi.org/simple/
ARG HF_ENDPOINT=https://huggingface.co
ARG APT_MIRROR=""

ENV LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_ENDPOINT=${HF_ENDPOINT} \
    HF_HOME=/scratch/embodied/hf_cache \
    MUJOCO_GL=egl \
    PYOPENGL_PLATFORM=egl \
    PYTHONPATH="/scratch/embodied/repos/le-wm:${PYTHONPATH}" \
    PATH="/opt/venv/bin:${PATH}"

RUN echo 'Acquire::ForceIPv4 "true";' > /etc/apt/apt.conf.d/99force-ipv4 && \
    if [ -n "${APT_MIRROR}" ]; then \
      sed -i "s|http://archive.ubuntu.com/ubuntu/|${APT_MIRROR}|g; s|http://security.ubuntu.com/ubuntu/|${APT_MIRROR}|g" /etc/apt/sources.list; \
    fi && \
    apt-get update && \
    apt-get install -y --no-install-recommends \
      ca-certificates curl build-essential \
      python3 python3-pip python3-venv python3-dev \
      git libglib2.0-0 libgomp1 \
      libegl1 libgl1 libgles2 libglvnd0 libosmesa6 libglew2.2 libglfw3 && \
    rm -rf /var/lib/apt/lists/*

COPY --chmod=0644 constraints_cu124.txt /opt/constraints_cu124.txt

RUN umask 0022 && \
    python3 -m venv /opt/venv && \
    pip install --retries 5 --timeout 60 -i "${PIP_INDEX_URL}" --upgrade pip wheel setuptools uv && \
    uv pip install --no-cache --python /opt/venv/bin/python --index-url "${PIP_INDEX_URL}" \
      torch==2.6.0 torchvision==0.21.0 && \
    python3 -c "import torch; assert torch.version.cuda == '12.4', f'Unexpected CUDA {torch.version.cuda}'; print('Verified PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda)"

RUN umask 0022 && \
    uv pip install --no-cache --python /opt/venv/bin/python --index-url "${PIP_INDEX_URL}" -c /opt/constraints_cu124.txt \
      "einops>=0.8" \
      "transformers>=4.44,<5.0" \
      "gymnasium>=1.0" \
      "mujoco>=3.2" \
      "pymunk>=6.6" \
      "numpy>=1.26,<2.3" \
      scipy pillow matplotlib h5py omegaconf pyyaml safetensors imageio && \
    python3 -c "import torch, torchvision, einops, transformers, gymnasium, mujoco, pymunk, matplotlib, h5py, safetensors; assert torch.version.cuda == '12.4'; print('emb-jepa-lewm:cu124 imports OK:', torch.__version__, 'mujoco', mujoco.__version__, 'gymnasium', gymnasium.__version__)"
