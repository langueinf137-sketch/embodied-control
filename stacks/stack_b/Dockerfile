# Phase 2 / Wave 1 Track 3 Container: emb-sim-mjlab:cu124
# Lightweight, 100% Apache-2.0/MIT/BSD commercial-safe container for Stack B:
#   - mujocolab/mjlab 1.6.0 + mujoco 3.11.0 + mujoco-warp 3.11.0 + warp-lang 1.17.0
#   - unitreerobotics/unitree_rl_mjlab (mounted from /scratch/embodied/repos/unitree_rl_mjlab)
#   - rsl-rl-lib 5.4.2 + ONNX / safetensors + ZMQ / WebSocket dual-protocol RPC
# PyTorch hard-locked to 2.6.0+cu124 (<= 12.8 host driver 570.181 ceiling).
# Conditional exemption (configs/cloud_contract.yaml): warp-lang==1.17.0 bundles CUDA Toolkit 12.9
# (all warp-lang <=1.10.1 with Toolkit 12.8 fail mujoco-warp==3.11.0 import; >=1.18.0 require CUDA 13/R580);
# verified via CUDA 12.x Minor Version Compatibility & test_warp_cu128_regression.py on Driver 570.181.
# P1-06 fix: uses `umask 0022` with ZERO cross-layer `chmod -R /opt/venv` (avoids OverlayFS 5.6 GB copy-up).
ARG BASE_IMAGE=ubuntu:24.04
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
    WARP_CACHE_DIR=/scratch/embodied/stacks/stack_b/warp_cache \
    PYTHONPATH="/scratch/embodied/repos/unitree_rl_mjlab" \
    PATH="/opt/venv/bin:${PATH}"

RUN umask 0022 && \
    echo 'Acquire::ForceIPv4 "true";' > /etc/apt/apt.conf.d/99force-ipv4 && \
    if [ -n "${APT_MIRROR}" ] && [ -f /etc/apt/sources.list.d/ubuntu.sources ]; then \
      sed -i "s|http://archive.ubuntu.com/ubuntu/|${APT_MIRROR}|g; s|http://security.ubuntu.com/ubuntu/|${APT_MIRROR}|g" /etc/apt/sources.list.d/ubuntu.sources; \
    fi && \
    if [ -n "${APT_MIRROR}" ] && [ -f /etc/apt/sources.list ]; then \
      sed -i "s|http://archive.ubuntu.com/ubuntu/|${APT_MIRROR}|g; s|http://security.ubuntu.com/ubuntu/|${APT_MIRROR}|g" /etc/apt/sources.list; \
    fi && \
    apt-get update && \
    apt-get install -y --no-install-recommends \
      ca-certificates curl build-essential \
      python3 python3-pip python3-venv python3-dev \
      git ffmpeg libglib2.0-0 libgomp1 \
      libegl1 libgl1 libgles2 libglvnd0 libosmesa6 libglew2.2 libglfw3 && \
    rm -rf /var/lib/apt/lists/*

COPY --chmod=644 constraints_cu124.txt /opt/constraints_cu124.txt

RUN umask 0022 && \
    python3 -m venv /opt/venv && \
    pip install --retries 5 --timeout 60 -i "${PIP_INDEX_URL}" --upgrade pip wheel setuptools uv && \
    uv pip install --no-cache --python /opt/venv/bin/python --index-url "${PIP_INDEX_URL}" \
      torch==2.6.0 torchvision==0.21.0 && \
    python3 -c "import torch; assert torch.version.cuda == '12.4', f'Unexpected CUDA {torch.version.cuda}'; print('Verified PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda)"

RUN umask 0022 && \
    uv pip install --no-cache --python /opt/venv/bin/python --index-url "${PIP_INDEX_URL}" -c /opt/constraints_cu124.txt \
      "numpy>=2.0,<2.3" \
      "scipy>=1.15" \
      "mujoco==3.11.0" \
      "mujoco-warp==3.11.0" \
      "warp-lang==1.17.0" \
      "rsl-rl-lib==5.4.2" \
      "tensordict>=0.7.0,<0.9.0" \
      "tyro>=1.0.1" \
      "torchrunx>=0.3.4" \
      "prettytable" \
      "tqdm" \
      "trimesh>=4.8.3" \
      "viser==1.1.1" \
      "mjviser==0.0.14" \
      "mediapy>=1.2.7" \
      "imageio>=2.34" \
      "imageio-ffmpeg" \
      "tensorboard>=2.18" \
      "onnx>=1.17" \
      "onnxscript>=0.5.4" \
      "onnxruntime>=1.19.0" \
      "safetensors>=0.4.5" \
      "pyzmq>=25.0" \
      "websockets>=12.0" \
      "msgpack>=1.0" \
      "matplotlib>=3.9" \
      "pillow>=10.0" \
      "pyyaml>=6.0" \
      "GitPython>=3.1" \
      "wandb>=0.20" \
      "pyopengl" \
      "glfw" \
      "rich" \
      "packaging" && \
    uv pip install --no-cache --no-deps --python /opt/venv/bin/python --index-url "${PIP_INDEX_URL}" \
      "mjlab==1.6.0" && \
    python3 -c "import torch, mujoco, mujoco_warp, warp, mjlab, rsl_rl, onnx, onnxruntime, safetensors, zmq, websockets, msgpack, matplotlib; assert torch.version.cuda == '12.4', f'CUDA drifted to {torch.version.cuda}'; assert warp.__version__ == '1.17.0', f'Unexpected warp {warp.__version__}'; print('emb-sim-mjlab:cu124 imports OK:', torch.__version__, 'cuda', torch.version.cuda, 'mujoco', mujoco.__version__, 'warp', warp.__version__)"

EXPOSE 8010 5565
