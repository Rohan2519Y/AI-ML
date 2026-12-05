#!/usr/bin/env bash
# Rebuilds the GPU environment in ./.venv. Run inside WSL:  bash setup_gpu.sh
set -euo pipefail
cd "$(dirname "$0")"

python3 -m venv --clear .venv
.venv/bin/python -m pip install --quiet --upgrade pip
.venv/bin/python -m pip install --quiet -r requirements.txt

# Take GPU memory as needed. By default TensorFlow grabs almost all of it at once,
# which prints CUDA_ERROR_OUT_OF_MEMORY while Windows apps are using the GPU.
# Also hide TensorFlow's startup info/warning messages (errors are still shown).
# A .pth file runs whenever this venv's Python starts, activated or not.
# To see the messages again: TF_CPP_MIN_LOG_LEVEL=0 python your_script.py
site_dir=$(.venv/bin/python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
echo "import os; os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2'); os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0'); os.environ.setdefault('TF_FORCE_GPU_ALLOW_GROWTH', 'true')" \
    > "$site_dir/tf_quiet.pth"

.venv/bin/python -c 'import tensorflow as tf; print("TensorFlow", tf.__version__, tf.config.list_physical_devices("GPU"))'
