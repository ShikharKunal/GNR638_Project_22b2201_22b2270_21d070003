#!/usr/bin/env bash

set -euo pipefail

BASE_DIR="$(pwd)"
REPO_URL="https://github.com/ShikharKunal/GNR638_Project_22b2201_22b2270_21d070003.git"
REPO_DIR="$(basename "${REPO_URL}" .git)"
ENV_NAME="gnr_project_env"
MODEL_ID="Qwen/Qwen2-VL-7B-Instruct"
MODEL_DIR="${BASE_DIR}/qwen2_vl_7b_local"

if ! command -v git >/dev/null 2>&1; then
  echo "git is required but not installed."
  exit 1
fi

if ! command -v conda >/dev/null 2>&1; then
  echo "conda is required but not installed."
  exit 1
fi

if [ ! -d "${REPO_DIR}" ]; then
  git clone "${REPO_URL}"
else
  echo "Repository directory ${REPO_DIR} already exists. Skipping clone."
fi

cd "${REPO_DIR}"

eval "$(conda shell.bash hook)"

if conda env list | awk '{print $1}' | grep -Fxq "${ENV_NAME}"; then
  echo "Conda environment ${ENV_NAME} already exists. Reusing it."
else
  conda create -y -n "${ENV_NAME}" python=3.11
fi

conda activate "${ENV_NAME}"

python -m pip install --upgrade pip
python -m pip install -r requirements.txt

if ! command -v huggingface-cli >/dev/null 2>&1; then
  echo "huggingface-cli not found after requirements installation."
  exit 1
fi

mkdir -p "${MODEL_DIR}"

huggingface-cli download "${MODEL_ID}" \
  --local-dir "${MODEL_DIR}" \
  --exclude "*.bin"

cp inference.py "${BASE_DIR}/inference.py"

echo "Environment setup complete."
echo "Repository: ${REPO_DIR}"
echo "Conda env: ${ENV_NAME}"
echo "Local model path: ${MODEL_DIR}"
echo "Inference script copied to: ${BASE_DIR}/inference.py"
