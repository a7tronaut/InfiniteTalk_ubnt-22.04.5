#!/usr/bin/env bash
set -euo pipefail

# Usage: bash migration.sh [/path/to/InfiniteTalk]
PROJECT_DIR="${1:-$(pwd)}"
EXPORT_DIR="$PROJECT_DIR/export_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$EXPORT_DIR"

echo "[i] Project dir: $PROJECT_DIR"
echo "[i] Export dir:  $EXPORT_DIR"

# 0) Проверка активного окружения
if [[ -z "${CONDA_PREFIX:-}" ]]; then
  echo "[!] CONDA_PREFIX не задан. Активируйте окружение: conda activate <env> и снова запустите."
  exit 1
fi
echo "[i] CONDA_PREFIX: $CONDA_PREFIX"

# 1) Системная информация
{
  echo "=== uname -a ==="; uname -a || true
  echo
  echo "=== /etc/os-release ==="; cat /etc/os-release || true
} > "$EXPORT_DIR/os.txt"

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi -q > "$EXPORT_DIR/nvidia-smi.txt" || true
else
  echo "[!] nvidia-smi не найден (драйвер NVIDIA не установлен или вне PATH)" | tee -a "$EXPORT_DIR/nvidia-smi.txt"
fi

if command -v nvcc >/dev/null 2>&1; then
  nvcc --version > "$EXPORT_DIR/nvcc.txt" || true
else
  echo "[i] nvcc отсутствует — пропускаем (он нужен только если будете собирать FlashAttention из исходников)" | tee "$EXPORT_DIR/nvcc.txt"
fi

# 2) Git-состояние (только если это git-репозиторий)
if git -C "$PROJECT_DIR" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  git -C "$PROJECT_DIR" rev-parse HEAD > "$EXPORT_DIR/git_commit.txt" || true
  git -C "$PROJECT_DIR" status --porcelain > "$EXPORT_DIR/git_status.txt" || true
  git -C "$PROJECT_DIR" diff > "$EXPORT_DIR/git_diff.patch" || true
else
  echo "[i] Не git-репозиторий — пропускаем git-информацию." | tee "$EXPORT_DIR/git_info.txt"
fi

# 3) Conda/Pip манифесты
if command -v conda >/dev/null 2>&1; then
  conda info --all > "$EXPORT_DIR/conda-info.txt" || true
  conda list --explicit > "$EXPORT_DIR/conda-explicit.txt" || true
  conda env export --no-builds > "$EXPORT_DIR/environment.yml" || true
else
  echo "[!] conda не найден в PATH — пропускаем conda-info." | tee "$EXPORT_DIR/conda-info.txt"
fi

python -V > "$EXPORT_DIR/python_version.txt" || true
pip freeze > "$EXPORT_DIR/requirements.lock" || true

if command -v pipdeptree >/dev/null 2>&1; then
  pipdeptree --warn silence > "$EXPORT_DIR/pipdeptree.txt" || true
else
  echo "[i] pipdeptree не установлен — пропускаем. Установить: pip install pipdeptree" | tee "$EXPORT_DIR/pipdeptree.txt"
fi

# 4) Версии ключевых библиотек и CUDA в PyTorch
python - << 'PY' > "$EXPORT_DIR/versions.txt" || true
import sys
print("Python:", sys.version)
try:
    import torch
    print("torch:", torch.__version__)
    print("torch.version.cuda:", getattr(torch.version, "cuda", None))
    print("torch.cuda.is_available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("device:", torch.cuda.get_device_name(0))
        print("capability:", torch.cuda.get_device_capability(0))
        print("TF32:", getattr(torch.backends.cuda.matmul, "allow_tf32", None))
        print("flash_sdp:", torch.backends.cuda.flash_sdp_enabled())
        print("mem_efficient_sdp:", torch.backends.cuda.mem_efficient_sdp_enabled())
        print("math_sdp:", torch.backends.cuda.math_sdp_enabled())
except Exception as e:
    print("torch check error:", e)
PY

# 5) Команда запуска с корректным max_frame_num для 10 сек (16 fps -> 160 кадров)
cat > "$EXPORT_DIR/run_example.sh" << 'SH'
#!/usr/bin/env bash
python generate_infinitetalk.py \
  --ckpt_dir weights/Wan2.1-I2V-14B-480P \
  --wav2vec_dir 'weights/chinese-wav2vec2-base' \
  --infinitetalk_dir weights/InfiniteTalk/single/infinitetalk.safetensors \
  --input_json examples/single_example_image.json \
  --size infinitetalk-480 \
  --mode streaming \
  --sample_steps 1 \
  --motion_frame 5 \
  --frame_num 5 \
  --max_frame_num 160 \
  --offload_model False \
  --save_file quick_10s_stream
SH
chmod +x "$EXPORT_DIR/run_example.sh"

# 6) Манифест весов
if [[ -d "$PROJECT_DIR/weights" ]]; then
  (cd "$PROJECT_DIR" && find weights -type f -printf "%P\n" | sort) > "$EXPORT_DIR/weights_manifest.txt" || true
else
  echo "[!] Каталог weights не найден в $PROJECT_DIR — пропускаем манифест." | tee "$EXPORT_DIR/weights_manifest.txt"
fi

# 7) Упаковка окружения (предпочтительно conda-pack по префиксу)
if command -v conda-pack >/dev/null 2>&1; then
  OUT_TGZ="$EXPORT_DIR/env_conda-pack.tar.gz"
  echo "[i] Упаковываем текущее окружение conda-pack по префиксу: $CONDA_PREFIX"
  conda-pack -p "$CONDA_PREFIX" -o "$OUT_TGZ"
  echo "[i] Готово: $OUT_TGZ"
else
  echo "[!] conda-pack не установлен. Установите: conda install -c conda-forge conda-pack"
  echo "[!] В качестве временного обхода можно упаковать сам каталог окружения:"
  echo "    tar -czf $EXPORT_DIR/env_prefix_backup.tgz -C \"$CONDA_PREFIX\" ."
fi

echo
echo "[✓] Экспорт завершён. Папка: $EXPORT_DIR"
