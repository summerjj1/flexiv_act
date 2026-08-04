#!/usr/bin/env bash
set -euo pipefail

# ==================== 只需修改这里 ====================
DATA_DIR="/mnt/shared-storage-gpfs2/ailab-eailabagent-gpfs/liyang/zhaxizhuoma/data/actdata/pick_sponge/20260728_20260729"
TASK_NAME="pick_sponge_20260728_20260729"
PYTHON_BIN="${ACT_PYTHON_BIN:-$(command -v python)}"

# 已下载的 ResNet18 权重所在目录。
TORCH_HOME="/mnt/shared-storage-gpfs2/ailab-eailabagent-gpfs/liyang/zhaxizhuoma/code/xiajunjie/resnet18_checkpoints"

EPISODE_LEN=""
NUM_EPOCHS=10000
BATCH_SIZE_TRAIN=64
BATCH_SIZE_VAL=64
GRAD_ACCUM=1
WANDB=0
CHECKPOINT_INTERVAL_STEPS=4000
# =====================================================

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
CHECKPOINT_DIR="${PROJECT_ROOT}/checkpoints"
export TORCH_HOME

if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "Python executable not found or not executable: $PYTHON_BIN" >&2
    exit 1
fi
if [[ ! -d "$DATA_DIR" ]]; then
    echo "Dataset directory not found: $DATA_DIR" >&2
    exit 1
fi

shopt -s nullglob
episode_files=("$DATA_DIR"/*.hdf5)
if (( ${#episode_files[@]} == 0 )); then
    echo "No HDF5 episodes found in: $DATA_DIR" >&2
    exit 1
fi

if [[ -z "$EPISODE_LEN" ]]; then
    EPISODE_LEN="$($PYTHON_BIN - "$DATA_DIR" <<'PY'
import glob
import h5py
import os
import sys

data_dir = sys.argv[1]
lengths = []
for path in glob.glob(os.path.join(data_dir, "*.hdf5")):
    with h5py.File(path, "r") as root:
        lengths.append(int(root["action"].shape[0]))
print(max(lengths))
PY
    )"
fi

export ACT_STARTOUCH_SINGLE_DATA_DIR="$DATA_DIR"
export ACT_STARTOUCH_SINGLE_CHECKPOINT_DIR="$CHECKPOINT_DIR"
export ACT_STARTOUCH_SINGLE_EPISODE_LEN="$EPISODE_LEN"
export ACT_STARTOUCH_SINGLE_NUM_EPOCHS="$NUM_EPOCHS"
export ACT_STARTOUCH_SINGLE_BATCH_SIZE_TRAIN="$BATCH_SIZE_TRAIN"
export ACT_STARTOUCH_SINGLE_BATCH_SIZE_VAL="$BATCH_SIZE_VAL"
export ACT_STARTOUCH_SINGLE_GRAD_ACCUM="$GRAD_ACCUM"
export ACT_STARTOUCH_SINGLE_CHECKPOINT_INTERVAL_STEPS="$CHECKPOINT_INTERVAL_STEPS"
export ACT_STARTOUCH_SINGLE_WANDB="$WANDB"
export PYTHONUNBUFFERED=1

mkdir -p "$TORCH_HOME/hub/checkpoints" "$CHECKPOINT_DIR"

# torchvision 预期权重位于 $TORCH_HOME/hub/checkpoints/ 下。
RESNET18_SOURCE="$TORCH_HOME/resnet18-f37072fd.pth"
RESNET18_CACHE="$TORCH_HOME/hub/checkpoints/resnet18-f37072fd.pth"
if [[ -f "$RESNET18_SOURCE" && ! -e "$RESNET18_CACHE" ]]; then
    ln -s "$RESNET18_SOURCE" "$RESNET18_CACHE"
fi

cd "$PROJECT_ROOT"

echo "Project:        $PROJECT_ROOT"
echo "Python:         $PYTHON_BIN"
echo "Torch cache:    $TORCH_HOME"
echo "Task:           $TASK_NAME"
echo "Dataset:        $DATA_DIR"
echo "Episodes:       ${#episode_files[@]}"
echo "Episode length: $EPISODE_LEN"
echo "Epochs:         $NUM_EPOCHS"
echo "Train batch:    $BATCH_SIZE_TRAIN"
echo "Val batch:      $BATCH_SIZE_VAL"
echo "Checkpoint every: $CHECKPOINT_INTERVAL_STEPS optimizer steps"
echo "Checkpoint:     $CHECKPOINT_DIR/$TASK_NAME"

exec "$PYTHON_BIN" train.py --task "$TASK_NAME"
