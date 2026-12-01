# Usage:  source scripts/env.sh
# Points every cache at the data drive and activates the project venv.

export SENTINAL_DATA="${SENTINAL_DATA:-/data}"

export HF_HOME="$SENTINAL_DATA/hf_cache"            # Hugging Face downloads + datasets cache
export WANDB_DIR="$SENTINAL_DATA/wandb"             # W&B local run files
export TRITON_CACHE_DIR="$SENTINAL_DATA/triton_cache"   # torch.compile kernel cache
export TORCH_HOME="$SENTINAL_DATA/torch_cache"

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$REPO_DIR/.venv/bin/activate"

if ! mountpoint -q "$SENTINAL_DATA"; then
  echo "WARNING: $SENTINAL_DATA is not a mounted drive. Data would land on the system disk."
fi
echo "sentinal env ready  |  data: $SENTINAL_DATA  |  python: $(which python)"
