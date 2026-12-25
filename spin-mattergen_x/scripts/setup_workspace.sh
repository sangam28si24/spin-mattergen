#!/usr/bin/env bash
# One-shot workspace setup: clone MatterGen (pinned to the tested commit), create the virtual
# environment, install MatterGen + this project. NOT run end-to-end by the author (it installs
# gigabytes of dependencies); every command in it is the same as README steps 1-2.
#
#   bash scripts/setup_workspace.sh                 # CUDA 13 GPU (driver >= 580)
#   bash scripts/setup_workspace.sh cu126           # older GPU / driver < 580
#   bash scripts/setup_workspace.sh cpu             # CPU only (testing)
#   WORK=/other/place bash scripts/setup_workspace.sh cu126     # other workspace location (default: $SPIN_WORK, else /home/cryoem_iiserbpr/Soumyojit/mat/spingen/spin-work)
set -euo pipefail

BACKEND="${1:-default}"                       # default | cu126 | cpu
WORK="${WORK:-${SPIN_WORK:-/home/cryoem_iiserbpr/Soumyojit/mat/spingen/spin-work}}"
MATTERGEN_COMMIT="${MATTERGEN_COMMIT:-45a7a56240f4dfc323f692f0e838b9c6d47f4874}"   # the commit this project was tested against
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo ">> workspace: $WORK | backend: $BACKEND | project: $PROJECT_DIR"
mkdir -p "$WORK"
cd "$WORK"

command -v git >/dev/null || { echo "git is required"; exit 1; }
python3 -m pip --version >/dev/null 2>&1 || { echo "python3 -m pip is required"; exit 1; }
command -v uv >/dev/null || python3 -m pip install --user uv
export PATH="$HOME/.local/bin:$PATH"

if [ ! -d mattergen ]; then
  git clone https://github.com/microsoft/mattergen.git
fi
cd mattergen
git fetch --quiet origin
git checkout "$MATTERGEN_COMMIT"

if [ ! -d .venv ]; then
  uv venv .venv --python 3.12
fi
# shellcheck disable=SC1091
source .venv/bin/activate

case "$BACKEND" in
  default) uv pip install -e . ;;
  cu126)   uv pip install -e . --torch-backend=cu126 ;;
  cpu)     uv pip install -e . --torch-backend=cpu ;;
  *) echo "unknown backend '$BACKEND' (use: default | cu126 | cpu)"; exit 1 ;;
esac

cd "$PROJECT_DIR"
uv pip install -e .

python -c "import mattergen, mattergen_patches, findspingroup, torch; print('OK | torch', torch.__version__, '| cuda available:', torch.cuda.is_available())"
echo
echo ">> done. Activate the environment in every new shell with:"
echo "     source $WORK/mattergen/.venv/bin/activate"
echo ">> MatterGen was NOT modified:  git -C $WORK/mattergen status --short   (should print nothing)"
