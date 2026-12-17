#!/usr/bin/env bash
# Azure ML job version of vm_bootstrap.sh: runs in the uploaded code folder (no clone, no apt),
# builds the small and mid datasets and copies them to the job output folder.
# Usage: bash azureml_job.sh <output_dir>
set -euo pipefail

OUT_DIR="${1:?usage: bash azureml_job.sh <output_dir>}"
REPO_DIR="$(cd "$(dirname "$0")" && pwd)"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-}"
MMSEQS_RELEASE="18-8cc5c"
OPENFOLD_COMMIT="be2ec1841f16c966c65ae0e7599ebbadc725757d"
mkdir -p "$OUT_DIR"
exec > >(tee -a "$OUT_DIR/bootstrap.log") 2>&1
echo "== ProteinDex1 Azure ML job started $(date -Iseconds)"

save_outputs() {
    cd "$REPO_DIR"
    [ -d src/data/curated ] && mv src/data/curated "$OUT_DIR/curated"
    cp -f src/data/index.json src/data/kinase_ids.txt src/data/failed_ids.txt "$OUT_DIR/" 2>/dev/null || true
    echo "== Outputs saved to $OUT_DIR"
}
trap save_outputs EXIT

cd "$REPO_DIR"

echo "== [1/7] System tools (git, curl)"
if ! command -v git >/dev/null 2>&1 || ! command -v curl >/dev/null 2>&1; then
    SUDO=""
    [ "$(id -u)" -ne 0 ] && SUDO="sudo"
    $SUDO apt-get update -y
    $SUDO apt-get install -y git curl tar ca-certificates
fi
command -v git >/dev/null || { echo "git could not be installed"; exit 1; }
command -v curl >/dev/null || { echo "curl could not be installed"; exit 1; }

echo "== [2/7] Python 3.10 environment and requirements"
if [ -n "${PYTHON_BIN:-}" ]; then
    PY="$PYTHON_BIN"
else
    if ! command -v uv >/dev/null 2>&1; then
        curl -LsSf https://astral.sh/uv/install.sh | sh
        export PATH="$HOME/.local/bin:$PATH"
    fi
    [ -d .venv ] || uv venv --python 3.10 .venv
    PY=".venv/bin/python"
    if [ -n "$TORCH_INDEX_URL" ]; then
        uv pip install --python "$PY" "torch==2.5.1" --index-url "$TORCH_INDEX_URL"
    fi
    uv pip install --python "$PY" -r requirements.txt
fi
nvidia-smi || echo "no GPU visible (the data steps do not need one)"
"$PY" -c "import torch; print('torch', torch.__version__, 'CUDA', torch.version.cuda, 'GPU', torch.cuda.is_available())"

echo "== [3/7] OpenFold (pinned commit; needed for training, not for data steps)"
if [ ! -d openfold/.git ]; then
    git clone https://github.com/aqlaboratory/openfold openfold
fi
git -C openfold checkout "$OPENFOLD_COMMIT"

echo "== [4/7] MMseqs2 ${MMSEQS_RELEASE}"
MMSEQS_BIN="tools/mmseqs/bin/mmseqs"
if [ ! -x "$MMSEQS_BIN" ]; then
    case "$(uname -m)" in
        x86_64)
            if grep -q avx2 /proc/cpuinfo; then FLAVOUR="avx2"; else FLAVOUR="sse41"; fi
            ASSET="mmseqs-linux-${FLAVOUR}.tar.gz" ;;
        aarch64) ASSET="mmseqs-linux-arm64.tar.gz" ;;
        *) echo "Unsupported architecture: $(uname -m)"; exit 1 ;;
    esac
    TMP="$(mktemp -d)"
    curl -fL -o "$TMP/$ASSET" "https://github.com/soedinglab/MMseqs2/releases/download/${MMSEQS_RELEASE}/${ASSET}"
    mkdir -p tools
    tar xzf "$TMP/$ASSET" -C tools
    rm -rf "$TMP"
fi
"$MMSEQS_BIN" version

echo "== [5/7] Download kinase structures and index"
"$PY" src/data/download_kinases_data.py

echo "== [6/7] Cluster and split (mid, then small: small reads the mid selection)"
"$PY" -m src.data.clustering
for S in mid small; do
    if [ ! -f "src/data/curated/$S/split_assignments.json" ]; then
        "$PY" -m src.data.split_assignment --scale "$S"
    fi
done

echo "== [7/7] Generate MSAs and curate chains (mid, then small)"
for S in mid small; do
    "$PY" -m src.data.curate_mid --out "src/data/curated/$S" --allow-download
done

echo "== Done $(date -Iseconds)"
