# ProteinDex1: kinase fine-tuning of OpenFold2

Pilot feasibility study: fine-tuning the OpenFold2 model (checkpoint `finetuning_no_templ_ptm_1`) on protein kinase structures. This repository publishes the data pipeline and the training entry point only. No results are reported here.

## Status

- Data curation (`mid` scale, 633 chains) and the cluster-based split are prepared.
- Training and evaluation have not been run yet.

## Repository layout

```
src/data/
  download_kinases_data.py   # fetch kinase mmCIF files and index (step 1)
  preprocessing.py           # shared parsing, MSA and cache helpers
  clustering.py              # MMseqs2 clustering (step 2)
  split_assignment.py        # cluster-based train/val/test split (step 3)
  curate_mid.py              # MSA generation and curation (step 4)
  split_config.json          # split parameters (cutoff, seed, identity)
src/train/
  train_openfold.py          # OpenFold fine-tuning entry point
  param_count.py             # parameter counts for the base model
src/paper/
  paired_plot.py             # paired per-cluster dot plots
  paper.tex, mybib.bib, ...  # paper sources: local only, not published
src/resources/
  openfold_params/           # LICENSE and README.txt only (local); checkpoints must be downloaded
.gitignore
requirements.txt
```

Raw data, generated data, checkpoints, the MMseqs2 binary and training outputs are not in the repository. They are regenerated locally, as described below.

## Setup

Requires Python 3.10. Run all commands from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` pins plain `torch==2.5.1` (no local CPU or CUDA suffix). The CPU build was used locally; install the CUDA or CPU build that suits the machine [VERIFY: CUDA/CPU index URL] before the rest of the requirements.

### OpenFold

Training imports the upstream OpenFold package, which is not installed from PyPI and is not included in this repository. Clone upstream OpenFold into `openfold/` and check out the commit this repository records for it (`be2ec1841f16c966c65ae0e7599ebbadc725757d`):

```bash
git clone https://github.com/aqlaboratory/openfold openfold
cd openfold && git checkout be2ec1841f16c966c65ae0e7599ebbadc725757d && cd ..
```

OpenFold's own dependencies must also be installed [VERIFY: which ones beyond requirements.txt]. Scripts use `PYTHONPATH=openfold`.

### MMseqs2

Clustering needs the `mmseqs` binary. Place it at `tools/mmseqs/bin/mmseqs` (default path) or pass its location explicitly.

- `src/data/clustering.py` checks the given path first and falls back to `mmseqs` on `PATH` (`shutil.which`) when the default is used.
- `src/data/preprocessing.py` defaults to `DEFAULT_MMSEQS_BIN`, which is `tools/mmseqs/bin/mmseqs` under the repository root, with no `PATH` fallback.

### Base checkpoint

The base model is expected at `openfold/resources/openfold_params/finetuning_no_templ_ptm_1.pt`. Download it with the OpenFold script `openfold/scripts/download_openfold_params.sh` (present at the pinned commit). The checkpoint is a `.pt` file, not `.npz`.

## Regenerating the data

Data is regenerated in this order. Each step writes into `src/data/`.

1. Download kinase structures and index:
   ```bash
   python src/data/download_kinases_data.py
   ```
   Writes `src/data/mmcif_files/`, `src/data/index.json`, `src/data/kinase_ids.txt`, `src/data/failed_ids.txt`.
2. Cluster sequences:
   ```bash
   python -m src.data.clustering
   ```
   Writes `src/data/curated/clustering/`.
3. Assign splits:
   ```bash
   python -m src.data.split_assignment --scale mid
   ```
   `--new-version` is required when the scale's `split_assignments.json` already exists; without it the script aborts (checked in `build_mid` and `build_small`). Pass it to supersede the existing split.
   - pending: the small-scale data in `src/data/curated/small` is from an older split (split-v5) and must be regenerated for split-v7 before it can be used; do not run it until that is done.
4. Generate MSAs and curate chains:
   ```bash
   python -m src.data.curate_mid --out src/data/curated/mid --allow-download
   ```
   - pending: the small-scale data in `src/data/curated/small` is from an older split (split-v5) and must be regenerated for split-v7 before it can be used; do not run it until that is done.

Notes:
- `curate_mid` queries the ColabFold MSA server and waits 90 s between submissions by default (`--min-interval`). The `mid` run of 633 chains therefore takes at least about 16 h (633 × 90 s) [VERIFY: measured runtime].
- `--allow-download` is required for network access; it is off by default.

## Training

```bash
PYTHONPATH=openfold python src/train/train_openfold.py \
  <train_data_dir> <train_alignment_dir> <template_mmcif_dir> [output_dir] <max_template_date> \
  --config_preset finetuning_no_templ_ptm \
  --resume_from_ckpt openfold/resources/openfold_params/finetuning_no_templ_ptm_1.pt \
  --resume_model_weights_only true \
  [VERIFY: remaining flags for the pilot run]
```

- Output goes to `src/train/outputs/` unless an output directory is given as the optional fourth positional argument.
- The script uses PyTorch Lightning, Weights & Biases (`--wandb`) and optionally DeepSpeed (`--deepspeed_config_path`).

Parameter counts for the base model:

```bash
PYTHONPATH=openfold python src/train/param_count.py
```

## Licence

License: TBD by the King.
