# VCBench

**VCBench: Benchmarking virtual cell models for in-the-wild perturbation response**

[Demo website](https://maoxinjie.github.io/VCBench-demo/) ·
[Demo source](https://github.com/maoxinjie/VCBench-demo) ·
[Paper (arXiv)](https://arxiv.org/abs/2604.27646) ·
[Citation](#citation)

VCBench evaluates how virtual cell models predict perturbation responses beyond
the biological conditions represented during training. The benchmark covers
unseen cell lines and donors, genetic and chemical perturbations, and transfer
across studies.

This repository provides the shared model implementations, data interfaces,
training and prediction workflows, and evaluation backend used in VCBench.
Experiments use Hydra configurations with CSV or Weights & Biases (W&B) logging.
The [demo website](https://maoxinjie.github.io/VCBench-demo/) presents the
benchmark design, figures, and result summaries; its source is maintained in
[VCBench-demo](https://github.com/maoxinjie/VCBench-demo).

The current code includes a built-in, version-pinned `cell_eval` backend,
context-aware evaluation, and the shared runtime updates for data handling,
control representations, and checkpoint recovery. See the
[built-in evaluation guide](docs/CELL_EVAL_INTEGRATION.md) for the evaluation
contract and source provenance.

---

## 1. Environment Setup

`vcbench.yml` is intended for Linux x86_64 GPU reproduction. For other
platforms, use it as a reference dependency list and adjust packages as needed.

On a Linux GPU machine, run the following commands in the project root:

```bash
conda env create -f ./vcbench.yml
conda activate vcbench
pip install torch-scatter==2.1.2 -f https://data.pyg.org/whl/torch-2.8.0+cu128.html
pip install -e .
```

Configure W&B before running sweeps:

```bash
wandb login
```

---

## 2. Core Project Structure

```text
VCBench/
├── src/VCBench/
│   ├── _vendor/cell_eval/       # Built-in cell-eval 0.6.6-compatible source
│   ├── analysis/benchmarks/     # Evaluation adapters and aggregation
│   ├── configs/                 # Hydra configs
│   │   └── model/               # Per-model config files
│   ├── modelcore/
│   │   ├── models/              # Model implementations and registration
│   │   └── train.py             # Training entrypoint (Hydra + CLI overrides)
│   └── data/                    # Data and dataset construction logic
├── sweep/                       # W&B sweep configs
├── NEW_MODEL_INTEGRATION.md     # Detailed guide for integrating new models
└── RUN_TUTORIAL.md              # Reproducible experiment running tutorial
```

### 2.1 Built-in cell-eval backend

`cell_eval` is the default evaluation backend. Its source is included in this
repository and imported as `VCBench._vendor.cell_eval`; VCBench does not invoke
or require a separately installed `cell-eval` package.

Evaluation follows this path:

```text
PerturbationModel
  -> VCBench.analysis.benchmarks.cell_eval_adapter
  -> VCBench._vendor.cell_eval.MetricsEvaluator
```

Each cell-eval evaluation writes the resolved evaluator module and source
path to its manifest. See the [integration guide](docs/CELL_EVAL_INTEGRATION.md)
for provenance and packaging details. The previous evaluator is available only through the explicit
override `data.evaluation.backend=legacy`.

---

## 3. Data Preparation and Path Configuration

### 3.1 Download Data

Download the following folders from Google Drive and place them under
`./tasks_data/` in the project root:

- `unseen_perts`
- `model_related`

Download link: <https://drive.google.com/drive/folders/1GrPW9x5_npnT7ILwDVsFWvfDIcqaSjdk?usp=drive_link>

### 3.2 Set Data File Paths (Sweep Configs)

The committed sweep configs already use these paths. If you create new sweep
files, use the same layout:

- Norman:

```yaml
./tasks_data/unseen_perts/norman2019_comb_stack.h5ad
```

- Replogle:

```yaml
./tasks_data/unseen_perts/ReplogleWeissman2022_K562_stack_hvg_split.h5ad
```

- Sciplex:

```yaml
./tasks_data/unseen_perts/SrivatsanTrapnell2020_sciplex3_stack_hvg_split.h5ad
```

### 3.3 Set Feature Mapping Paths

- Norman / Replogle: `parameters.data.transform.gene_map_path`

```yaml
./tasks_data/model_related/ESM2_pert_features.pt
```

- Sciplex: `parameters.data.transform.drug_map_path`

```yaml
./tasks_data/model_related/SMILES_pert_features.pt
```

### 3.4 Additional GEARS Configuration

GEARS also needs precomputed `go.csv` and `co-express.csv` directories. Place
them under `./tasks_data/gears_norman` and `./tasks_data/gears_replogle`, then
set `parameters.model.data_path` accordingly:

```yaml
./tasks_data/gears_norman
```

```yaml
./tasks_data/gears_replogle
```

- In `./src/VCBench/configs/model/gears.yaml`, set:

```yaml
gene2go_path: ${paths.data_dir}/model_related/gene2go.pkl
gene_set_path: ${paths.data_dir}/model_related/essential_all_data_pert_genes.pkl
```

### 3.5 Missing Values, `use_mask`, and `control_mask`

VCBench now distinguishes between missing targets and missing control inputs.

Dataset-level behavior is shared across models:

- `pert_cell_counts` and `control_cell_counts` are sanitized with `NaN/Inf -> 0` before tensors are sent to the model.
- The original finite-value pattern is preserved internally.
- When `model.use_mask=true`, missing positions in `pert_cell_counts` are excluded from the training loss.

For models that explicitly encode the control state, VCBench also exposes `control_mask` and an optional model flag:

```yaml
model.use_control_mask: true
```

This tells the model which entries in `control_cell_counts` were originally missing instead of only seeing the zero-filled tensor.

Current status:

- Models with explicit `control_mask` support: `cpa`, `latent_additive`, `biolord`, `prnet`, `state_transition`
- Models that currently only use dataset-level missing-value handling (`NaN -> 0` on control input, plus `use_mask` on targets when available): `linear_additive`, `decoder_only`, `gears`, `scLAMBDA`

Recommendation for proteomics-style data with many missing control values: enable `model.use_control_mask=true` whenever the selected model supports it.

For Biolord, `model.use_control_mask=true` is consumed by the model
implementation. When `use_cell_emb=false`, the gene encoder receives the
zero-filled control expression concatenated with the corresponding
`control_mask`, so the model can distinguish true zero values from originally
missing control entries.

---

## 4. Run Experiments

### 4.1 Use `train.py` (Hydra)

```bash
python src/VCBench/modelcore/train.py \
  data=mix_pert \
  model=latent_additive \
  data.data_path=./tasks_data/unseen_perts/norman2019_comb_stack.h5ad \
  data.transform.gene_map_path=./tasks_data/model_related/ESM2_pert_features.pt \
  'data.cov_keys=[split_category]' \
  'data.result_avg_keys=[split_category]' \
  model.use_control_mask=true \
  train=true \
  test=true
```

Print the composed configuration without loading data or running the model:

```bash
python src/VCBench/modelcore/train.py \
  data=mix_pert \
  model=latent_additive \
  data.data_path=./tasks_data/unseen_perts/norman2019_comb_stack.h5ad \
  data.transform.gene_map_path=./tasks_data/model_related/ESM2_pert_features.pt \
  'data.cov_keys=[split_category]' \
  'data.result_avg_keys=[split_category]' \
  --cfg job
```

### 4.2 Use W&B Sweep

```bash
wandb sweep [yaml_path]
wandb agent [entity/project/sweep_id]
```

You can start with a single trial run:

```bash
wandb agent --count 1 [entity/project/sweep_id]
```

For single-run scripts such as `scripts/biolord.sh`, the default logger is
`csv`; set `VCBENCH_LOGGER=wandb` to log the run to W&B.

---

### 4.3 Prediction-Only Export

Use `src/VCBench/modelcore/predict_only.py` to load an existing checkpoint and
export predictions without running training:

```bash
python src/VCBench/modelcore/predict_only.py \
  --checkpoint /path/to/checkpoints/best.ckpt \
  --target-h5ad /path/to/target.h5ad \
  --split-key split_column_name \
  --subset test \
  --batch-size 300 \
  --device cuda \
  --output-h5ad /path/to/test_predictions.h5ad \
  --output-csv /path/to/test_predictions.csv
```

If the checkpoint has been moved away from its original run directory, pass
`--config /path/to/config.yaml` to supply the matching Hydra configuration.

The `.h5ad` output keeps the prediction matrix plus observation metadata. The
CSV output is a cell-by-gene expression matrix only:

```text
cell_name,GENE_A,GENE_B,GENE_C
cell_001,0.12,0.34,0.56
cell_002,0.23,0.45,0.67
```

CSV metadata columns such as `sample_id`, `cell_line`, perturbation labels, and
split labels are intentionally omitted. Use the `.h5ad` output when those
metadata fields are needed.

---

## 5. Integrating a New Model (Minimal Viable Flow)

Goal: make your model callable by both `train.py` and `wandb sweep`, with end-to-end train/validation/test support.

### Step 1: Add Model Code

Create `src/VCBench/modelcore/models/<your_model>.py`. It is recommended to inherit from `PerturbationModel` and implement:

- `forward(...)`
- `training_step(...)`
- `validation_step(...)`
- `predict(...)`

Recommended base-class utilities to reuse:

- `auto_mse(...)` (loss)
- `_get_mask(batch)` (mask logic)

Reference implementations:

- `src/VCBench/modelcore/models/linear_additive.py`
- `src/VCBench/modelcore/models/latent_additive.py`

### Step 2: Add Model Config

Create `src/VCBench/configs/model/<your_model>.yaml`, for example:

```yaml
_target_: VCBench.modelcore.models.YourModel

use_cell_emb: false
use_mask: true
lr: 1e-4
wd: 1e-6
lr_scheduler_mode: onecycle
```

Notes:

- `_target_` must point to the correct Python class.
- YAML argument names should match your `__init__` signature.

### Step 3: Register the Model

Add the import in `src/VCBench/modelcore/models/__init__.py`:

```python
from .your_model import YourModel
```

### Step 4: Update `train.py` Mapping for New Sweep Arguments

`train.py` currently uses a hybrid mechanism (`argparse + Hydra overrides`). If you add a new argument like `model.foo`:

1. Add it in `_build_arg_parser()`:

```text
--model.foo
```

2. Add mapping in `_apply_cli_overrides()`:

```text
"model_foo": "model.foo"
```

Otherwise, sweep arguments may not be applied correctly.

### Step 5: Minimal Validation Sequence

```bash
# 1) Config check only
python src/VCBench/modelcore/train.py model=<your_model> --cfg job

# 2) One epoch
python src/VCBench/modelcore/train.py model=<your_model> trainer.min_epochs=0 trainer.max_epochs=1 train=true test=false

# 3) Train + test
python src/VCBench/modelcore/train.py model=<your_model> train=true test=true
```

---

## 6. Common Troubleshooting

- `_target_` class not found: check YAML path, class name, and registration in `models/__init__.py`.
- Missing batch fields during training: align with the existing batch protocol (for example, `pert_cell_counts` and `control_cell_counts`).
- Sweep arguments not taking effect: verify parser and mapping in `train.py` include your new arguments.
- Covariate dimension mismatch: check consistency between `use_covs` and transform settings.

---

## 7. Recommended Practices

- Start with a minimally runnable model, then add complex modules incrementally.
- Reuse base-class mask, scheduler, and logging utilities whenever possible to reduce duplicated code.
- Each time you add a sweep argument, update the `train.py` mapping to avoid no-op runs.

---

## 8. Related Documents

- [NEW_MODEL_INTEGRATION.md](NEW_MODEL_INTEGRATION.md): full guide for integrating new models.
- [RUN_TUTORIAL.md](RUN_TUTORIAL.md): data preparation and experiment running guide.
- [Cell-eval integration](docs/CELL_EVAL_INTEGRATION.md): built-in evaluation backend and provenance.

---

## Citation

If you use VCBench, its benchmark design, or its code in your research, please
cite our paper:

**Xinjie Mao et al.** *VCBench: Benchmarking virtual cell models for in-the-wild
perturbation response.* arXiv:2604.27646, 2026.
[arXiv](https://arxiv.org/abs/2604.27646) ·
[DOI](https://doi.org/10.48550/arXiv.2604.27646)

```bibtex
@misc{mao2026vcbench,
  title         = {{VCBench}: Benchmarking virtual cell models for in-the-wild perturbation response},
  author        = {Mao, Xinjie and Zhang, Songming and Wen, Qianhong and Wen, Xiangyu and Jin, Kedu and Xu, Sheng and Wu, Hao and Yu, Lang and Li, Yuqiang and Bai, Lei and Liu, Qi and Ding, Ning and Sun, Siqi and Gao, Zhangyang and Chen, Shuizhou},
  year          = {2026},
  eprint        = {2604.27646},
  archivePrefix = {arXiv},
  primaryClass  = {q-bio.CB},
  doi           = {10.48550/arXiv.2604.27646},
  url           = {https://arxiv.org/abs/2604.27646}
}
```

## Acknowledgements

VCBench builds on [PerturBench](https://github.com/altoslabs/perturbench).
Please also acknowledge and cite PerturBench when using its underlying
framework components:

```bibtex
@article{wu2025perturbench,
  title={Perturbench: Benchmarking machine learning models for cellular perturbation analysis},
  author={Wu, Yan and Wershof, Esther and Schmon, Sebastian M and Nassar, Marcel and Osi{\'n}ski, B{\l}a{\.z}ej and Eksi, Ridvan and Yan, Zichao and Stark, Rory and Zhang, Kun and Graepel, Thore},
  journal={arXiv preprint arXiv:2408.10609},
  year={2024}
}
```

The built-in evaluation backend incorporates MIT-licensed source from
[Arc Institute's cell-eval](https://github.com/ArcInstitute/cell-eval).
See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for attribution and
[the integration guide](docs/CELL_EVAL_INTEGRATION.md) for the pinned version
and source record.
