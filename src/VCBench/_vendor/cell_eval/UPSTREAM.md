# Vendored cell-eval source

VCBench includes the Python source from the official `cell-eval` 0.6.6 wheel
under the private namespace `VCBench._vendor.cell_eval`.

- Upstream project: <https://github.com/ArcInstitute/cell-eval>
- Source artifact: `cell_eval-0.6.6-py3-none-any.whl`
- Source SHA256: `fcf72a07fb08c696695d678b29b027807460bcf91bce831eb055360d997e29d4`
- License: MIT; retained in `LICENSE`
- Vendored on: 2026-08-11

Local source changes are limited to namespace relocation:

- `_evaluator.py` imports `guess_is_lognorm` with a package-relative import.
- `_cli/_run.py` imports `MetricsEvaluator` and
  `split_anndata_on_celltype` with package-relative imports.
- `_version.py` provides the vendored source version, `__init__.py` exports it,
  and `_cli/_baseline.py`, `_cli/_prep.py`, `_cli/_run.py`, and
  `_cli/_score.py` read it instead of querying an installed `cell_eval`
  distribution.

The separately installed `cell-eval==0.6.6` distribution is not used by the
VCBench evaluation backend and is not a VCBench dependency. Numerical source
alignment was performed in an isolated development environment; that reference
worker is not part of the release package.
