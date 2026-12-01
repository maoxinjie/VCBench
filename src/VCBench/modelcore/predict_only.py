#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable

import anndata as ad
import hydra
import lightning as L
import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig, OmegaConf
from pandas.api.types import is_bool_dtype
from torch.utils.data import DataLoader

from VCBench.data.collate import inference_collate
from VCBench.data.datasets.inference_dataset import scInferenceDataset


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run VCBench prediction only and export predicted expression as h5ad/csv."
    )
    parser.add_argument("--checkpoint", required=True, help="Path to a Lightning checkpoint (.ckpt).")
    parser.add_argument(
        "--target-h5ad",
        required=True,
        help="Target h5ad containing perturbation rows to predict.",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Optional Hydra config.yaml path. If omitted, infer from checkpoint run directory.",
    )
    parser.add_argument(
        "--output-h5ad",
        default=None,
        help="Optional output h5ad path. Defaults to <target>.predictions.h5ad.",
    )
    parser.add_argument(
        "--output-csv",
        default=None,
        help="Optional output csv path. If set, writes a cell-by-gene expression matrix.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override inference batch size. Defaults to cfg.data.test_batch_size.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="Number of dataloader workers for prediction.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Prediction device.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed used for deterministic control sampling in inference dataset.",
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="Optional debug limit on number of batches to predict.",
    )
    parser.add_argument(
        "--split-key",
        default=None,
        help="Optional obs column used to subset perturbation rows, e.g. split_vcbench_exp01_pert_stratified_fold0.",
    )
    parser.add_argument(
        "--subset",
        default="all",
        choices=["all", "train", "val", "test"],
        help="Which rows from --split-key to export predictions for. Controls are sourced separately.",
    )
    return parser


def infer_config_path(checkpoint_path: Path) -> Path:
    candidates: list[Path] = []
    if checkpoint_path.parent.name == "checkpoints":
        candidates.append(checkpoint_path.parent.parent / ".hydra" / "config.yaml")
    for parent in checkpoint_path.parents:
        candidates.append(parent / ".hydra" / "config.yaml")
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Could not infer Hydra config.yaml from checkpoint: {checkpoint_path}. "
        "Pass --config explicitly."
    )


def choose_device(device_arg: str) -> torch.device:
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda was requested but CUDA is not available.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def derive_control_mask(adata: ad.AnnData, data_cfg: DictConfig) -> pd.Series:
    control_val = str(data_cfg.control_val)
    if control_val in adata.obs.columns and is_bool_dtype(adata.obs[control_val]):
        return adata.obs[control_val].astype(bool)

    def _as_str(col_name: str | None) -> pd.Series:
        if col_name is None or col_name not in adata.obs.columns:
            return pd.Series([""] * adata.n_obs, index=adata.obs.index)
        return adata.obs[col_name].astype(str).fillna("")

    cols = [_as_str(data_cfg.get("gene_key")), _as_str(data_cfg.get("drug_key"))]
    cols.extend([_as_str(data_cfg.get("env_key")), _as_str(data_cfg.get("crispr_key"))])
    mask = pd.Series(True, index=adata.obs.index)
    for col in cols:
        mask &= col.isin(["", control_val])
    return mask


def align_to_gene_axis(adata: ad.AnnData, gene_names: Iterable[str]) -> ad.AnnData:
    gene_names = list(gene_names)
    missing = [gene for gene in gene_names if gene not in adata.var_names]
    if missing:
        preview = ", ".join(missing[:10])
        raise ValueError(
            f"Target h5ad is missing {len(missing)} training genes. "
            f"First missing genes: {preview}"
        )
    return adata[:, gene_names].copy()


def make_reuse_transform(transform_obj):
    def _factory(obs_df):
        return transform_obj

    return _factory


def collect_training_controls(datamodule, gene_names: Iterable[str]) -> ad.AnnData:
    gene_names = list(gene_names)
    if datamodule.use_mix_pert:
        control_mask = datamodule.adata.obs[datamodule.control_val].astype(bool)
    else:
        control_mask = datamodule.adata.obs[datamodule.pert_key].astype(str) == str(datamodule.control_val)
    return datamodule.adata[control_mask, gene_names].copy()


def instantiate_training_datamodule(cfg: DictConfig, share_transform_obs: bool | None = None):
    data_cfg = OmegaConf.create(OmegaConf.to_container(cfg.data, resolve=True))
    OmegaConf.set_struct(data_cfg, False)
    if share_transform_obs is not None:
        OmegaConf.update(data_cfg, "share_transform_obs", share_transform_obs, merge=False)
    if "transform" in data_cfg and data_cfg.transform is not None:
        OmegaConf.update(data_cfg, "transform.gene_key", data_cfg.get("gene_key"), merge=False)
        OmegaConf.update(data_cfg, "transform.drug_key", data_cfg.get("drug_key"), merge=False)
        OmegaConf.update(data_cfg, "transform.env_key", data_cfg.get("env_key"), merge=False)
        OmegaConf.update(data_cfg, "transform.crispr_key", data_cfg.get("crispr_key"), merge=False)
        OmegaConf.update(data_cfg, "transform.cov_keys", data_cfg.get("cov_keys"), merge=False)
        OmegaConf.update(
            data_cfg,
            "transform.comb_delim",
            data_cfg.get("perturbation_combination_delimiter"),
            merge=False,
        )

        data_path = Path(str(data_cfg.get("data_path"))).resolve()
        search_dirs = [data_path.parent, data_path.parent.parent]

        drug_map_path = data_cfg.transform.get("drug_map_path")
        if not drug_map_path or str(drug_map_path).lower() in {"none", "null", ""}:
            for search_dir in search_dirs:
                candidate = search_dir / "SMILES_pert_features.pt"
                if candidate.exists():
                    OmegaConf.update(data_cfg, "transform.drug_map_path", str(candidate), merge=False)
                    break

        gene_map_path = data_cfg.transform.get("gene_map_path")
        if not gene_map_path or str(gene_map_path).lower() in {"none", "null", ""}:
            found_gene_map = False
            for filename in ("ESM_pert_features.pt", "gene_pert_features.pt"):
                for search_dir in search_dirs:
                    candidate = search_dir / filename
                    if candidate.exists():
                        OmegaConf.update(data_cfg, "transform.gene_map_path", str(candidate), merge=False)
                        found_gene_map = True
                        break
                if found_gene_map:
                    break
    if "paths" in cfg and "output_dir" in cfg.paths:
        OmegaConf.update(data_cfg, "evaluation.save_dir", str(Path(cfg.paths.output_dir) / "evaluation"), merge=False)
    return hydra.utils.instantiate(data_cfg, seed=cfg.get("seed"))


def load_model(cfg: DictConfig, checkpoint_path: Path, datamodule):
    model_cls = hydra.utils.get_class(cfg.model._target_)
    model = model_cls.load_from_checkpoint(str(checkpoint_path), datamodule=datamodule, map_location="cpu")
    model.eval()
    return model


def is_checkpoint_shape_mismatch(exc: RuntimeError) -> bool:
    text = str(exc)
    return "size mismatch" in text or "shape" in text


def load_model_with_compatible_datamodule(cfg: DictConfig, checkpoint_path: Path):
    datamodule = instantiate_training_datamodule(cfg, share_transform_obs=True)
    try:
        return datamodule, load_model(cfg, checkpoint_path, datamodule)
    except RuntimeError as exc:
        if not is_checkpoint_shape_mismatch(exc):
            raise
        print(
            "Checkpoint shape mismatch with shared transform maps; "
            "retrying prediction with legacy per-dataset transform maps.",
            file=sys.stderr,
        )
        legacy_datamodule = instantiate_training_datamodule(cfg, share_transform_obs=False)
        return legacy_datamodule, load_model(cfg, checkpoint_path, legacy_datamodule)


def build_prediction_dataset(
    cfg: DictConfig,
    datamodule,
    target_h5ad: Path,
    split_key: str | None = None,
    subset: str = "all",
) -> tuple[scInferenceDataset, np.ndarray]:
    target_adata = ad.read_h5ad(target_h5ad)
    train_gene_names = np.asarray(datamodule.train_dataset.get_gene_names())
    target_adata = align_to_gene_axis(target_adata, train_gene_names)

    if split_key is not None:
        if split_key not in target_adata.obs.columns:
            raise KeyError(
                f"split_key '{split_key}' not found in target adata.obs. "
                f"Available columns: {list(target_adata.obs.columns)}"
            )
        split_series = target_adata.obs[split_key].astype(str)
    else:
        split_series = None

    control_mask = derive_control_mask(target_adata, cfg.data)
    pert_mask = ~control_mask
    if split_series is not None and subset != "all":
        pert_mask = pert_mask & (split_series == subset)

    pert_adata = target_adata[pert_mask].copy()
    control_adata = target_adata[control_mask].copy()

    if pert_adata.n_obs == 0:
        raise ValueError(
            f"No perturbed rows found in target h5ad for split_key={split_key!r}, subset={subset!r}."
        )
    if control_adata.n_obs == 0:
        control_adata = collect_training_controls(datamodule, train_gene_names)
        if control_adata.n_obs == 0:
            raise ValueError("No controls found in target h5ad or training datamodule.")

    dataset = scInferenceDataset(
        pert_adata=pert_adata,
        control_adata=control_adata,
        transform=make_reuse_transform(datamodule.train_dataset.transform),
        pert_key=datamodule.pert_key,
        gene_key=datamodule.gene_key,
        drug_key=datamodule.drug_key,
        env_key=datamodule.env_key,
        crispr_key=datamodule.crispr_key,
        use_mix_pert=datamodule.use_mix_pert,
        cov_keys=datamodule.cov_keys,
        embedding_key=datamodule.embedding_key,
        raw_counts_key=datamodule.raw_counts_key,
        cell_set_len=datamodule.cell_set_len,
        add_keys=datamodule.add_keys,
        cellclass_mask_dict=datamodule.cellclass_mask_dict,
        mask_type=datamodule.mask_type,
    )
    return dataset, train_gene_names


def run_prediction(
    model,
    dataset: scInferenceDataset,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    max_batches: int | None,
) -> tuple[np.ndarray, pd.DataFrame]:
    if dataset.cell_set_len:
        batch_size = 1

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        collate_fn=inference_collate(),
    )

    preds: list[np.ndarray] = []
    obs_parts: list[pd.DataFrame] = []

    model = model.to(device)
    with torch.no_grad():
        for batch_idx, data_tuple in enumerate(loader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            batch, obs_df = model.transfer_batch_to_device(data_tuple, device, 0)
            pred = model.predict(batch)
            if hasattr(model, "_ensure_2d"):
                pred = model._ensure_2d(pred)
            pred_np = pred.detach().cpu().numpy() if isinstance(pred, torch.Tensor) else np.asarray(pred)
            preds.append(pred_np)
            obs_parts.append(obs_df.copy())

    if not preds:
        raise ValueError("Prediction loop produced no batches.")
    return np.concatenate(preds, axis=0), pd.concat(obs_parts)


def build_prediction_adata(
    pred_matrix: np.ndarray,
    pred_obs: pd.DataFrame,
    gene_names: np.ndarray,
    checkpoint_path: Path,
    config_path: Path,
    target_h5ad: Path,
) -> ad.AnnData:
    pred_adata = ad.AnnData(
        X=pred_matrix,
        obs=pred_obs.copy(),
        var=pd.DataFrame(index=gene_names),
    )
    pred_adata.obs_names_make_unique()
    pred_adata.uns["predict_only"] = {
        "checkpoint": str(checkpoint_path),
        "config": str(config_path),
        "target_h5ad": str(target_h5ad),
    }
    return pred_adata


def save_prediction_csv(pred_adata: ad.AnnData, output_csv: Path) -> None:
    matrix = pred_adata.X.toarray() if hasattr(pred_adata.X, "toarray") else np.asarray(pred_adata.X)
    expr_df = pd.DataFrame(
        matrix,
        index=pred_adata.obs_names.astype(str),
        columns=pred_adata.var_names.astype(str),
    )
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    expr_df.to_csv(output_csv, index_label="cell_name")


def main() -> None:
    args = build_parser().parse_args()
    checkpoint_path = Path(args.checkpoint).resolve()
    target_h5ad = Path(args.target_h5ad).resolve()
    config_path = Path(args.config).resolve() if args.config else infer_config_path(checkpoint_path)
    output_h5ad = Path(args.output_h5ad).resolve() if args.output_h5ad else target_h5ad.with_suffix(".predictions.h5ad")
    output_csv = Path(args.output_csv).resolve() if args.output_csv else None

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if not target_h5ad.exists():
        raise FileNotFoundError(f"Target h5ad not found: {target_h5ad}")
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    cfg = OmegaConf.load(config_path)
    run_output_dir = checkpoint_path.parent.parent / "predict_only_outputs"
    if "paths" not in cfg:
        cfg.paths = {}
    OmegaConf.update(cfg, "paths.output_dir", str(run_output_dir), merge=False)
    OmegaConf.update(cfg, "paths.log_dir", str(run_output_dir / "logs"), merge=False)
    OmegaConf.update(cfg, "data.train_num_workers", 0, merge=False)
    OmegaConf.update(cfg, "data.val_num_workers", 0, merge=False)
    OmegaConf.update(cfg, "data.test_num_workers", 0, merge=False)

    seed = cfg.get("seed") if cfg.get("seed") is not None else args.seed
    L.seed_everything(seed, workers=True)

    device = choose_device(args.device)
    datamodule, model = load_model_with_compatible_datamodule(cfg, checkpoint_path)

    dataset, gene_names = build_prediction_dataset(
        cfg,
        datamodule,
        target_h5ad,
        split_key=args.split_key,
        subset=args.subset,
    )
    pred_matrix, pred_obs = run_prediction(
        model=model,
        dataset=dataset,
        batch_size=args.batch_size or int(cfg.data.test_batch_size),
        num_workers=args.num_workers,
        device=device,
        max_batches=args.max_batches,
    )

    pred_adata = build_prediction_adata(
        pred_matrix=pred_matrix,
        pred_obs=pred_obs,
        gene_names=gene_names,
        checkpoint_path=checkpoint_path,
        config_path=config_path,
        target_h5ad=target_h5ad,
    )

    output_h5ad.parent.mkdir(parents=True, exist_ok=True)
    pred_adata.write(output_h5ad)
    if output_csv is not None:
        save_prediction_csv(pred_adata, output_csv)

    print(f"saved_h5ad: {output_h5ad}")
    if output_csv is not None:
        print(f"saved_csv: {output_csv}")
    print(f"predicted_cells: {pred_adata.n_obs}")
    print(f"predicted_genes: {pred_adata.n_vars}")


if __name__ == "__main__":
    main()
