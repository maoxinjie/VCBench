import torch
import torch.nn.functional as F
import lightning as L

from ..nn.mlp import MLP
from .base import PerturbationModel
from ..nn import MixedPerturbationEncoder


class BiolordStar(PerturbationModel):
    """
    VCBench-adapted BioLORD.

    The official BioLORD model represents each cell with an unknown latent code
    plus known attribute latents before decoding expression. VCBench predicts
    held-out perturbation rows, so unseen samples cannot have trained per-cell
    latent embeddings. This adapter uses the matched control expression as an
    encoder for the unknown latent code, while perturbations and covariates are
    kept as known attribute latents.
    """

    def __init__(
        self,
        n_layers: int = 2,
        encoder_width: int = 128,
        latent_dim: int = 32,
        penalty_weight: float = 10000.0,
        noise: float = 0.1,
        use_cell_emb: bool=False,
        lr: float | None = None,
        wd: float | None = None,
        lr_scheduler_freq: int | None = None,
        lr_scheduler_interval: str | None = None,
        lr_scheduler_patience: int | None = None,
        lr_scheduler_factor: float | None = None,
        lr_scheduler_mode: str | None = None,
        lr_scheduler_max_lr: float | None = None,
        lr_scheduler_total_steps: int | None = None,
        dropout: float | None = None,
        softplus_output: bool = True,
        counterfactual_recon_weight: float = 1.0,
        autoencoding_recon_weight: float = 0.0,
        residual_control_skip: bool = False,
        residual_delta_uses_basal: bool = True,
        n_total_covariates: int | None = None,
        use_mask: bool = False,  # Unified mask switch for training loss and evaluation
        use_control_mask: bool = False,  # Include observed-control mask as model input when controls are incomplete
        use_covs: bool = False,  # Unified covariate usage parameter
        datamodule: L.LightningDataModule | None = None,
        **kwargs,
    ):
        """
        The constructor for the BiolordStar class.

        Args:
            n_genes: Number of genes to use for prediction
            n_perts: Number of perturbations in the dataset
                (not including controls)
            n_layers: Number of layers in the encoder/decoder
            encoder_width: Width of the hidden layers in the encoder/decoder
            latent_dim: Dimension of the latent space
            lr: Learning rate
            wd: Weight decay
            lr_scheduler_freq: How often the learning rate scheduler checks
                val_loss
            lr_scheduler_interval: Whether the learning rate scheduler checks
                every epoch or step
            lr_scheduler_patience: Learning rate scheduler patience
            lr_scheduler_factor: Factor by which to reduce learning rate when
                learning rate scheduler triggers
            lr_scheduler_mode: Learning rate scheduler mode ("plateau", "onecycle", "step")
            lr_scheduler_max_lr: Maximum learning rate for OneCycleLR
            lr_scheduler_total_steps: Total training steps for OneCycleLR
            dropout: Dropout rate or None for no dropout.
            softplus_output: Whether to apply a softplus activation to the
                output of the decoder to enforce non-negativity
            datamodule: The datamodule used to train the model
        """
        super(BiolordStar, self).__init__(
            datamodule=datamodule,
            lr=lr,
            wd=wd,
            lr_scheduler_interval=lr_scheduler_interval,
            lr_scheduler_freq=lr_scheduler_freq,
            lr_scheduler_patience=lr_scheduler_patience,
            lr_scheduler_factor=lr_scheduler_factor,
            lr_scheduler_mode=lr_scheduler_mode,
            lr_scheduler_max_lr=lr_scheduler_max_lr,
            lr_scheduler_total_steps=lr_scheduler_total_steps,
            use_mask=use_mask,  # Pass use_mask to base class
            use_control_mask=use_control_mask,
        )
        # Auto-configure covariate usage based on data transform's use_covs setting or parameter
        if hasattr(datamodule.train_dataset.transform, 'use_covs') and datamodule.train_dataset.transform.use_covs:
            # If data transform enables covariates, automatically enable covariate injection
            use_covs = True

        self.use_covs = use_covs
        self.use_cell_emb=use_cell_emb
        self.latent_dim = latent_dim
        self.save_hyperparameters(ignore=["datamodule"])

        control_input_dim = self._control_input_dim(use_cell_emb)
        n_total_covariates = datamodule.train_dataset.transform.n_total_covs
        self.n_perts = datamodule.train_dataset.transform.n_perts

        decoder_input_dim = 3 * latent_dim
        self.covariate_embedding = torch.nn.Parameter(
            torch.randn(latent_dim, n_total_covariates)
        )
        self.unknown_encoder = MLP(
            control_input_dim,
            encoder_width,
            latent_dim,
            n_layers,
            dropout,
        )
        self.decoder = MLP(
            decoder_input_dim, encoder_width, self.n_genes, n_layers, dropout
        )
        self.pert_encoder = MixedPerturbationEncoder(gene_pert_dim=self.gene_pert_dim,
                                                     drug_pert_dim=self.drug_pert_dim,
                                                     env_pert_dim=self.env_pert_dim,
                                                     crispr_pert_dim=self.crispr_pert_dim,
                                                     hidden_dims=[latent_dim]*(n_layers-1) if n_layers>1 else [],
                                                     per_modality_embed_dim=latent_dim,
                                                     final_embed_dim=latent_dim)

        self.penalty_weight = penalty_weight
        self.noise = noise
        self.dropout = dropout
        self.softplus_output = softplus_output
        self.counterfactual_recon_weight = counterfactual_recon_weight
        self.autoencoding_recon_weight = autoencoding_recon_weight
        self.residual_control_skip = residual_control_skip
        self.residual_delta_uses_basal = residual_delta_uses_basal

    def _get_residual_base(self, batch, use_perturbed_input: bool = False) -> torch.Tensor:
        if use_perturbed_input:
            return batch.pert_cell_counts
        return batch.control_cell_counts

    def _get_perturbed_input(self, batch) -> torch.Tensor:
        if self.use_cell_emb:
            return batch.pert_cell_emb

        perturbed_counts = batch.pert_cell_counts
        if not self._control_uses_mask(self.use_cell_emb):
            return perturbed_counts

        perturbed_mask = getattr(batch, "mask", None)
        if perturbed_mask is None:
            perturbed_mask = torch.ones_like(perturbed_counts)
        else:
            perturbed_mask = perturbed_mask.to(
                device=perturbed_counts.device,
                dtype=perturbed_counts.dtype,
            )
        return torch.cat([perturbed_counts, perturbed_mask], dim=-1)

    def encode_covariates(self, covariates, like: torch.Tensor) -> torch.Tensor:
        if self.use_covs and covariates and any(cov is not None and len(cov) > 0 for cov in covariates.values()):
            cov_tensors = [cov for cov in covariates.values() if cov is not None and len(cov) > 0]
            if cov_tensors:
                merged_cov = torch.cat(cov_tensors, dim=1).to(device=like.device, dtype=like.dtype)
                return (self.covariate_embedding.to(device=like.device, dtype=like.dtype) @ merged_cov.T).T

        return torch.zeros(like.shape[0], self.latent_dim, device=like.device, dtype=like.dtype)

    def encode_latents(self, input_expression: torch.Tensor, batch, add_noise: bool = True):
        covariates = {cov_key: batch[cov_key] for cov_key in self.cov_keys}
        unknown_latent = self.unknown_encoder(input_expression)
        if add_noise:
            unknown_latent = unknown_latent + self.noise * torch.randn_like(unknown_latent)

        perturbation_latent = self.pert_encoder(batch)
        covariate_latent = self.encode_covariates(covariates, unknown_latent)
        return unknown_latent, perturbation_latent, covariate_latent

    def forward(
        self,
        input_expression: torch.Tensor,
        batch,
        add_noise: bool = True,
        residual_base: torch.Tensor | None = None,
    ):
        """
        Forward pass: predict perturbed expression from unknown + known attributes.
        """
        unknown_latent, perturbation_latent, covariate_latent = self.encode_latents(
            input_expression,
            batch,
            add_noise=add_noise,
        )
        decoder_unknown_latent = unknown_latent
        if self.residual_control_skip and not self.residual_delta_uses_basal:
            decoder_unknown_latent = torch.zeros_like(unknown_latent)
        decoder_input = torch.cat(
            [
                decoder_unknown_latent,
                perturbation_latent,
                covariate_latent,
            ],
            dim=-1,
        )

        predicted_perturbed_expression = self.decoder(decoder_input)

        if self.softplus_output:
            predicted_perturbed_expression = F.softplus(predicted_perturbed_expression)
        if self.residual_control_skip and residual_base is not None:
            residual_base = residual_base.to(
                device=predicted_perturbed_expression.device,
                dtype=predicted_perturbed_expression.dtype,
            )
            predicted_perturbed_expression = residual_base + predicted_perturbed_expression
        return predicted_perturbed_expression, unknown_latent.pow(2).mean()

    def _compute_prediction_loss(
        self,
        batch,
        use_perturbed_input: bool,
        add_noise: bool,
    ):
        observed_perturbed_expression = batch.pert_cell_counts
        if use_perturbed_input:
            input_expression = self._get_perturbed_input(batch)
        else:
            input_expression = self._get_control_input(batch, use_cell_emb=self.use_cell_emb)

        residual_base = None
        if self.residual_control_skip:
            residual_base = self._get_residual_base(
                batch,
                use_perturbed_input=use_perturbed_input,
            )

        predicted_perturbed_expression, penalty = self.forward(
            input_expression,
            batch,
            add_noise=add_noise,
            residual_base=residual_base,
        )
        mask = self._get_mask(batch)
        recon_loss = self.auto_mse(
            predicted_perturbed_expression,
            observed_perturbed_expression,
            mask,
        )
        return recon_loss, penalty

    def training_step(self, batch, batch_idx: int):
        # Train the same counterfactual path used at prediction time:
        # matched control expression -> perturbation delta -> perturbed expression.
        cf_recon_loss, cf_penalty = self._compute_prediction_loss(
            batch,
            use_perturbed_input=False,
            add_noise=True,
        )
        cf_loss = cf_recon_loss + self.penalty_weight * cf_penalty

        if self.autoencoding_recon_weight > 0:
            ae_recon_loss, ae_penalty = self._compute_prediction_loss(
                batch,
                use_perturbed_input=True,
                add_noise=True,
            )
            ae_loss = ae_recon_loss + self.penalty_weight * ae_penalty
        else:
            ae_recon_loss = torch.zeros_like(cf_recon_loss)
            ae_penalty = torch.zeros_like(cf_penalty)
            ae_loss = torch.zeros_like(cf_loss)

        total_loss = (
            self.counterfactual_recon_weight * cf_loss
            + self.autoencoding_recon_weight * ae_loss
        )

        # Log both reconstruction loss and total loss (with penalty)
        self.log("train_recon_loss", cf_recon_loss, prog_bar=True, logger=True, batch_size=len(batch), on_step=True, on_epoch=True)
        self.log("train_counterfactual_recon_loss", cf_recon_loss, prog_bar=False, logger=True, batch_size=len(batch), on_step=True, on_epoch=True)
        self.log("train_autoencoding_recon_loss", ae_recon_loss, prog_bar=False, logger=True, batch_size=len(batch), on_step=True, on_epoch=True)
        self.log("train_unknown_penalty", cf_penalty, prog_bar=False, logger=True, batch_size=len(batch), on_step=True, on_epoch=True)
        self.log("train_autoencoding_unknown_penalty", ae_penalty, prog_bar=False, logger=True, batch_size=len(batch), on_step=True, on_epoch=True)
        self.log("train_penalty_term", self.penalty_weight * cf_penalty, prog_bar=False, logger=True, batch_size=len(batch), on_step=True, on_epoch=True)
        self.log("train_loss", total_loss, prog_bar=True, logger=True, batch_size=len(batch), on_step=True, on_epoch=True)
        return total_loss

    def validation_step(self, data_tuple, batch_idx: int):
        batch,_=data_tuple
        cf_recon_loss, cf_penalty = self._compute_prediction_loss(
            batch,
            use_perturbed_input=False,
            add_noise=False,
        )

        if self.autoencoding_recon_weight > 0:
            ae_recon_loss, ae_penalty = self._compute_prediction_loss(
                batch,
                use_perturbed_input=True,
                add_noise=False,
            )
            ae_loss = ae_recon_loss + self.penalty_weight * ae_penalty
        else:
            ae_recon_loss = torch.zeros_like(cf_recon_loss)
            ae_penalty = torch.zeros_like(cf_penalty)
            ae_loss = torch.zeros_like(cf_recon_loss)

        cf_loss = cf_recon_loss + self.penalty_weight * cf_penalty
        val_loss = (
            self.counterfactual_recon_weight * cf_loss
            + self.autoencoding_recon_weight * ae_loss
        )

        # Log both reconstruction loss and total loss (with penalty)
        self.log("val_recon_loss", cf_recon_loss, on_step=True, on_epoch=True, prog_bar=False, logger=True, batch_size=len(batch))
        self.log("val_counterfactual_recon_loss", cf_recon_loss, on_step=True, on_epoch=True, prog_bar=False, logger=True, batch_size=len(batch))
        self.log("val_autoencoding_recon_loss", ae_recon_loss, on_step=True, on_epoch=True, prog_bar=False, logger=True, batch_size=len(batch))
        self.log("val_unknown_penalty", cf_penalty, on_step=True, on_epoch=True, prog_bar=False, logger=True, batch_size=len(batch))
        self.log("val_autoencoding_unknown_penalty", ae_penalty, on_step=True, on_epoch=True, prog_bar=False, logger=True, batch_size=len(batch))
        self.log("val_penalty_term", self.penalty_weight * cf_penalty, on_step=True, on_epoch=True, prog_bar=False, logger=True, batch_size=len(batch))
        self.log("val_loss", val_loss, on_step=True, on_epoch=True, prog_bar=True, logger=True, batch_size=len(batch))
        return val_loss

    def predict(self, batch):
        # Get control expression - handle different batch formats
        control_expression = self._get_control_input(batch, use_cell_emb=self.use_cell_emb)
        control_expression = control_expression.to(self.device)
        residual_base = batch.control_cell_counts if self.residual_control_skip else None

        # Prediction: no noise (deterministic)
        predicted_perturbed_expression, _ = self.forward(
            control_expression,
            batch,
            add_noise=False,
            residual_base=residual_base,
        )
        return predicted_perturbed_expression
