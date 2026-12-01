import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
from torch.distributions.kl import kl_divergence as kl
from torchmetrics.functional import accuracy
from typing import Optional, Literal
import logging
import lightning as L

from ..nn.vae import VariationalEncoder
from ..nn.decoders import (
    DeepIsotropicGaussian,
)
from ..nn.mlp import MLP
from ..nn import MixedPerturbationEncoder

from .base import PerturbationModel

log = logging.getLogger(__name__)


class CPA(PerturbationModel):
    """
    CPA module using Gaussian/NegativeBinomial/Zero-InflatedNegativeBinomial Likelihood
    """

    def __init__(
            self,
            use_cell_emb: bool =False,
            use_mask: bool = False,  # Unified mask switch for training loss and evaluation
            use_control_mask: bool = False,
            context: dict | None = None,
            n_latent: int = 128,
            library_size: Literal["learned", "observed"] | None = None,
            hidden_dim: int = 256,
            n_layers_encoder: int = 3,
            n_layers_pert_emb: int = 2,
            n_layers_covar_emb: int = 1,
            adv_classifier_hidden_dim: int = 128,
            adv_classifier_n_layers: int = 2,
            variational: bool = True,
            lr: float = 1e-3,
            wd: float = 1e-8,
            lr_scheduler_freq: int | None = None,
            lr_scheduler_interval: str | None = None,
            lr_scheduler_patience: int | None = None,
            lr_scheduler_factor: float | None = None,
            lr_scheduler_mode: str | None = None,
            lr_scheduler_max_lr: float | None = None,
            lr_scheduler_total_steps: int | None = None,
            lr_scheduler_step_size: int | None = None,
            lr_scheduler_gamma: float | None = None,
            kl_weight: float = 1.0,
            adv_weight: float = 1.0,
            dropout: float = 0.1,
            penalty_weight: float = 10.0,
            counterfactual_recon_weight: float = 1.0,
            autoencoding_recon_weight: float = 1.0,
            residual_control_skip: bool = False,
            residual_delta_uses_basal: bool = True,
            adv_steps: int = 7,
            n_warmup_epochs: int = 5,
            use_covs: bool = True,  # Unified covariate usage parameter
            softplus_output: bool = False,
            elementwise_affine: bool = False,
            datamodule: L.LightningDataModule | None = None,
            # add decoder_distribution
            decoder_distribution: str = "IsotropicGaussian",  # Add this line
            **kwargs
    ):
        """The constructor for the CPA module class.
        Args:
            n_genes: Number of genes.
            n_perts: Number of perturbations.
            drug_embeddings: Drug embeddings.
            n_latent: Number of latent variables.
            decoder_distribution: Distribution of the decoder.
            hidden_dim: Hidden dimension.
            n_layers_encoder: Number of encoder layers.
            n_layers_decoder: Number of decoder layers.
            n_layers_pert_emb: Number of perturbation embedding layers.
            n_layers_covar_emb: Number of covariate embedding layers.
            adv_classifier_hidden_dim: Adversarial classifier hidden dimension.
            adv_classifier_n_layers: Number of adversarial classifier layers.
            variational: Whether to use variational autoencoder.
            seed: Random seed.
            lr: Learning rate.
            wd: Weight decay.
            kl_weight: KL divergence weight.
            adv_weight: Adversarial weight.
            dropout: Dropout rate.
            penalty_weight: Penalty weight.
            datamodule: Data module.
            adv_steps: Number of adversarial steps.
            n_warmup_epochs: Number of warmup epochs for the autoencoder
            use_adversary: Whether to use the adversarial component.
            use_covs: Whether to use additive covariate conditioning.
            softplus_output: Whether to apply a softplus activation to the output.
            elementwise_affine: Whether to use elementwise affine in the layer norms
        """

        super(CPA, self).__init__(
            datamodule=datamodule,
            lr=lr,
            wd=wd,
            lr_scheduler_freq=lr_scheduler_freq,
            lr_scheduler_interval=lr_scheduler_interval,
            lr_scheduler_patience=lr_scheduler_patience,
            lr_scheduler_factor=lr_scheduler_factor,
            lr_scheduler_mode=lr_scheduler_mode,
            lr_scheduler_max_lr=lr_scheduler_max_lr,
            lr_scheduler_total_steps=lr_scheduler_total_steps,
            lr_scheduler_step_size=lr_scheduler_step_size,
            lr_scheduler_gamma=lr_scheduler_gamma,
            use_mask=use_mask,  # Pass use_mask to base class
        )
        self.use_cell_emb = use_cell_emb
        self.use_control_mask = use_control_mask and not use_cell_emb
        self.n_input_features = self.embedding_dim if use_cell_emb else self.n_genes * (2 if self.use_control_mask else 1)
        self.save_hyperparameters(ignore=["datamodule"])
        self.automatic_optimization = False
        base_n_perts = datamodule.train_dataset.transform.n_perts
        self.n_perts = (
            self.gene_pert_dim + self.drug_pert_dim + self.env_pert_dim + self.crispr_pert_dim
            if getattr(self, "use_mix_pert", False)
            else base_n_perts
        )
        self.n_latent = n_latent
        self.variational = variational
        self.hidden_dim = hidden_dim
        self.n_layers_pert_emb = n_layers_pert_emb
        self.n_layers_covar_emb = n_layers_covar_emb
        self.n_layers_encoder = n_layers_encoder
        self.kl_weight = kl_weight
        self.adv_weight = adv_weight
        self.penalty_weight = penalty_weight
        self.counterfactual_recon_weight = counterfactual_recon_weight
        self.autoencoding_recon_weight = autoencoding_recon_weight
        self.residual_control_skip = residual_control_skip
        self.residual_delta_uses_basal = residual_delta_uses_basal
        self.adv_classifier_hidden_dim = adv_classifier_hidden_dim
        self.adv_classifier_n_layers = adv_classifier_n_layers
        self.dropout = dropout
        self.adv_steps = adv_steps
        self.n_warmup_epochs = n_warmup_epochs
        self.softplus_output = softplus_output
        self.multi_label_perts = bool(getattr(self, "use_mix_pert", False))
        self.adv_loss_drugs = nn.BCEWithLogitsLoss() if self.multi_label_perts else nn.CrossEntropyLoss()
        self.adv_loss_fn = nn.CrossEntropyLoss()
        # Only enable covariates if the transform actually provides maps
        transform_has_covs = hasattr(datamodule.train_dataset.transform, "cov_maps")
        # Auto-configure covariate usage based on data transform's use_covs setting or parameter
        if hasattr(datamodule.train_dataset.transform, 'use_covs') and datamodule.train_dataset.transform.use_covs:
            # If data transform enables covariates, automatically enable covariate usage
            use_covs = True
        self.use_covs = use_covs and transform_has_covs
        # add decoder_distribution
        self.decoder_distribution = decoder_distribution

        if self.variational:
            self.encoder = VariationalEncoder(
                input_dim=self.n_input_features,
                hidden_dim=self.hidden_dim,
                latent_dim=self.n_latent,
                n_layers=self.n_layers_encoder,
                dropout=self.dropout,
            )
        else:
            self.encoder = MLP(
                input_dim=self.n_input_features,
                hidden_dim=self.hidden_dim,
                output_dim=self.n_latent,
                n_layers=self.n_layers_encoder,
                dropout=self.dropout,
                elementwise_affine=elementwise_affine,
            )

        if self.use_covs:
            self.covars_encoder = getattr(datamodule.train_dataset.transform, "cov_maps", {})

        else:
            self.covars_encoder = {}

        self.decoder = DeepIsotropicGaussian(
            self.n_latent,
            self.hidden_dim,
            self.n_genes,
            self.n_layers_encoder,
            self.dropout,
            self.softplus_output,
        )

        self.pert_network = None
        self.pert_encoder = None
        if getattr(self, "use_mix_pert", False):
            hidden_dims = [self.hidden_dim] * (self.n_layers_pert_emb - 1) if self.n_layers_pert_emb > 1 else []
            self.pert_encoder = MixedPerturbationEncoder(
                gene_pert_dim=self.gene_pert_dim,
                drug_pert_dim=self.drug_pert_dim,
                env_pert_dim=self.env_pert_dim,
                crispr_pert_dim=self.crispr_pert_dim,
                hidden_dims=hidden_dims,
                final_embed_dim=self.n_latent,
                dropout=self.dropout,
            )
        else:
            self.pert_network = MLP(
                input_dim=self.n_perts,
                hidden_dim=self.hidden_dim,
                output_dim=self.n_latent,
                n_layers=self.n_layers_pert_emb,
                dropout=self.dropout,
                elementwise_affine=elementwise_affine,
            )

        self.perturbation_adversary_classifier = MLP(
            self.n_latent,
            self.adv_classifier_hidden_dim,
            self.n_perts,
            self.adv_classifier_n_layers,
            self.dropout,
            elementwise_affine=elementwise_affine,
        )

        if self.use_covs:
            self.covars_embeddings = nn.ModuleDict(
                {
                    key: MLP(
                        input_dim=len(list(map.keys())),
                        output_dim=n_latent,
                        hidden_dim=hidden_dim,
                        n_layers=self.n_layers_covar_emb,
                        dropout=dropout,
                        elementwise_affine=elementwise_affine,
                    )
                    for key, map in self.covars_encoder.items()
                    if len(list(map.keys())) > 1
                }
            )

            self.covars_adversary_classifiers = dict()
            # Iterate over covars_encoder (dict) to get the number of classes for each covariate
            # Only create classifiers for covariates that have embeddings
            for covar, cov_map in self.covars_encoder.items():
                if covar in self.covars_embeddings:
                    self.covars_adversary_classifiers[covar] = MLP(
                        self.n_latent,
                        self.adv_classifier_hidden_dim,
                        len(list(cov_map.keys())),  # Use cov_map (dict) instead of MLP
                        self.adv_classifier_n_layers,
                        self.dropout,
                        elementwise_affine=elementwise_affine,
                    )
            self.covars_adversary_classifiers = nn.ModuleDict(
                self.covars_adversary_classifiers
            )

        else:
            self.covars_embeddings = None
            self.covars_adversary_classifiers = None

        gen_modules = [self.encoder, self.decoder]
        gen_modules.append(self.pert_encoder if self.pert_encoder is not None else self.pert_network)
        if self.covars_embeddings is not None:
            gen_modules.append(self.covars_embeddings)
        self.generative_modules = nn.ModuleList([m for m in gen_modules if m is not None])

        adv_modules = [self.perturbation_adversary_classifier]
        if self.covars_adversary_classifiers is not None:
            adv_modules.append(self.covars_adversary_classifiers)
        self.adversary_modules = nn.ModuleList([m for m in adv_modules if m is not None])

    def _prepare_control_input(self, batch):
        if hasattr(batch, "controls"):
            return batch.controls

        if self.use_cell_emb:
            return batch.control_cell_emb

        control_counts = batch.control_cell_counts
        if not self.use_control_mask:
            return control_counts

        control_mask = getattr(batch, "control_mask", None)
        if control_mask is None:
            control_mask = torch.ones_like(control_counts)
        else:
            control_mask = control_mask.to(device=control_counts.device, dtype=control_counts.dtype)

        return torch.cat([control_counts, control_mask], dim=-1)

    def _prepare_perturbed_input(self, batch):
        if self.use_cell_emb:
            return batch.pert_cell_emb

        perturbed_counts = batch.pert_cell_counts
        if not self.use_control_mask:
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

    def _get_residual_base(self, batch, use_perturbed_input: bool = False):
        if use_perturbed_input:
            return batch.pert_cell_counts
        return batch.control_cell_counts

    @property
    def start_adv_training(self):
        if self.residual_control_skip and not self.residual_delta_uses_basal:
            return False
        if self.n_warmup_epochs:
            return self.current_epoch >= self.n_warmup_epochs
        else:
            return True

    def unpack_batch(self, batch, use_perturbed_input: bool = False):
        if use_perturbed_input:
            x = self._prepare_perturbed_input(batch)
        else:
            x = self._prepare_control_input(batch)

        perts = batch if getattr(self, "use_mix_pert", False) else batch[self.pert_key]
        covars_dict = {cov_key:batch[cov_key] for cov_key in self.cov_keys}

        return dict(
            x=x,
            perts=perts,
            covars_dict=covars_dict,
        )

    def inference(
            self,
            x: torch.Tensor,
            perts: torch.Tensor,
            covars_dict: dict[str, torch.Tensor],
            n_samples: int = 1,
            covars_to_add: Optional[list] = None,
    ):

        x_ = x
        library = None

        if self.variational:
            qz, z_basal = self.encoder(x_)
        else:
            qz, z_basal = None, self.encoder(x_)

        if self.variational and n_samples > 1:
            sampled_z = qz.sample((n_samples,))
            z_basal = self.encoder.z_transformation(sampled_z)

        if getattr(self, "use_mix_pert", False):
            z_pert_true = self.pert_encoder(perts)  # perturbation encoder for mixed perturbations
        else:
            z_pert_true = self.pert_network(perts)  # perturbation encoder
        z_pert = z_pert_true
        z_covs_dict = torch.zeros_like(z_basal)  # ([n_samples,] batch_size, n_latent)

        if covars_to_add is None:
            covars_to_add = list(self.covars_encoder.keys())

        z_covs_dict = {}
        if self.covars_embeddings is not None:
            for covar in self.covars_embeddings:
                if covar in covars_to_add:
                    covars_input = covars_dict[covar]
                    z_cov = self.covars_embeddings[covar](covars_input)
                    z_covs_dict[covar] = z_cov

        if len(z_covs_dict) > 0:
            z_covs = torch.stack(list(z_covs_dict.values()), dim=0).sum(dim=0)
        else:
            z_covs = torch.zeros_like(z_basal)

        z = z_basal + z_pert + z_covs
        z_no_pert = z_basal + z_covs

        return dict(
            z=z,
            z_no_pert=z_no_pert,
            z_basal=z_basal,
            z_covs=z_covs,
            z_pert=z_pert,
            library=library,
            qz=qz,
        )

    def generative(
            self,
            z: torch.Tensor,
            library: torch.Tensor | None = None,
            residual_base: torch.Tensor | None = None,
    ):
        predictions = self.decoder(z)
        if self.residual_control_skip and residual_base is not None:
            residual_base = residual_base.to(
                device=predictions.device,
                dtype=predictions.dtype,
            )
            predictions = residual_base + predictions
        return {
            "predictions": predictions,
            "pz": Normal(torch.zeros_like(z), torch.ones_like(z)),
        }

    def _aggregate_drug_pert(self, drug_pert_batch, device, dtype):
        if isinstance(drug_pert_batch, torch.Tensor):
            return drug_pert_batch.to(device=device, dtype=dtype)

        aggregated = []
        for perts in drug_pert_batch:
            if isinstance(perts, torch.Tensor):
                if perts.dim() > 1:
                    aggregated.append(perts.to(device=device, dtype=dtype).sum(dim=0))
                else:
                    aggregated.append(perts.to(device=device, dtype=dtype))
            elif isinstance(perts, (list, tuple)) and len(perts) > 0:
                stacked = torch.stack(perts).to(device=device, dtype=dtype)
                aggregated.append(stacked.sum(dim=0))
            else:
                aggregated.append(torch.zeros(self.drug_pert_dim, device=device, dtype=dtype))

        return torch.stack(aggregated, dim=0)

    def _get_perturbations(self, batch):
        return batch

    def _perturbation_targets(self, perturbations, batch):
        if self.multi_label_perts:
            dims = {
                "gene_pert": self.gene_pert_dim,
                "drug_pert": self.drug_pert_dim,
                "env_pert": self.env_pert_dim,
                "crispr_pert": self.crispr_pert_dim,
            }
            batch_size = batch.pert_cell_counts.shape[0]
            device = batch.pert_cell_counts.device
            pieces = []
            for name, dim in dims.items():
                if dim is None or dim <= 0:
                    continue
                value = getattr(batch, name, None)
                if value is None:
                    pieces.append(torch.zeros(batch_size, dim, device=device))
                    continue
                value = value.float()
                if value.dim() == 3:
                    value = value.sum(dim=1)
                if value.shape[-1] != dim:
                    padded = torch.zeros(batch_size, dim, device=value.device, dtype=value.dtype)
                    width = min(dim, value.shape[-1])
                    padded[:, :width] = value[:, :width]
                    value = padded
                pieces.append(value)
            if pieces:
                return torch.cat(pieces, dim=-1).clamp(max=1.0)
            if isinstance(perturbations, torch.Tensor):
                target = perturbations.float()
                if target.dim() == 3:
                    target = target.sum(dim=1)
                return target.clamp(max=1.0)
            return None

        if isinstance(perturbations, torch.Tensor):
            if perturbations.dtype in (torch.long, torch.int64) and perturbations.dim() == 1:
                return perturbations
            if perturbations.dim() > 1:
                return perturbations.float().argmax(dim=-1)
        if hasattr(batch, self.pert_key):
            value = getattr(batch, self.pert_key)
            if isinstance(value, torch.Tensor) and value.dim() > 1:
                return value.float().argmax(dim=-1)
        return None

    def _covariate_targets(self, covariates):
        targets = {}
        for covar, values in covariates.items():
            if not isinstance(values, torch.Tensor):
                continue
            if values.dtype in (torch.long, torch.int64) and values.dim() == 1:
                targets[covar] = values
            elif values.dim() > 1:
                targets[covar] = values.float().argmax(dim=-1)
        return targets

    def _classifier_penalty(self, logits, z_basal):
        if logits is None or not z_basal.requires_grad:
            return z_basal.new_zeros(())
        scalar = logits.sum()
        grad = torch.autograd.grad(
            scalar,
            z_basal,
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
            allow_unused=True,
        )[0]
        if grad is None:
            return z_basal.new_zeros(())
        return grad.pow(2).sum(dim=1).mean()

    def adversarial_loss(
            self,
            z_basal: torch.Tensor,
            perturbations,
            covariates: dict[str, torch.Tensor],
            batch,
            detach_basal: bool = False,
    ):
        if detach_basal:
            z_basal = z_basal.detach().requires_grad_(True)

        zeros = z_basal.new_zeros(())
        pert_logits = self.perturbation_adversary_classifier(z_basal)
        pert_targets = self._perturbation_targets(perturbations, batch)
        if pert_targets is None:
            pert_loss = zeros
            acc_perts = zeros
            penalty_perts = zeros
        elif self.multi_label_perts:
            pert_targets = pert_targets.to(device=pert_logits.device, dtype=pert_logits.dtype)
            pert_loss = F.binary_cross_entropy_with_logits(pert_logits, pert_targets)
            pred = (torch.sigmoid(pert_logits) > 0.5).to(pert_targets.dtype)
            acc_perts = (pred == pert_targets).float().mean()
            penalty_perts = self._classifier_penalty(pert_logits, z_basal)
        else:
            pert_targets = pert_targets.to(device=pert_logits.device, dtype=torch.long)
            pert_loss = F.cross_entropy(pert_logits, pert_targets)
            acc_perts = (pert_logits.argmax(dim=-1) == pert_targets).float().mean()
            penalty_perts = self._classifier_penalty(pert_logits, z_basal)

        cov_targets = self._covariate_targets(covariates)
        cov_losses = []
        cov_penalties = []
        if self.covars_adversary_classifiers is not None:
            for covar, classifier in self.covars_adversary_classifiers.items():
                if covar not in cov_targets:
                    continue
                logits = classifier(z_basal)
                target = cov_targets[covar].to(device=logits.device, dtype=torch.long)
                cov_losses.append(F.cross_entropy(logits, target))
                cov_penalties.append(self._classifier_penalty(logits, z_basal))

        cov_loss = torch.stack(cov_losses).mean() if cov_losses else zeros
        penalty_covars = torch.stack(cov_penalties).mean() if cov_penalties else zeros
        adv_loss = pert_loss + cov_loss

        return {
            "adv_loss": adv_loss,
            "penalty_adv": penalty_perts + penalty_covars,
            "penalty_covars": penalty_covars,
            "penalty_perts": penalty_perts,
            "acc_perts": acc_perts,
            "covariate_classfier_loss": cov_loss,
            "perturbation_classifier_loss": pert_loss,
        }

    def loss(
            self,
            x: torch.Tensor,
            perturbations: torch.Tensor,
            covariates: dict[str, torch.Tensor],
            inference_outputs: dict[str, torch.Tensor],
            generative_outputs: dict[str, torch.Tensor],
            batch_idx: int,
            batch: Optional[dict] = None,
            include_adversary: bool = True,
            detach_adversary_basal: bool = False,
    ):
        """Computes the reconstruction loss (AE) or the ELBO (VAE)"""
        # Use expression mask for loss calculation - only compute loss on expressed genes
        mask = self._get_mask(batch)
        if mask is not None:
            # Get per-gene loss (shape: [batch_size, n_genes])
            predictions = generative_outputs["predictions"]
            masked_loss = F.mse_loss(
                predictions,
                x,
                reduction='none'
            )  # shape: [batch_size, n_genes]

            mask = mask.to(masked_loss.device)
            # This computes mse_loss over valid genes per batch sample before averaging across the batch
            valid = mask.sum(dim=1)  # Specify batch dimension [batch]
            recon_loss_per_batch = (masked_loss * mask).sum(dim=1)  # [batch]
            valid_rows = valid > 0
            if bool(valid_rows.any()):
                recon_loss = (recon_loss_per_batch[valid_rows] / valid[valid_rows]).mean()
            else:
                recon_loss = recon_loss_per_batch.sum() * 0.0

        else:
            # Fallback to standard reconstruction loss when use_mask=False or no mask available
            recon_loss = self.decoder.reconstruction_loss(
                generative_outputs["predictions"], x
            )

        if self.variational:
            qz = inference_outputs["qz"]
            pz = generative_outputs["pz"]  # just a standard gaussian

            kl_divergence_z = kl(qz, pz).sum(dim=1)
            kl_loss = kl_divergence_z.mean()
        else:
            kl_loss = torch.zeros_like(recon_loss)

        if include_adversary:
            adv_loss = self.adversarial_loss(
                inference_outputs["z_basal"],
                perturbations,
                covariates,
                batch,
                detach_basal=detach_adversary_basal,
            )
        else:
            adv_loss = {
                "adv_loss": torch.zeros_like(recon_loss),
                "penalty_adv": torch.zeros_like(recon_loss),
                "penalty_covars": torch.zeros_like(recon_loss),
                "penalty_perts": torch.zeros_like(recon_loss),
                "acc_perts": torch.zeros_like(recon_loss),
                "covariate_classfier_loss": torch.zeros_like(recon_loss),
                "perturbation_classifier_loss": torch.zeros_like(recon_loss),
            }

        total_loss = (
                recon_loss
                + self.kl_weight * kl_loss
                - self.adv_weight * adv_loss["adv_loss"]
        )

        return {
            "total_loss": total_loss,
            "recon_loss": recon_loss,
            "kl_loss": kl_loss,
            "adv_loss": adv_loss["adv_loss"],
            "covariate_classfier_loss": adv_loss["covariate_classfier_loss"],
            "perturbation_classifier_loss": adv_loss["perturbation_classifier_loss"],
            "penalty_adv": adv_loss["penalty_adv"],
            "penalty_covars": adv_loss["penalty_covars"],
            "penalty_perts": adv_loss["penalty_perts"],
            "acc_perts": adv_loss["acc_perts"],
        }


    def _get_dict_if_none(param):
        param = {} if not isinstance(param, dict) else param

        return param

    def forward(
            self,
            batch,
            use_perturbed_input: bool = False,
    ):
        x, perts, covars_dict = self.unpack_batch(
            batch,
            use_perturbed_input=use_perturbed_input,
        ).values()
        inference_outputs = self.inference(x, perts, covars_dict)

        decoder_z = inference_outputs["z"]
        if self.residual_control_skip and not self.residual_delta_uses_basal:
            decoder_z = inference_outputs["z_pert"] + inference_outputs["z_covs"]

        residual_base = None
        if self.residual_control_skip:
            residual_base = self._get_residual_base(
                batch,
                use_perturbed_input=use_perturbed_input,
            )

        generative_outputs = self.generative(
            decoder_z,
            inference_outputs["library"],
            residual_base=residual_base,
        )
        return inference_outputs, generative_outputs

    def training_step(self, batch, batch_idx: int):
        optimizer_generative, optimizer_adversary = self.optimizers()

        perturbations = self._get_perturbations(batch)
        covariates = {cov_key: batch[cov_key] for cov_key in self.cov_keys}
        update_adversary = self.start_adv_training and (batch_idx % self.adv_steps != 0)

        if update_adversary:
            self.toggle_optimizer(optimizer_adversary)
            optimizer_adversary.zero_grad()
            inference_outputs, generative_outputs = self.forward(
                batch,
                use_perturbed_input=False,
            )
            losses = self.loss(
                batch.pert_cell_counts,
                perturbations,
                covariates,
                inference_outputs,
                generative_outputs,
                batch_idx,
                batch=batch,
                include_adversary=True,
                detach_adversary_basal=True,
            )
            adv_loss = (
                    losses["adv_loss"]
                    + self.penalty_weight * losses["penalty_adv"]
            )
            self.manual_backward(adv_loss)
            optimizer_adversary.step()
            self.untoggle_optimizer(optimizer_adversary)
            total_loss = losses["total_loss"]
            losses["counterfactual_recon_loss"] = losses["recon_loss"]
            losses["autoencoding_recon_loss"] = torch.zeros_like(losses["recon_loss"])
            losses["hybrid_gen_loss"] = total_loss

        else:
            self.toggle_optimizer(optimizer_generative)
            optimizer_generative.zero_grad()
            cf_inference_outputs, cf_generative_outputs = self.forward(
                batch,
                use_perturbed_input=False,
            )
            cf_losses = self.loss(
                batch.pert_cell_counts,
                perturbations,
                covariates,
                cf_inference_outputs,
                cf_generative_outputs,
                batch_idx,
                batch=batch,
                include_adversary=self.start_adv_training,
            )
            ae_inference_outputs, ae_generative_outputs = self.forward(
                batch,
                use_perturbed_input=True,
            )
            ae_losses = self.loss(
                batch.pert_cell_counts,
                perturbations,
                covariates,
                ae_inference_outputs,
                ae_generative_outputs,
                batch_idx,
                batch=batch,
                include_adversary=False,
            )
            cf_gen_loss = cf_losses["total_loss"] if self.start_adv_training else (
                cf_losses["recon_loss"] + self.kl_weight * cf_losses["kl_loss"]
            )
            ae_gen_loss = ae_losses["recon_loss"] + self.kl_weight * ae_losses["kl_loss"]
            gen_loss = (
                self.counterfactual_recon_weight * cf_gen_loss
                + self.autoencoding_recon_weight * ae_gen_loss
            )
            losses = dict(cf_losses)
            losses["counterfactual_recon_loss"] = cf_losses["recon_loss"]
            losses["autoencoding_recon_loss"] = ae_losses["recon_loss"]
            losses["hybrid_gen_loss"] = gen_loss
            total_loss = gen_loss
            self.manual_backward(gen_loss)
            optimizer_generative.step()
            self.untoggle_optimizer(optimizer_generative)

        if self.training:
            for key, value in losses.items():
                self.log(
                    "train_" + key,
                    value,
                    prog_bar=True,
                    logger=True,
                    batch_size=len(batch),
                    on_step=True,
                    on_epoch=True,
                )
            
            # Log train_loss (main loss for monitoring)
            self.log("train_loss", total_loss, prog_bar=True, logger=True, batch_size=len(batch), on_step=True, on_epoch=True)
            
        # =================== [FIX] Manual scheduler step for manual_optimization mode
        # Since automatic_optimization=False, Lightning won't call scheduler.step() automatically
        schedulers = self.lr_schedulers()
        if schedulers is not None:
            # schedulers can be a single scheduler or a list
            if isinstance(schedulers, (list, tuple)):
                for sch in schedulers:
                    if sch is not None:
                        sch.step()
            else:
                schedulers.step()
        # =================== [FIX] End

    def validation_step(self, data_tuple, batch_idx: int):
        batch,_=data_tuple
        perturbations = self._get_perturbations(batch)
        cf_inference_outputs, cf_generative_outputs = self.forward(
            batch,
            use_perturbed_input=False,
        )
        cf_losses = self.loss(
            batch.pert_cell_counts,
            perturbations,
            {cov_key:batch[cov_key] for cov_key in self.cov_keys},
            cf_inference_outputs,
            cf_generative_outputs,
            batch_idx,
            batch=batch,
            include_adversary=self.start_adv_training,
        )
        ae_inference_outputs, ae_generative_outputs = self.forward(
            batch,
            use_perturbed_input=True,
        )
        ae_losses = self.loss(
            batch.pert_cell_counts,
            perturbations,
            {cov_key:batch[cov_key] for cov_key in self.cov_keys},
            ae_inference_outputs,
            ae_generative_outputs,
            batch_idx,
            batch=batch,
            include_adversary=False,
        )
        total_loss = (
            self.counterfactual_recon_weight * cf_losses["total_loss"]
            + self.autoencoding_recon_weight * ae_losses["recon_loss"]
        )
        # val_recon_loss is the actual prediction path monitored by the runner.
        self.log("val_loss", total_loss, prog_bar=True, logger=True, batch_size=len(batch), on_step=True, on_epoch=True)
        self.log("val_recon_loss", cf_losses["recon_loss"], prog_bar=False, logger=True, batch_size=len(batch), on_step=True, on_epoch=True)
        self.log("val_counterfactual_recon_loss", cf_losses["recon_loss"], prog_bar=False, logger=True, batch_size=len(batch), on_step=True, on_epoch=True)
        self.log("val_autoencoding_recon_loss", ae_losses["recon_loss"], prog_bar=False, logger=True, batch_size=len(batch), on_step=True, on_epoch=True)
        
        return total_loss

    def predict(self, batch):
        _, generative_outputs = self.forward(batch)
        return generative_outputs["predictions"]

    def configure_optimizers(self):
        """
        Configure optimizers and schedulers for CPA.
        Supports multiple scheduler modes: onecycle, step, or plateau (default).
        Both generative and adversary optimizers use the same scheduler mode.
        """
        optimizer_generative = torch.optim.Adam(
            self.generative_modules.parameters(), lr=self.lr, weight_decay=self.wd
        )
        optimizer_adversary = torch.optim.Adam(
            self.adversary_modules.parameters(), lr=self.lr, weight_decay=self.wd
        )

        # ============================== [NEW] Unified scheduler selection - supports onecycle/step/plateau modes
        # Select scheduler based on lr_scheduler_mode
        if self.lr_scheduler_mode == "onecycle":
            # OneCycleLR scheduler
            total_steps = self.lr_scheduler_total_steps
            if total_steps is None:
                try:
                    steps_per_epoch = len(self.trainer.datamodule.train_dataloader())
                    total_steps = steps_per_epoch * self.trainer.max_epochs
                except Exception:
                    total_steps = 100 * 100  # fallback

            scheduler_generative = torch.optim.lr_scheduler.OneCycleLR(
                optimizer_generative,
                max_lr=self.lr_scheduler_max_lr or self.lr,
                total_steps=total_steps,
            )
            scheduler_adversary = torch.optim.lr_scheduler.OneCycleLR(
                optimizer_adversary,
                max_lr=self.lr_scheduler_max_lr or self.lr,
                total_steps=total_steps,
            )
            lr_scheduler_generative = {"scheduler": scheduler_generative, "interval": "step"}
            lr_scheduler_adversary = {"scheduler": scheduler_adversary, "interval": "step"}

        elif self.lr_scheduler_mode == "step":
            # StepLR scheduler
            scheduler_generative = torch.optim.lr_scheduler.StepLR(
                optimizer_generative,
                step_size=getattr(self, 'lr_scheduler_step_size', None) or 10,
                gamma=getattr(self, 'lr_scheduler_gamma', None) or 0.1,
            )
            scheduler_adversary = torch.optim.lr_scheduler.StepLR(
                optimizer_adversary,
                step_size=getattr(self, 'lr_scheduler_step_size', None) or 10,
                gamma=getattr(self, 'lr_scheduler_gamma', None) or 0.1,
            )
            lr_scheduler_generative = {"scheduler": scheduler_generative, "interval": "epoch"}
            lr_scheduler_adversary = {"scheduler": scheduler_adversary, "interval": "epoch"}

        else:
            # Default: ReduceLROnPlateau
            scheduler_generative = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer_generative,
                factor=self.lr_scheduler_factor,
                patience=self.lr_scheduler_patience,
            )
            scheduler_adversary = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer_adversary,
                factor=self.lr_scheduler_factor,
                patience=self.lr_scheduler_patience,
            )
            lr_scheduler_generative = {
                "scheduler": scheduler_generative,
                "monitor": self.lr_monitor_key,
                "frequency": self.lr_scheduler_freq,
                "interval": self.lr_scheduler_interval,
            }
            lr_scheduler_adversary = {
                "scheduler": scheduler_adversary,
                "monitor": self.lr_monitor_key,
                "frequency": self.lr_scheduler_freq,
                "interval": self.lr_scheduler_interval,
            }
        # ======================================= [NEW] End unified scheduler selection

        return [
            {
                "optimizer": optimizer_generative,
                "lr_scheduler": lr_scheduler_generative,
            },
            {"optimizer": optimizer_adversary, "lr_scheduler": lr_scheduler_adversary},
        ]
