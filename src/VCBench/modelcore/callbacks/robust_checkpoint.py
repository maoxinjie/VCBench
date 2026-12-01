"""
Robust ModelCheckpoint callback that handles disk quota errors gracefully.
"""
import logging
import os
import tempfile
from typing import Any
import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint

log = logging.getLogger(__name__)


class RobustModelCheckpoint(ModelCheckpoint):
    """
    A ModelCheckpoint callback that gracefully handles disk quota errors.
    
    When disk quota is exceeded, this callback will log a warning and skip
    checkpoint saving, allowing training to continue.
    """
    
    def _save_checkpoint(self, trainer: L.Trainer, filepath: str) -> None:
        """
        Override the checkpoint saving method to handle disk quota errors.
        Also removes old versioned checkpoints to save disk space.
        """
        import os
        import glob
        
        # Before saving, remove old versioned checkpoints with the same base name
        # This prevents accumulation of -v1, -v2, -v3 files
        if os.path.exists(filepath):
            # If the exact file exists, remove it first
            try:
                os.remove(filepath)
            except OSError:
                pass  # Ignore if file is locked or doesn't exist
        
        # Find and remove versioned files (e.g., filepath-v1.ckpt, filepath-v2.ckpt)
        base_path = filepath.rsplit('.', 1)[0]  # Remove .ckpt extension
        versioned_pattern = f"{base_path}-v*.ckpt"
        for old_file in glob.glob(versioned_pattern):
            try:
                os.remove(old_file)
                log.debug(f"Removed old versioned checkpoint: {old_file}")
            except OSError:
                pass  # Ignore if file is locked
        
        try:
            # Call the parent method to save the checkpoint
            super()._save_checkpoint(trainer, filepath)
        except OSError as e:
            # Check if it's a disk quota error (errno 122)
            if e.errno == 122:  # Disk quota exceeded
                log.warning(
                    f"Disk quota exceeded while saving checkpoint to {filepath}. "
                    f"Skipping checkpoint save. Training will continue. "
                    f"Error: {e}"
                )
                # Don't re-raise the exception, allow training to continue
            else:
                # For other OSErrors, re-raise them
                log.error(f"OSError while saving checkpoint: {e}")
                raise
        except Exception as e:
            # For any other exceptions, log and re-raise
            log.error(f"Unexpected error while saving checkpoint: {e}")
            raise
    
    def _update_best_and_save(
        self,
        current: Any,
        trainer: L.Trainer,
        monitor_candidates: dict[str, Any],
    ) -> None:
        """
        Override to handle disk quota errors during best model saving.
        """
        try:
            super()._update_best_and_save(current, trainer, monitor_candidates)
        except OSError as e:
            if e.errno == 122:  # Disk quota exceeded
                log.warning(
                    f"Disk quota exceeded while saving best checkpoint. "
                    f"Skipping checkpoint save. Training will continue. "
                    f"Error: {e}"
                )
            else:
                log.error(f"OSError while saving best checkpoint: {e}")
                raise
        except Exception as e:
            log.error(f"Unexpected error while saving best checkpoint: {e}")
            raise
    
    def _save_topk_checkpoint(
        self,
        trainer: L.Trainer,
        monitor_candidates: dict[str, Any],
    ) -> None:
        """
        Override to handle disk quota errors during top-k checkpoint saving.
        """
        try:
            super()._save_topk_checkpoint(trainer, monitor_candidates)
        except OSError as e:
            if e.errno == 122:  # Disk quota exceeded
                log.warning(
                    f"Disk quota exceeded while saving top-k checkpoint. "
                    f"Skipping checkpoint save. Training will continue. "
                    f"Error: {e}"
                )
            else:
                log.error(f"OSError while saving top-k checkpoint: {e}")
                raise
        except Exception as e:
            log.error(f"Unexpected error while saving top-k checkpoint: {e}")
            raise


class PreemptionCheckpoint(L.Callback):
    """Keep one resumable checkpoint without accumulating step snapshots."""

    def __init__(
        self,
        dirpath: str,
        first_save_step: int = 250,
        every_n_train_steps: int = 2000,
        filename: str = "preemption-last.ckpt",
    ) -> None:
        super().__init__()
        if first_save_step < 1 or every_n_train_steps < 1:
            raise ValueError("checkpoint step intervals must be positive")
        self.dirpath = dirpath
        self.first_save_step = first_save_step
        self.every_n_train_steps = every_n_train_steps
        self.filename = filename
        self._last_saved_step = 0

    @property
    def checkpoint_path(self) -> str:
        return os.path.join(self.dirpath, self.filename)

    def _should_save(self, step: int) -> bool:
        if step < self.first_save_step:
            return False
        if self._last_saved_step == 0:
            return True
        return step - self._last_saved_step >= self.every_n_train_steps

    def on_train_batch_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        del pl_module, outputs, batch, batch_idx
        step = int(trainer.global_step)
        if not trainer.is_global_zero or not self._should_save(step):
            return

        os.makedirs(self.dirpath, exist_ok=True)
        fd, temporary = tempfile.mkstemp(
            prefix=f".{self.filename}.", suffix=".tmp", dir=self.dirpath
        )
        os.close(fd)
        try:
            trainer.save_checkpoint(temporary, weights_only=False)
            os.replace(temporary, self.checkpoint_path)
            self._last_saved_step = step
            log.info(
                "Saved preemption checkpoint at global step %s: %s",
                step,
                self.checkpoint_path,
            )
        except OSError as error:
            if error.errno == 122:
                log.warning(
                    "Disk quota exceeded while saving preemption checkpoint: %s",
                    error,
                )
            else:
                raise
        finally:
            try:
                os.remove(temporary)
            except FileNotFoundError:
                pass
