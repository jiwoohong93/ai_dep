"""
Trainer for Dysarthric Speech Reconstruction

Based on F5-TTS trainer with modifications for:
1. Handling [dysarthric || healthy] concatenated input
2. Passing dysarthric_lengths for deterministic masking
3. Optional sample logging with reconstruction examples
"""

from __future__ import annotations

import gc
import math
import os
from pathlib import Path

import torch
import torchaudio
import wandb
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs
from ema_pytorch import EMA
from torch.optim import AdamW
from torch.optim.lr_scheduler import LinearLR, SequentialLR
from torch.utils.data import DataLoader, SequentialSampler
from tqdm import tqdm

from f5_tts.model.utils import default, exists

from dataset import DynamicBatchSampler, dysarthric_collate_fn


class Trainer:
    """
    Trainer for dysarthric speech reconstruction.

    Handles:
    - Multi-GPU training with Accelerate
    - EMA model updates
    - Checkpoint saving/loading
    - Wandb/Tensorboard logging
    - Sample generation logging
    """

    def __init__(
        self,
        model,
        epochs: int,
        learning_rate: float,
        num_warmup_updates: int = 20000,
        save_per_updates: int = 10000,
        keep_last_n_checkpoints: int = -1,
        checkpoint_path: str = "ckpts/dysarthric_reconstruction",
        batch_size_per_gpu: int = 1600,
        batch_size_type: str = "frame",
        max_samples: int = 32,
        grad_accumulation_steps: int = 1,
        max_grad_norm: float = 1.0,
        noise_scheduler: str | None = None,
        logger: str | None = "wandb",
        wandb_project: str = "dysarthric-reconstruction",
        wandb_run_name: str = "f5tts-finetune",
        wandb_resume_id: str | None = None,
        log_samples: bool = False,
        sample_cfg_type: str = "both",
        sample_cfg_strength: float = 2.0,
        sample_sway_sampling_coef: float | None = -1.0,
        sample_seed: int | None = 0,
        last_per_updates: int | None = None,
        accelerate_kwargs: dict = dict(),
        ema_kwargs: dict = dict(),
        bnb_optimizer: bool = False,
        mel_spec_type: str = "vocos",
        is_local_vocoder: bool = False,
        local_vocoder_path: str = "",
    ):
        # DDP with find_unused_parameters for potential unused text encoder params
        ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)

        # Check wandb availability
        if logger == "wandb" and not wandb.api.api_key:
            logger = None
        self.log_samples = log_samples
        self.sample_cfg_type = sample_cfg_type
        self.sample_cfg_strength = float(sample_cfg_strength)
        self.sample_sway_sampling_coef = sample_sway_sampling_coef
        self.sample_seed = sample_seed

        # Initialize accelerator
        self.accelerator = Accelerator(
            log_with=logger if logger == "wandb" else None,
            kwargs_handlers=[ddp_kwargs],
            gradient_accumulation_steps=grad_accumulation_steps,
            **accelerate_kwargs,
        )

        self.logger = logger
        if self.logger == "wandb":
            init_kwargs = {"wandb": {"resume": "allow", "name": wandb_run_name}}
            if exists(wandb_resume_id):
                init_kwargs["wandb"]["id"] = wandb_resume_id

            config = {
                "epochs": epochs,
                "learning_rate": learning_rate,
                "num_warmup_updates": num_warmup_updates,
                "batch_size_per_gpu": batch_size_per_gpu,
                "batch_size_type": batch_size_type,
                "max_samples": max_samples,
                "grad_accumulation_steps": grad_accumulation_steps,
                "max_grad_norm": max_grad_norm,
                "sample_cfg_type": sample_cfg_type,
                "sample_cfg_strength": sample_cfg_strength,
                "sample_sway_sampling_coef": sample_sway_sampling_coef,
                "sample_seed": sample_seed,
                "gpus": self.accelerator.num_processes,
            }
            self.accelerator.init_trackers(
                project_name=wandb_project,
                init_kwargs=init_kwargs,
                config=config,
            )

        elif self.logger == "tensorboard":
            from torch.utils.tensorboard import SummaryWriter
            self.writer = None
            if self.accelerator.is_main_process:
                self.writer = SummaryWriter(log_dir=f"runs/{wandb_run_name}")

        self.model = model

        if self.is_main:
            self.ema_model = EMA(model, include_online_model=False, **ema_kwargs)
            self.ema_model.to(self.accelerator.device)

            print(f"Using logger: {logger}")
            if grad_accumulation_steps > 1:
                print(f"Gradient accumulation: {grad_accumulation_steps} steps")

        # Training config
        self.epochs = epochs
        self.num_warmup_updates = num_warmup_updates
        self.save_per_updates = save_per_updates
        self.keep_last_n_checkpoints = keep_last_n_checkpoints
        self.last_per_updates = default(last_per_updates, save_per_updates)
        self.checkpoint_path = Path(checkpoint_path)

        self.batch_size_per_gpu = batch_size_per_gpu
        self.batch_size_type = batch_size_type
        self.max_samples = max_samples
        self.grad_accumulation_steps = grad_accumulation_steps
        self.max_grad_norm = max_grad_norm

        # Vocoder config
        self.vocoder_name = mel_spec_type
        self.is_local_vocoder = is_local_vocoder
        self.local_vocoder_path = local_vocoder_path

        self.noise_scheduler = noise_scheduler

        # Optimizer
        if bnb_optimizer:
            import bitsandbytes as bnb
            self.optimizer = bnb.optim.AdamW8bit(model.parameters(), lr=learning_rate)
        else:
            self.optimizer = AdamW(model.parameters(), lr=learning_rate)

        self.model, self.optimizer = self.accelerator.prepare(self.model, self.optimizer)

    @property
    def is_main(self):
        return self.accelerator.is_main_process

    def save_checkpoint(self, update: int, last: bool = False):
        """Save model checkpoint."""
        self.accelerator.wait_for_everyone()

        if self.is_main:
            checkpoint = dict(
                model_state_dict=self.accelerator.unwrap_model(self.model).state_dict(),
                optimizer_state_dict=self.optimizer.state_dict(),
                ema_model_state_dict=self.ema_model.state_dict(),
                scheduler_state_dict=self.scheduler.state_dict(),
                update=update,
            )

            self.checkpoint_path.mkdir(parents=True, exist_ok=True)

            if last:
                self.accelerator.save(checkpoint, self.checkpoint_path / "model_last.pt")
                print(f"Saved last checkpoint at update {update}")
            else:
                if self.keep_last_n_checkpoints == 0:
                    return

                self.accelerator.save(checkpoint, self.checkpoint_path / f"model_{update}.pt")

                # Rotate old checkpoints
                if self.keep_last_n_checkpoints > 0:
                    checkpoints = sorted([
                        f for f in self.checkpoint_path.iterdir()
                        if f.name.startswith("model_") and f.name != "model_last.pt"
                        and not f.name.startswith("pretrained_")
                    ], key=lambda x: int(x.stem.split("_")[1]))

                    while len(checkpoints) > self.keep_last_n_checkpoints:
                        checkpoints.pop(0).unlink()

    def load_checkpoint(self) -> int:
        """Load latest checkpoint if exists. Returns starting update number."""
        if not self.checkpoint_path.exists():
            return 0

        # Find latest checkpoint
        last_ckpt = self.checkpoint_path / "model_last.pt"
        if not last_ckpt.exists():
            checkpoints = sorted([
                f for f in self.checkpoint_path.iterdir()
                if f.name.startswith("model_") and f.suffix == ".pt"
                and not f.name.startswith("pretrained_")
            ])
            if not checkpoints:
                return 0
            last_ckpt = checkpoints[-1]

        if self.is_main:
            print(f"Loading checkpoint: {last_ckpt}")

        checkpoint = torch.load(last_ckpt, map_location="cpu", weights_only=True)

        # Load model
        self.accelerator.unwrap_model(self.model).load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        if self.is_main:
            self.ema_model.load_state_dict(checkpoint["ema_model_state_dict"])

        if "scheduler_state_dict" in checkpoint:
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        return checkpoint.get("update", 0)

    def train(
        self,
        train_dataset,
        num_workers: int = 4,
        resumable_with_seed: int | None = 666,
    ):
        """
        Main training loop.

        Args:
            train_dataset: DysarthricReconstructionDataset instance
            num_workers: DataLoader workers
            resumable_with_seed: Seed for reproducible shuffling
        """
        # Setup vocoder for sample logging
        if self.log_samples and self.is_main:
            if self.vocoder_name == "vocos":
                from vocos import Vocos
                if self.is_local_vocoder:
                    vocoder = Vocos.from_hparams(self.local_vocoder_path)
                else:
                    vocoder = Vocos.from_pretrained("charactr/vocos-mel-24khz")
            elif self.vocoder_name == "bigvgan":
                from bigvgan import BigVGAN
                if self.is_local_vocoder:
                    vocoder = BigVGAN.from_pretrained(self.local_vocoder_path)
                else:
                    vocoder = BigVGAN.from_pretrained("nvidia/bigvgan_v2_24khz_100band_256x")

            vocoder = vocoder.to(self.accelerator.device).eval()
            log_samples_path = self.checkpoint_path / "samples"
            log_samples_path.mkdir(parents=True, exist_ok=True)

        # Reproducible shuffling
        if exists(resumable_with_seed):
            generator = torch.Generator()
            generator.manual_seed(resumable_with_seed)
        else:
            generator = None

        # DataLoader setup
        if self.batch_size_type == "sample":
            train_dataloader = DataLoader(
                train_dataset,
                collate_fn=dysarthric_collate_fn,
                num_workers=num_workers,
                pin_memory=True,
                persistent_workers=num_workers > 0,
                batch_size=self.batch_size_per_gpu,
                shuffle=True,
                generator=generator,
            )
        elif self.batch_size_type == "frame":
            self.accelerator.even_batches = False
            sampler = SequentialSampler(train_dataset)
            batch_sampler = DynamicBatchSampler(
                sampler,
                self.batch_size_per_gpu,
                max_samples=self.max_samples,
                random_seed=resumable_with_seed,
                drop_residual=False,
            )
            train_dataloader = DataLoader(
                train_dataset,
                collate_fn=dysarthric_collate_fn,
                num_workers=num_workers,
                pin_memory=True,
                persistent_workers=num_workers > 0,
                batch_sampler=batch_sampler,
            )
        else:
            raise ValueError(f"batch_size_type must be 'sample' or 'frame', got {self.batch_size_type}")

        # Scheduler setup
        warmup_updates = self.num_warmup_updates * self.accelerator.num_processes
        total_updates = math.ceil(len(train_dataloader) / self.grad_accumulation_steps) * self.epochs
        decay_updates = total_updates - warmup_updates

        warmup_scheduler = LinearLR(
            self.optimizer, start_factor=1e-8, end_factor=1.0, total_iters=warmup_updates
        )
        decay_scheduler = LinearLR(
            self.optimizer, start_factor=1.0, end_factor=1e-8, total_iters=max(decay_updates, 1)
        )
        self.scheduler = SequentialLR(
            self.optimizer,
            schedulers=[warmup_scheduler, decay_scheduler],
            milestones=[warmup_updates],
        )

        train_dataloader, self.scheduler = self.accelerator.prepare(train_dataloader, self.scheduler)

        # Resume from checkpoint
        start_update = self.load_checkpoint()
        global_update = start_update

        # Handle resuming mid-epoch
        if exists(resumable_with_seed):
            orig_epoch_step = len(train_dataloader)
            start_step = start_update * self.grad_accumulation_steps
            skipped_epoch = int(start_step // orig_epoch_step)
            skipped_batch = start_step % orig_epoch_step
            skipped_dataloader = self.accelerator.skip_first_batches(train_dataloader, num_batches=skipped_batch)
        else:
            skipped_epoch = 0

        # Training loop
        for epoch in range(skipped_epoch, self.epochs):
            self.model.train()

            if exists(resumable_with_seed) and epoch == skipped_epoch:
                progress_bar_initial = math.ceil(skipped_batch / self.grad_accumulation_steps)
                current_dataloader = skipped_dataloader
            else:
                progress_bar_initial = 0
                current_dataloader = train_dataloader

            # Set epoch for batch sampler
            if hasattr(train_dataloader, "batch_sampler") and hasattr(train_dataloader.batch_sampler, "set_epoch"):
                train_dataloader.batch_sampler.set_epoch(epoch)

            progress_bar = tqdm(
                range(math.ceil(len(train_dataloader) / self.grad_accumulation_steps)),
                desc=f"Epoch {epoch + 1}/{self.epochs}",
                unit="update",
                disable=not self.accelerator.is_local_main_process,
                initial=progress_bar_initial,
            )

            for batch in current_dataloader:
                with self.accelerator.accumulate(self.model):
                    # Extract batch data
                    # mel: (B, n_mel, T) -> permute to (B, T, n_mel) for model
                    mel = batch["mel"].permute(0, 2, 1)
                    mel_lengths = batch["mel_lengths"]
                    dysarthric_lengths = batch["dysarthric_lengths"]
                    text = batch["text"]
                    input_features = batch.get("input_features")
                    content_lengths = batch.get("content_lengths")
                    sample_weights = batch.get("sample_weights")

                    # Forward pass
                    loss, cond, pred, loss_dict = self.model(
                        inp=mel,
                        text=text,
                        lens=mel_lengths,
                        dysarthric_lengths=dysarthric_lengths,
                        noise_scheduler=self.noise_scheduler,
                        input_features=input_features,
                        content_lengths=content_lengths,
                        sample_weights=sample_weights,
                    )

                    # Backward
                    self.accelerator.backward(loss)

                    # Gradient clipping
                    if self.max_grad_norm > 0 and self.accelerator.sync_gradients:
                        self.accelerator.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)

                    self.optimizer.step()
                    self.scheduler.step()
                    self.optimizer.zero_grad()

                # Update tracking
                if self.accelerator.sync_gradients:
                    if self.is_main:
                        self.ema_model.update()

                    global_update += 1
                    progress_bar.update(1)
                    progress_bar.set_postfix(
                        update=str(global_update),
                        loss=f"{loss.item():.4f}",
                        flow=f"{loss_dict['flow_loss'].item():.4f}",
                        base=f"{loss_dict['unweighted_flow_loss'].item():.4f}",
                        w=f"{loss_dict['utility_weight_mean'].item():.2f}",
                        fw=f"{loss_dict['utility_frame_weight_mean'].item():.2f}",
                    )

                # Logging
                if self.accelerator.is_local_main_process:
                    log_dict = {
                        "loss": loss.item(),
                        "flow_loss": loss_dict["flow_loss"].item(),
                        "unweighted_flow_loss": loss_dict["unweighted_flow_loss"].item(),
                        "utility_weight_mean": loss_dict["utility_weight_mean"].item(),
                        "utility_weight_min": loss_dict["utility_weight_min"].item(),
                        "utility_weight_max": loss_dict["utility_weight_max"].item(),
                        "utility_frame_weight_mean": loss_dict["utility_frame_weight_mean"].item(),
                        "aux_loss": loss_dict["aux_loss"].item(),
                        "lr": self.scheduler.get_last_lr()[0],
                    }
                    self.accelerator.log(log_dict, step=global_update)

                if self.logger == "tensorboard" and self.accelerator.is_main_process:
                    self.writer.add_scalar("loss", loss.item(), global_update)
                    self.writer.add_scalar("flow_loss", loss_dict["flow_loss"].item(), global_update)
                    self.writer.add_scalar("aux_loss", loss_dict["aux_loss"].item(), global_update)
                    self.writer.add_scalar("lr", self.scheduler.get_last_lr()[0], global_update)

                # Save checkpoints
                if global_update % self.last_per_updates == 0 and self.accelerator.sync_gradients:
                    self.save_checkpoint(global_update, last=True)

                if global_update % self.save_per_updates == 0 and self.accelerator.sync_gradients:
                    self.save_checkpoint(global_update)

                    # Log sample reconstructions
                    if self.log_samples and self.accelerator.is_local_main_process:
                        self._log_reconstruction_sample(
                            batch, vocoder, log_samples_path, global_update
                        )

        # Final save
        self.save_checkpoint(global_update, last=True)
        self.accelerator.end_training()

    def _log_reconstruction_sample(self, batch, vocoder, log_path, update):
        """Generate and save reconstruction sample for debugging."""
        self.model.eval()

        with torch.inference_mode():
            # Use first sample in batch
            mel = batch["mel"][0:1].permute(0, 2, 1)  # (1, T, D)
            dysarthric_len = batch["dysarthric_lengths"][0].item()
            text = [batch["text"][0]]

            # Extract dysarthric portion as conditioning
            dysarthric_mel = mel[:, :dysarthric_len, :]
            target_duration = batch["mel_lengths"][0].item()

            # Content features for the logged sample (None in the text-only path)
            input_features = batch.get("input_features")
            content_lengths = batch.get("content_lengths")
            if input_features is not None:
                input_features = input_features[0:1].to(self.accelerator.device)
                content_lengths = content_lengths[0:1].to(self.accelerator.device)

            # Sample from EMA weights (what you'd deploy) when available — raw
            # mid-training weights routinely sound far worse than the EMA, so a
            # gibberish log sample from the online model can be a false alarm.
            sample_model = (
                self.ema_model.ema_model
                if getattr(self, "ema_model", None) is not None
                else self.accelerator.unwrap_model(self.model)
            )
            generated, _ = sample_model.sample(
                cond=dysarthric_mel,
                text=text,
                duration=target_duration,
                lens=torch.tensor([dysarthric_len], device=self.accelerator.device),
                steps=32,
                cfg_strength=self.sample_cfg_strength,
                cfg_type=self.sample_cfg_type,
                sway_sampling_coef=self.sample_sway_sampling_coef,
                seed=self.sample_seed,
                input_features=input_features,
                content_lengths=content_lengths,
                return_trajectory=True,
            )
            generated = generated.to(torch.float32)

            # Extract healthy portion (generated)
            gen_healthy_mel = generated[:, dysarthric_len:, :].permute(0, 2, 1)

            # Ground truth healthy portion
            gt_healthy_mel = batch["mel"][0:1, :, dysarthric_len:batch["mel_lengths"][0].item()]

            # Dysarthric input
            dys_mel = batch["mel"][0:1, :, :dysarthric_len]

            # Decode to audio
            target_sample_rate = 24000

            if self.vocoder_name == "vocos":
                gen_audio = vocoder.decode(gen_healthy_mel.to(self.accelerator.device)).cpu()
                gt_audio = vocoder.decode(gt_healthy_mel.to(self.accelerator.device)).cpu()
                dys_audio = vocoder.decode(dys_mel.to(self.accelerator.device)).cpu()
            elif self.vocoder_name == "bigvgan":
                gen_audio = vocoder(gen_healthy_mel.to(self.accelerator.device)).squeeze(0).cpu()
                gt_audio = vocoder(gt_healthy_mel.to(self.accelerator.device)).squeeze(0).cpu()
                dys_audio = vocoder(dys_mel.to(self.accelerator.device)).squeeze(0).cpu()

            # Save
            torchaudio.save(log_path / f"update_{update}_generated.wav", gen_audio, target_sample_rate)
            torchaudio.save(log_path / f"update_{update}_target.wav", gt_audio, target_sample_rate)
            torchaudio.save(log_path / f"update_{update}_dysarthric.wav", dys_audio, target_sample_rate)

        self.model.train()
