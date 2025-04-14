#!/usr/bin/env python
"""
train.py

Training script for the v5 aggregator LSTM.
This script loads WebDataset shards (created by the above script),
and for each sample (a spectrogram snippet of 20–30 seconds) it:
  • splits the spectrogram into fixed 0.8-second (≈200-frame) chunks,
  • uses a pretrained (frozen) snippet-model backbone to extract per‐chunk embeddings,
  • pads the resulting sequence and passes it through a self-attention layer for binary classification and model type prediction.

Multi-GPU training (4 GPUs, DDP) is enabled.
"""

import os, sys, logging
import argparse
import torch
# Set float32 matmul precision to medium for better performance with Tensor Cores
torch.set_float32_matmul_precision('medium')
import pytorch_lightning as pl
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor

from proof_of_human_service.experiments.v6.train.dataloader import setup_data_loaders
from proof_of_human_service.experiments.v6.train.aggregator_module import (
    AggregatorModule,
)
from proof_of_human_service.experiments.v6.config_and_norm import TRAINING


# Add project root if needed
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
sys.path.append(project_root)

# --- Logging ---
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("train_lstm_aggregator")

def setup_model(
    checkpoint_path=None, num_layers=TRAINING["num_layers"], lr=TRAINING["lr"]
):
    """Initialize the model, either from scratch or from a checkpoint."""
    if checkpoint_path:
        logger.info(f"Loading model from checkpoint: {checkpoint_path}")
        model = AggregatorModule.load_from_checkpoint(
            checkpoint_path, num_layers=num_layers, lr=lr
        )
    else:
        logger.info(f"Initializing new model with {num_layers} layers and learning rate {lr}")
        model = AggregatorModule(num_layers=num_layers, lr=lr)
    return model


def setup_trainer(wandb_logger):
    """Set up the PyTorch Lightning trainer with callbacks."""
    checkpoint_best = ModelCheckpoint(
        monitor="val_loss_final",
        mode="min",
        save_top_k=1,
        filename="best-{epoch}-{val_loss_final:.2f}-{val_acc_final:.2f}",
    )
    checkpoint_last = ModelCheckpoint(
        save_last=True,
        filename="last",
    )
    checkpoint_periodic = ModelCheckpoint(
        save_on_train_epoch_end=True,
        every_n_epochs=3,
        save_top_k=-1,
        filename="periodic-epoch{epoch}",
    )
    lr_monitor = LearningRateMonitor(logging_interval="epoch")

    trainer = pl.Trainer(
        logger=wandb_logger,
        callbacks=[checkpoint_best, checkpoint_last, checkpoint_periodic, lr_monitor],
        max_epochs=100,
        precision="bf16-mixed",
        accelerator="gpu",
        devices=2,
        strategy="ddp",
        sync_batchnorm=True,
        accumulate_grad_batches=8,
        log_every_n_steps=25,
        num_sanity_val_steps=2,
        limit_val_batches=200, # doubled from 100
        limit_train_batches=500,
        #limit_val_batches=100,
        #limit_train_batches=100,
    )
    return trainer


def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Train the aggregator model")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None#'/home/benjaminresnick/git/sc-hiro-backend/wandb_logs/audio_ai_aggregator_v4/0621j17j/checkpoints/periodic-epochepoch=56.ckpt',
        help="Path to a checkpoint file to resume training from",
    )
    parser.add_argument(
        "--train_shard_pattern",
        type=str,
        default="/home/benjaminresnick/git/sc-hiro-backend/data/lstm_webdataset_bk/train/*/shard-*.tar",
        help="Glob pattern for training shards",
    )
    parser.add_argument(
        "--val_shard_pattern",
        type=str,
        default="/home/benjaminresnick/git/sc-hiro-backend/data/lstm_webdataset_bk/val/*/shard-*.tar",
        help="Glob pattern for validation shards",
    )
    args = parser.parse_args()

    # Distributed training on 4 GPUs
    local_rank = int(os.environ.get("LOCAL_RANK", -1))
    if local_rank <= 0:
        wandb_logger = WandbLogger(
            project="audio_ai_aggregator_v4", save_dir="wandb_logs"
        )
    else:
        os.environ["WANDB_MODE"] = "disabled"
        wandb_logger = WandbLogger(project="audio_ai_aggregator_v4")

    # Set up data loaders
    batch_size = TRAINING["batch_size"]
    num_workers = TRAINING["num_workers"]
    train_loader, val_loader, num_train_shards, num_val_shards = setup_data_loaders(
        args.train_shard_pattern, args.val_shard_pattern, batch_size, num_workers, oversample_rare_classes=False
    )

    # Set up model
    model = setup_model(args.checkpoint)

    # Set up trainer
    trainer = setup_trainer(wandb_logger)

    # Start training
    logger.info("Starting training...")
    logger.info(
        f"(on {num_train_shards} training shards and {num_val_shards} validation shards)"
    )
    trainer.fit(model, train_loader, val_loader)
    logger.info("Training complete.")
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
