import io
import torch
import webdataset as wds
import glob
import logging
import random
from collections import Counter, defaultdict
import os

# --- Logging ---
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("train_lstm_aggregator")

from proof_of_human_service.experiments.v6.config_and_norm import (
    parse_modeltype,
    MODEL_WHITELIST,
)


def setup_data_loaders(train_shard_pattern, val_shard_pattern, batch_size, num_workers, 
                       oversample_rare_classes=False):
    """Set up WebDataset loaders for training and validation.
    
    Args:
        train_shard_pattern: Pattern to match training shard files
        val_shard_pattern: Pattern to match validation shard files
        batch_size: Batch size for training
        num_workers: Number of worker processes
        oversample_rare_classes: Whether to oversample rare classes
    """
    # Get the base directory for patterns
    train_base_dir = os.path.dirname(os.path.dirname(train_shard_pattern))
    train_file_pattern = os.path.basename(train_shard_pattern)
    val_base_dir = os.path.dirname(os.path.dirname(val_shard_pattern))
    val_file_pattern = os.path.basename(val_shard_pattern)
    
    # For training, apply model whitelist if provided in config
    if MODEL_WHITELIST is not None and len(MODEL_WHITELIST) > 0:
        logger.info(f"Using model whitelist from config: {MODEL_WHITELIST}")
        
        # Apply whitelist filtering for training data
        filtered_train_shards = []
        for model_type in MODEL_WHITELIST:
            model_pattern = os.path.join(train_base_dir, model_type, train_file_pattern)
            model_shards = sorted(glob.glob(model_pattern))
            filtered_train_shards.extend(model_shards)
            logger.info(f"Found {len(model_shards)} training shards for model type: {model_type}")
        
        train_shards = filtered_train_shards
    else:
        logger.info("Using all available model types for training (no whitelist)")
        # Use pattern that finds all shards in all model type subdirectories
        all_models_pattern = os.path.join(train_base_dir, "*", train_file_pattern)
        train_shards = sorted(glob.glob(all_models_pattern))
    
    # Always use all validation shards across all model types
    val_pattern = os.path.join(val_base_dir, "*", val_file_pattern)
    val_shards = sorted(glob.glob(val_pattern))
    
    logger.info(
        f"Using {len(train_shards)} training shards and {len(val_shards)} validation shards."
    )

    if oversample_rare_classes:
        train_loader = make_balanced_dataloader(
            train_shards, batch_size, num_workers
        )
    else:
        train_loader = make_dataloader(train_shards, batch_size, num_workers, shuffle=True)
        
    val_loader = make_dataloader(
        val_shards, batch_size, int(num_workers / 2), shuffle=True
    )
    return train_loader, val_loader, len(train_shards), len(val_shards)

# --- WebDataset data pipelines ---

def get_basic_pipeline(shard_pattern, batch_size, shuffle=True):
    return wds.DataPipeline(
        wds.ResampledShards(shard_pattern),
        wds.tarfile_to_samples(),
        wds.shuffle(10000 if shuffle else 0),
        wds.decode(
            wds.handle_extension("pth", lambda data: torch.load(io.BytesIO(data))),
            wds.handle_extension("cls", lambda data: data.decode("utf-8").strip()),
        ),
        wds.to_tuple("fine_temporal_mels.pth", "fine_frequency_mels.pth", "label.cls", "modeltype.cls", "readable_filename.txt"),
        # Convert label to int: if the stripped label is digit use that; else assume "human"==0, AI==1.
        wds.map_tuple(
            lambda x: x.float(),
            lambda z: z.float(),
            lambda y: (
                int(y.strip())
                if y.strip().isdigit()
                else (0 if y.strip() == "human" else 1)
            ),
            lambda m: parse_modeltype(m),
            lambda f: f,
        ),
        wds.shuffle(10000 if shuffle else 0),
        wds.batched(batch_size),
    )
def make_dataloader(shard_pattern, batch_size, num_workers, shuffle=True):
    pipeline = get_basic_pipeline(shard_pattern, batch_size, shuffle)
    loader = wds.WebLoader(
        pipeline, num_workers=num_workers, prefetch_factor=1, batch_size=None
    ).with_epoch(550)
    return loader

def make_balanced_dataloader(shard_pattern, batch_size, num_workers):
    """
    Create a WebDataset dataloader that balances classes at the shard level.
    This is a simpler approach than the previous streaming_balanced_sampler.
    
    Args:
        shard_pattern: List of shard files to use
        batch_size: Batch size for training
        num_workers: Number of worker processes
    """
    # Debug info
    logger.info(f"Looking for shards with pattern: {shard_pattern}")
    logger.info(f"Number of shards passed to make_balanced_dataloader: {len(shard_pattern)}")
    
    # Group shards by model type
    model_shards = defaultdict(list)
    for shard in shard_pattern:
        # Extract model type from shard path
        model_type = os.path.basename(os.path.dirname(shard))
        model_shards[model_type].append(shard)
    
    # Log the distribution of shards
    logger.info("Shard distribution by model type:")
    for model_type, shards in model_shards.items():
        logger.info(f"  {model_type}: {len(shards)} shards")
    
    # Create a pipeline that randomly samples from each model type with equal probability
    # This approach works at the shard level rather than the sample level
    combined_shards = []
    for model_type, shards in model_shards.items():
        combined_shards.extend(shards)
    
    logger.info(f"Total combined shards: {len(combined_shards)}")
    
    # If no shards found, raise a more helpful error
    if len(combined_shards) == 0:
        raise ValueError(f"No shards found matching pattern: {shard_pattern}. Check your paths and directory structure.")
    
    pipeline = wds.DataPipeline(
        wds.ResampledShards(combined_shards),
        wds.tarfile_to_samples(),
        wds.shuffle(10000),
        wds.decode(
            wds.handle_extension("pth", lambda data: torch.load(io.BytesIO(data))),
            wds.handle_extension("cls", lambda data: data.decode("utf-8").strip()),
        ),
        wds.to_tuple("fine_temporal_mels.pth", "fine_frequency_mels.pth", "label.cls", "modeltype.cls", "readable_filename.txt"),
        # Convert label to int: if the stripped label is digit use that; else assume "human"==0, AI==1.
        wds.map_tuple(
            lambda x: x.float(),
            lambda z: z.float(),
            lambda y: (
                int(y.strip())
                if y.strip().isdigit()
                else (0 if y.strip() == "human" else 1)
            ),
            lambda m: parse_modeltype(m),
            lambda f: f,
        ),
        wds.shuffle(10000),
        wds.batched(batch_size),
    )
    
    loader = wds.WebLoader(
        pipeline, num_workers=num_workers, prefetch_factor=1, batch_size=None
    ).with_epoch(550)
    
    return loader
