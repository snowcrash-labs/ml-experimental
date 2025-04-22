#!/usr/bin/env python
""" Sound Patrol, 2025

Script to write augmented audio files to webdataset shards

Iterates through each of the gs:// folders containing augmented audio files
e.g. gs://resampled_proof_of_ai_audio/augmented/foo/ai/bar/*.wav
and
gs://resampled_proof_of_ai_audio/augmented/foo/human/*.wav

where foo is the name of the augmentation, and bar is the name of the genAI model type.

For each category of file
    - downloads the files to a local directory
    - Serializes everything in that directory to a webdataset shard
    - Uploads the shard to GCS
    - Deletes the shard and audio files from local disk
"""

import os
import glob
import argparse
import random
import logging
import tempfile
import shutil
import time
import multiprocessing as mp
import sys
from google.cloud import storage
from urllib.parse import unquote
import pandas as pd

# Add project root to Python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../../../"))
sys.path.append(project_root)

# Import the process_subset function from the existing create_dataset script
from proof_of_ai.src.data.pipeline.create_dataset import (
    process_subset,
    samples_per_shard
)

# Import download functions from pull_data
from proof_of_ai.src.data.pipeline.pull_data import (
    download_blob
)

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('augmented_dataset_creation.log')
    ]
)
logger = logging.getLogger(__name__)

# Hardcoded augmentation types based on known structure
AUGMENTATION_TYPES = [
    "clipping",
    "noise",
    "pitch_shift",
    "random_combo",
    "reverb",
    "time_stretch",
    "volume"
]

def list_files_by_augmentation(bucket_name, aug_type):
    """List all files for a specific augmentation type, grouped by ai/human and model type."""
    client = storage.Client()
    bucket = client.bucket(bucket_name)
    
    # Create dictionary to store files by category
    # Structure: {is_ai (bool): {model_type (str): [file_paths]}}
    categorized_files = {
        True: {},   # AI files
        False: []   # Human files
    }
    
    # List human files
    human_prefix = f"augmented/{aug_type}/human/"
    logger.info(f"Looking for human files in gs://{bucket_name}/{human_prefix}")
    human_blobs = list(bucket.list_blobs(prefix=human_prefix))
    human_files = []
    
    for blob in human_blobs:
        if blob.name.endswith('.wav'):
            human_files.append({
                "filepath": f"gs://{bucket_name}/{blob.name}",
                "is_ai": False,
                "model_type": "human",
                "readable_filename": blob.name
            })
    
    categorized_files[False] = human_files
    logger.info(f"Found {len(human_files)} human files for {aug_type}")
    
    # List AI files by model type
    ai_prefix = f"augmented/{aug_type}/ai/"
    logger.info(f"Looking for AI model types in gs://{bucket_name}/{ai_prefix}")
    ai_blobs = bucket.list_blobs(prefix=ai_prefix, delimiter='/')
    
    # First get all model types
    model_types = set()
    for prefix in ai_blobs.prefixes:
        model_type = prefix.split('/')[-2]  # Extract model type
        model_types.add(model_type)
    
    # Then get files for each model type
    for model_type in model_types:
        model_prefix = f"augmented/{aug_type}/ai/{model_type}/"
        logger.info(f"Looking for AI files in gs://{bucket_name}/{model_prefix}")
        model_blobs = list(bucket.list_blobs(prefix=model_prefix))
        model_files = []
        
        for blob in model_blobs:
            if blob.name.endswith('.wav'):
                model_files.append({
                    "filepath": f"gs://{bucket_name}/{blob.name}",
                    "is_ai": True,
                    "model_type": model_type,
                    "readable_filename": blob.name
                })
        
        categorized_files[True][model_type] = model_files
        logger.info(f"Found {len(model_files)} AI files of type {model_type} for {aug_type}")
    
    return categorized_files

def download_files(file_list, local_dir):
    """Download a list of files to a local directory."""
    os.makedirs(local_dir, exist_ok=True)
    
    client = storage.Client()
    
    # Download each file
    for file_info in file_list:
        filepath = file_info["filepath"]
        bucket_name = filepath.split("/")[2]
        blob_path = "/".join(filepath.split("/")[3:])
        
        # Generate a unique local filename
        filename = unquote(os.path.basename(filepath)).replace(" ", "_")
        local_path = os.path.join(local_dir, filename)
        
        # Download the file
        bucket = client.bucket(bucket_name)
        blob = bucket.blob(blob_path)
        download_blob(blob, local_dir)
        
        # Update filepath to local path
        file_info["local_filepath"] = local_path
    
    return file_list

def create_train_val_split(file_list, train_ratio=0.9):
    """Split files into training and validation sets."""
    random.shuffle(file_list)
    split_idx = int(len(file_list) * train_ratio)
    return file_list[:split_idx], file_list[split_idx:]

def convert_to_tuples(file_list):
    """Convert file info dictionaries to tuples for process_subset."""
    return [(
        info["local_filepath"],
        info["is_ai"],
        info["model_type"],
        info["readable_filename"]
    ) for info in file_list]

def process_augmentation(aug_type, bucket_name, output_prefix, temp_dir, batch_size=1000):
    """Process a single augmentation type."""
    logger.info(f"Processing augmentation type: {aug_type}")
    
    # Create temporary directories
    temp_audio_dir = os.path.join(temp_dir, "audio")
    temp_shard_dir = os.path.join(temp_dir, "shards")
    os.makedirs(temp_audio_dir, exist_ok=True)
    os.makedirs(temp_shard_dir, exist_ok=True)
    
    # List all files for this augmentation
    categorized_files = list_files_by_augmentation(bucket_name, aug_type)
    
    # Combine all AI and human files into a single list
    all_files = []
    all_files.extend(categorized_files[False])  # Add human files
    for model_type, files in categorized_files[True].items():
        all_files.extend(files)  # Add AI files for each model type
    
    # Process files in batches to manage disk space
    for batch_idx in range(0, len(all_files), batch_size):
        batch = all_files[batch_idx:batch_idx + batch_size]
        
        # Download batch of files
        logger.info(f"Downloading batch {batch_idx//batch_size + 1} of {aug_type} files ({len(batch)} files)")
        batch_with_local_paths = download_files(batch, temp_audio_dir)
        
        # Split into train and validation
        train_files, val_files = create_train_val_split(batch_with_local_paths)
        
        # Convert to tuples format required by process_subset
        train_tuples = convert_to_tuples(train_files)
        val_tuples = convert_to_tuples(val_files)
        
        # Create output directories
        train_shard_dir = os.path.join(temp_shard_dir, f"{aug_type}/train")
        val_shard_dir = os.path.join(temp_shard_dir, f"{aug_type}/val")
        os.makedirs(train_shard_dir, exist_ok=True)
        os.makedirs(val_shard_dir, exist_ok=True)
        
        # Create a shared manager for deduplication
        manager = mp.Manager()
        dedup = manager.dict()
        
        # Process train and val subsets
        logger.info(f"Creating training shards for {aug_type} batch {batch_idx//batch_size + 1}")
        if train_tuples:
            process_subset(
                train_tuples,
                train_shard_dir,
                f"TRAIN_{aug_type}",
                samples_per_shard,
                dedup
            )
        
        logger.info(f"Creating validation shards for {aug_type} batch {batch_idx//batch_size + 1}")
        if val_tuples:
            process_subset(
                val_tuples,
                val_shard_dir,
                f"VAL_{aug_type}",
                samples_per_shard,
                dedup
            )
        
        # Upload shards to GCS
        client = storage.Client()
        bucket = client.bucket(bucket_name)
        
        # Upload training shards
        for shard_file in glob.glob(os.path.join(train_shard_dir, "*.tar")):
            shard_name = os.path.basename(shard_file)
            target_blob = f"{output_prefix}/{aug_type}/train/{shard_name}"
            logger.info(f"Uploading {shard_file} to {target_blob}")
            blob = bucket.blob(target_blob)
            blob.upload_from_filename(shard_file)
        
        # Upload validation shards
        for shard_file in glob.glob(os.path.join(val_shard_dir, "*.tar")):
            shard_name = os.path.basename(shard_file)
            target_blob = f"{output_prefix}/{aug_type}/val/{shard_name}"
            logger.info(f"Uploading {shard_file} to {target_blob}")
            blob = bucket.blob(target_blob)
            blob.upload_from_filename(shard_file)
        
        # Clean up local files
        logger.info(f"Cleaning up local files for batch {batch_idx//batch_size + 1}")
        for file_info in batch_with_local_paths:
            if "local_filepath" in file_info and os.path.exists(file_info["local_filepath"]):
                os.remove(file_info["local_filepath"])
        
        # Clean up local shards
        for shard_file in glob.glob(os.path.join(train_shard_dir, "*.tar")):
            os.remove(shard_file)
        for shard_file in glob.glob(os.path.join(val_shard_dir, "*.tar")):
            os.remove(shard_file)
    
    # Final cleanup
    logger.info(f"Completed processing for augmentation type: {aug_type}")

def main():
    parser = argparse.ArgumentParser(description="Create WebDataset shards from augmented audio files")
    parser.add_argument("--bucket", default="resampled_proof_of_ai_audio", 
                        help="GCS bucket containing augmented files")
    parser.add_argument("--output_prefix", default="augmented_webdataset", 
                        help="Output prefix for shards in GCS")
    parser.add_argument("--batch_size", type=int, default=1000,
                        help="Batch size for processing files (to manage disk space)")
    args = parser.parse_args()
    
    # Set up multiprocessing
    mp.set_start_method("spawn", force=True)
    
    # Create temp directory for processing
    with tempfile.TemporaryDirectory() as temp_dir:
        logger.info(f"Using temporary directory: {temp_dir}")

        aug_types = AUGMENTATION_TYPES
        logger.info(f"Using hardcoded augmentation types: {', '.join(aug_types)}")
        
        # Process each augmentation type
        for aug_type in aug_types:
            print(f"Processing augmentation type: {aug_type}")
            process_augmentation(
                aug_type=aug_type,
                bucket_name=args.bucket,
                output_prefix=args.output_prefix,
                temp_dir=temp_dir,
                batch_size=args.batch_size
            )
    
    logger.info("All augmentation types processed successfully")

if __name__ == "__main__":
    main()
