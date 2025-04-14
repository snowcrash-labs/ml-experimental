"""Script to consolidate metadata from multiple AI audio sources and infer model checkpoints.

The script reads from multiple metadata sources and creates a consolidated CSV with:
- model-checkpoint: inferred model version (e.g. suno-3.5, suno-4.0, udio-130, etc)
- filepath: path to the audio file in GCS

Some of the metadata loading is broken out into metadata_loaders.py, and prepare_yue_metadata.py.

#### Sources that we pull from:
- gs://music-dataset-suno-udio/ai-audio/sc-batch-2/
- gs://music-dataset-suno-udio/ai-audio/stable-audio/
- gs://music-dataset-suno-udio/ai-audio/suno_scrape/
- gs://music-dataset-suno-udio/ai-audio/udio_scrape/
- gs://music-dataset-suno-udio/ai-audio/riffusion_new/
- gs://music-dataset-suno-udio/ai-audio/riffusion/
- gs://music-dataset-suno-udio/ai-audio/10000-ai-songs-metadata.csv
- gs://music-dataset-suno-udio/ai-songs-metadata.csv
- gs://high-fidelity-audio/WAV_SCRAPE/
- gs://music-dataset-suno-udio/ai-audio/lawsuit_v1/
- gs://music-dataset-suno-udio/original-audio/human_scraped_web_archive/
- gs://music-dataset-hooktheory-audio/audio/
- gs://music-dataset-suno-udio/ai-audio/suno_caps_3_0
- gs://music-dataset-suno-udio/ai-audio/udio_monthly_scrape
- gs://music-dataset-suno-udio/ai-audio/sonauto_scrape
- gs://music-dataset-covers/original-audio/MIDIDBSongs
- gs://music-dataset-soulseek/vondrook4
- gs://sonics_real_vs_fake (Sonics dataset - "mostly fake" samples from test split)
"""

import pandas as pd
import os
from typing import List, Dict
import logging
import sys
import time
import argparse
from urllib.parse import unquote
import string
from google.cloud import storage
import random

# Add project root to Python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.append(project_root)
from lib.snowcrash.logging.sclogger_v2 import SnowcrashLoggerBuilder
from proof_of_human_service.experiments.v6.data_pipeline.metadata.metadata_loaders import (
    process_misc_scraped_files,
)
from proof_of_human_service.experiments.v6.data_pipeline.metadata.special_metadata_loaders import (
    load_and_process_yue_metadata,
    process_batch2_unlisted,
    load_and_process_10k_metadata,
    load_and_process_in_house_metadata,
)
from proof_of_human_service.experiments.v6.data_pipeline.metadata.sonics_metadata_loader import (
    load_and_process_sonics_metadata,
)


import logging

logger = logging.getLogger("metadata")
logger.setLevel(logging.INFO)

# Configure logger to write to standard output
console_handler = logging.StreamHandler(sys.stdout)
console_handler.setLevel(logging.INFO)
formatter = logging.Formatter('%(name)s - %(message)s')
console_handler.setFormatter(formatter)
logger.addHandler(console_handler)
logger.info("Metadata logger configured to write to standard output")


def load_special_metadata():
    dfs = []

    logger.info("Processing 10k metadata CSV...")
    df_10k = load_and_process_10k_metadata()
    dfs.append(df_10k)
    logger.info(f"Found {len(df_10k)} samples from 10k metadata")
    for model, count in df_10k['model-checkpoint'].value_counts().items():
        logger.info(f"Found {count} files from {model} in 10k metadata")

    logger.info("Processing in-house metadata CSV...")
    df_in_house = load_and_process_in_house_metadata()
    dfs.append(df_in_house)
    logger.info(f"Found {len(df_in_house)} samples from in-house metadata")
    for model, count in df_in_house['model-checkpoint'].value_counts().items():
        logger.info(f"Found {count} files from {model} in in-house metadata")

    logger.info("Processing unlisted batch-2 files...")
    df_unlisted = process_batch2_unlisted()
    dfs.append(df_unlisted)
    logger.info(f"Found {len(df_unlisted)} samples from unlisted batch-2")
    for model, count in df_unlisted['model-checkpoint'].value_counts().items():
        logger.info(f"Found {count} files from {model} in unlisted batch-2")
    
    logger.info("Processing Sonics metadata...")
    df_sonics = load_and_process_sonics_metadata()
    dfs.append(df_sonics)
    logger.info(f"Found {len(df_sonics)} samples from Sonics dataset")
    for model, count in df_sonics['model-checkpoint'].value_counts().items():
        logger.info(f"Found {count} files from {model} in Sonics dataset")

    return dfs

def generate_random_filename(filepath: str) -> str:
    """Generate a random filename for a given filepath, preserving the extension."""
    # Get original extension
    ext = os.path.splitext(filepath)[1].lower()
    if not ext:
        raise ValueError(f"No extension found for filepath: {filepath}")

    # Generate a 32 character random hex string
    random_name = "%032x" % random.getrandbits(128)
    return f"{random_name}{ext}"

def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Consolidate metadata from multiple AI audio sources.")
    parser.add_argument("--input_csv", 
                        #default="/home/benjaminresnick/git/sc-hiro-backend/data/ai_metadata_consolidated_20250320_LWOef.csv",
                        type=str, help="Path to existing metadata CSV to update incrementally")
    args = parser.parse_args()

    # Load existing metadata if provided
    existing_filepath_to_destination = {}
    existing_metadata = pd.DataFrame()
    if args.input_csv and os.path.exists(args.input_csv):
        try:
            existing_metadata = pd.read_csv(args.input_csv)
            logger.info(f"Loaded existing metadata from {args.input_csv} with {len(existing_metadata)} entries")
            
            # Create a mapping from original filepath to destination_filename
            existing_filepath_to_destination = dict(zip(
                existing_metadata["filepath"], 
                existing_metadata["destination_filename"]
            ))
            logger.info(f"Preserved {len(existing_filepath_to_destination)} existing destination filenames")
        except Exception as e:
            logger.error(f"Error loading existing metadata: {str(e)}")
            logger.warning("Proceeding with fresh metadata generation")
            existing_metadata = pd.DataFrame()

    # Load and process all metadata sources
    logger.info("special metadata disabled (NOTE: probably don't merge this into dev)")
    dfs = load_special_metadata()

    logger.info("Processing scraped files... (most data is behind this function)")
    df_scraped = process_misc_scraped_files()
    dfs.append(df_scraped)
    logger.info(f"Found {len(df_scraped)} samples from scraped sources")

    # Combine all sources
    df_combined = pd.concat(dfs, ignore_index=True)

    # Remove duplicates if any
    df_combined = df_combined.drop_duplicates(subset=["filepath"])

    # Normalize model checkpoint names
    df_combined["model-checkpoint"] = df_combined["model-checkpoint"].replace(
        {
            "Suno v3.5": "suno-3.5",
            "Suno v4.0": "suno-4.0",
            "Suno v3.0": "suno-3.0",
            "Suno v2.0": "suno-2.0",
            "suno-4": "suno-4.0",
            "suno-2": "suno-2.0",
            "suno-3": "suno-3.0",
            "suno-3.5": "suno-3.5",
            "suno-3.5.0": "suno-3.5",
            "Udio": "udio",
            "udio-130": "udio",
            "Udio-130": "udio",
            "AudioGen": "audiogen",
            "Yue": "yue",
            "Sonauto": "sonauto",
            "sonauto": "sonauto",
        }
    )

    # ---- Incorporate YUE metadata ----
    logger.info("disabling yue metadata for now TODO: probably don't merge this into dev")

    try:
        df_yue = load_and_process_yue_metadata()
        logger.info(f"Incorporating {len(df_yue)} YUE samples")
        df_combined = pd.concat([df_combined, df_yue], ignore_index=True)
        df_combined = df_combined.drop_duplicates(subset=["filepath"])
    except Exception as e:
        logger.error(f"Failed to load YUE metadata: {str(e)}")

    # If we have existing metadata, identify new entries
    if not existing_metadata.empty:
        # Get filepaths from existing metadata
        existing_filepaths = set(existing_metadata["filepath"])
        
        # Identify new entries
        new_entries = df_combined[~df_combined["filepath"].isin(existing_filepaths)]
        preserved_entries = df_combined[df_combined["filepath"].isin(existing_filepaths)]
        
        logger.info(f"Found {len(new_entries)} new entries to add to existing metadata")
        logger.info(f"Preserving {len(preserved_entries)} entries that already exist")
        
        # Generate random filenames for new entries only
        new_entries["destination_filename"] = ""
        preserved_entries["destination_filename"] = preserved_entries["filepath"].map(existing_filepath_to_destination)
        
        # Track used filenames to avoid duplicates
        used_filenames = set(existing_metadata["destination_filename"])
        
        # Generate unique random filenames for new entries
        for idx, row in new_entries.iterrows():
            while True:
                filename = generate_random_filename(row["filepath"])
                if filename not in used_filenames:
                    used_filenames.add(filename)
                    new_entries.at[idx, "destination_filename"] = filename
                    break
        
        # Combine preserved and new entries
        df_combined = pd.concat([preserved_entries, new_entries], ignore_index=True)
        
    else:
        # If no existing metadata, generate random filenames for all entries
        # Add destination_filepath column with random long names
        df_combined["destination_filename"] = ""
        unique_filenames = set()
        
        for idx, row in df_combined.iterrows():
            while True:
                filename = generate_random_filename(row["filepath"])
                if filename not in unique_filenames:
                    unique_filenames.add(filename)
                    df_combined.at[idx, "destination_filename"] = filename
                    break
    
    logger.info("Added destination_filename column with unique random filenames")

    # Save consolidated metadata with date
    date_str = time.strftime("%Y%m%d")
    # 5 random characters
    random_suffix = "".join(random.choices(string.ascii_letters + string.digits, k=5))
    output_path = f"data/ai_metadata_consolidated_{date_str}_{random_suffix}.csv"
    output_path_2 = "data/ai_metadata_consolidated.csv"  # also override at this path
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df_combined.to_csv(output_path, index=False)
    df_combined.to_csv(output_path_2, index=False)
    logger.info(f"Saved consolidated metadata to {output_path}")

    # Check for duplicate filenames
    logger.info("\nChecking for duplicate filenames...")
    # Clean filenames the same way as download_blob
    cleaned_filenames = df_combined["filepath"].apply(
        lambda x: unquote(os.path.basename(x)).replace(" ", "_")
    )
    duplicates = cleaned_filenames[cleaned_filenames.duplicated(keep=False)]

    if len(duplicates) > 0:
        # Group duplicates and show their full paths
        for filename in duplicates.unique():
            duplicate_paths = df_combined[cleaned_filenames == filename][
                "filepath"
            ].tolist()
            # logger.warning(f"\nDuplicate name: {filename}")
            # for path in duplicate_paths:
            #    logger.warning(f"  {path}")
        # logger.warning(f"Found {len(duplicates)} files with duplicate names")
    else:
        logger.info("No duplicate filenames found.")

    # Print summary statistics
    logger.info("\nDataset Summary:")
    logger.info(f"Total samples: {len(df_combined)}")
    logger.info("\nSamples per model checkpoint:")
    logger.info(df_combined["model-checkpoint"].value_counts().to_string())
    logger.info(f"Total samples: {len(df_combined)}")

    # Print sample filepaths for specific model checkpoints
    """
    logger.info("\nSample filepaths:")
    for model in ['suno-2', 'udio','human']:
        logger.info(f"\n{model} samples:")
        sample_paths = df_combined[df_combined['model-checkpoint'] == model]['filepath'].sample(n=min(8, len(df_combined[df_combined['model-checkpoint'] == model]))).tolist()
        for path in sample_paths:
            logger.info(f"  {path}")
    """
    logger.info(f"Output path: {output_path}")


if __name__ == "__main__":
    main()
