"""Snowcrash, 2024

Step #2 of the data pipeline.

- Downloads AI and human audio datasets from GCP buckets.
- Currently, you need to hardcode the metadata file you want to use.
"""

import os
import logging
import sys
import argparse

# Add project root to Python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.append(project_root)
import glob
import multiprocessing as mp
import concurrent.futures
import pandas as pd
from google.cloud import storage
from lib.snowcrash.logging.sclogger_v2 import SnowcrashLoggerBuilder
import torchaudio
from urllib.parse import unquote
import time
import random
import multiprocessing as mp
import tempfile
import subprocess
from proof_of_human_service.experiments.v6.data_pipeline.utils import (
    log_progress,
    count_files,
)

os.environ["TORCHAUDIO_BACKEND"] = "soundfile"

logger = (
    SnowcrashLoggerBuilder()
    .with_level(logging.INFO)
    .with_datadog()
    .with_file_by_size()
    .with_stdout()
    .build("ai_detect_service.experiments." + __name__)
)


def download_blob(blob, local_dir, destination_filename=None):
    """Download a single blob to local directory"""
    try:
        if not blob.name.endswith("/"):  # Skip directories
            # Use provided destination_filename if available, otherwise fall back to original name
            if destination_filename:
                filename = destination_filename
            else:
                # print("creating destination filename")
                filename = unquote(os.path.basename(blob.name)).replace(" ", "_")
            destination = os.path.join(local_dir, filename)

            if not os.path.exists(destination):
                # logger.info(f"Downloading {blob.name} to {destination}")
                blob.download_to_filename(destination)
                return True
    except Exception as e:
        logger.error(f"Error downloading {blob.name}: {str(e)}")
    return False


def download_audio_files_from_metadata(metadata_df: pd.DataFrame, local_dir: str):
    """Downloads audio files listed in the metadata DataFrame

    Args:
        metadata_df: DataFrame containing metadata with 'filepath' and 'destination_filename' columns
        local_dir: Local directory to save files to
    """
    # Create local directory
    os.makedirs(local_dir, exist_ok=True)

    logger.info(f"Found {len(metadata_df)} files in metadata")

    # Filter out already downloaded files using destination_filename
    existing_files = set(
        os.path.basename(f) for f in glob.glob(os.path.join(local_dir, "*"))
    )
    files_to_download = []
    filenames_to_use = []

    for idx, row in metadata_df.iterrows():
        filepath = row["filepath"]
        # Strip authuser parameter if present
        filepath = filepath.split("?")[0]
        # Use destination_filename if available, otherwise fall back to original name
        if "destination_filename" in metadata_df.columns:
            filename = row["destination_filename"]
        else:
            filename = unquote(os.path.basename(filepath)).replace(" ", "_")

        if filename not in existing_files:
            files_to_download.append(filepath)
            filenames_to_use.append(filename)

    if not files_to_download:
        logger.info("All files already downloaded")
        return

    logger.info(
        f"Downloading {len(files_to_download)} new files out of {len(metadata_df)} total"
    )

    # Group remaining files by bucket for efficient downloading
    storage_client = storage.Client()

    # Process each GCS path and organize by bucket
    bucket_files = {}
    for filepath, filename in zip(files_to_download, filenames_to_use):
        bucket_name = filepath.split("/")[2]
        blob_path = "/".join(filepath.split("/")[3:])
        if bucket_name not in bucket_files:
            bucket_files[bucket_name] = []
        bucket_files[bucket_name].append((blob_path, filename))

    # Download files from each bucket
    num_workers = min(32, mp.cpu_count() * 4)  # Cap at 32 threads
    logger.info(f"Using {num_workers} threads for parallel downloads")

    start_time = time.time()
    completed = 0
    total_files = len(files_to_download)

    for bucket_name, blob_info in bucket_files.items():
        bucket = storage_client.bucket(bucket_name)
        blob_tasks = [(bucket.blob(path), filename) for path, filename in blob_info]

        with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as executor:
            future_to_blob = {
                executor.submit(download_blob, blob, local_dir, filename): blob
                for blob, filename in blob_tasks
            }

            for future in concurrent.futures.as_completed(future_to_blob):
                completed += 1
                if completed % 50 == 0:
                    log_progress(completed, total_files, start_time, "audio downloads")


def download_human_audio(
    bucket_name: str, prefix: str, local_dir: str, remaining_slots: int = None
):
    """Downloads human audio files from a GCP bucket prefix to local directory

    Args:
        bucket_name: Name of the GCS bucket
        prefix: Folder prefix in the bucket to download from
        local_dir: Local directory to save files to
        max_files: Maximum number of files to download (None for all files)
    """
    # Create local directory
    os.makedirs(local_dir, exist_ok=True)

    # Get existing files with transformed filenames
    existing_files = set(
        unquote(os.path.basename(f)).replace(" ", "_")
        for f in glob.glob(os.path.join(local_dir, "*"))
    )
    if existing_files:
        logger.info(f"Found {len(existing_files)} existing files in {local_dir}")

    storage_client = storage.Client()
    bucket = storage_client.bucket(bucket_name)

    # Get list of all potential blobs
    all_blobs = list(bucket.list_blobs(prefix=prefix))
    logger.info(f"Found {len(all_blobs)} total files in bucket")

    # Filter out already downloaded blobs using transformed filenames
    blobs = [
        blob
        for blob in all_blobs
        if not blob.name.endswith("/")
        and unquote(os.path.basename(blob.name)).replace(" ", "_") not in existing_files
    ]

    # Randomly sample from remaining blobs
    random.shuffle(blobs)
    blobs = blobs[:remaining_slots]

    if not blobs:
        logger.info("No new files to download")
        return

    logger.info(f"Downloading {len(blobs)} new files")

    # Use ThreadPoolExecutor for parallel downloads
    num_workers = min(32, mp.cpu_count() * 4)  # Cap at 32 threads
    logger.info(f"Using {num_workers} threads for parallel downloads")

    start_time = time.time()
    completed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as executor:
        future_to_blob = {
            executor.submit(download_blob, blob, local_dir): blob for blob in blobs
        }

        for future in concurrent.futures.as_completed(future_to_blob):
            completed += 1
            if completed % 50 == 0:
                log_progress(completed, len(blobs), start_time, "human audio downloads")


def load_audio_file(audio_path, format_hint=None):
    # If the file is FLAC, try converting it to WAV via ffmpeg.
    if audio_path.lower().endswith(".flac"):
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                wav_path = tmp.name
            subprocess.run(
                ["ffmpeg", "-y", "-i", audio_path, wav_path],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            logger.info(f"Converted flac {audio_path} to {wav_path}")
            waveform, sr = torchaudio.load(wav_path)
            os.remove(wav_path)
            return waveform, sr
        except Exception as e:
            logger.error(f"FLAC conversion failed for {audio_path}: {str(e)}")
            raise e
    else:
        return torchaudio.load(audio_path, format=format_hint)


def main():
    # Add argument parsing
    parser = argparse.ArgumentParser(
        description="Download AI and human audio datasets."
    )
    parser.add_argument(
        "--metadata_path", type=str, help="Path to the metadata CSV file",
        default="/home/benjaminresnick/git/sc-hiro-backend/data/ai_metadata_consolidated_20250320_LWOef.csv"
    )
    args = parser.parse_args()

    mp.set_start_method(
        "spawn", force=True
    )  # Avoid fork issues and reduce shared‐memory pressure

    # Load metadata file
    metadata_path = args.metadata_path
    logger.info(f"Using metadata file: {metadata_path}")

    # Load metadata to get AI file count
    metadata_df = pd.read_csv(metadata_path)
    logger.info(f"Loaded metadata with {len(metadata_df)} samples")

    # for testing, just 100 samples
    # metadata_df = metadata_df.sample(n=100)

    # Split into AI and human samples
    human_metadata_df = metadata_df[metadata_df["model-checkpoint"] == "human"]
    ai_metadata_df = metadata_df[metadata_df["model-checkpoint"] != "human"]

    # Further split AI samples to handle Udio separately
    udio_metadata_df = ai_metadata_df[ai_metadata_df["model-checkpoint"] == "udio"]
    other_ai_metadata_df = ai_metadata_df[ai_metadata_df["model-checkpoint"] != "udio"]

    num_other_ai_files = len(other_ai_metadata_df)
    num_udio_files = len(udio_metadata_df)
    num_human_metadata_files = len(human_metadata_df)
    logger.info(
        f"Found {num_other_ai_files} non-Udio AI files, {num_udio_files} Udio files, "
        f"and {num_human_metadata_files} human files in metadata"
    )

    # Log a few AI paths to verify
    logger.info("Sample AI filepaths from metadata:")
    for path in other_ai_metadata_df["filepath"].sample(
        min(12, len(other_ai_metadata_df))
    ):
        logger.info(f"  {path}")

    # Download non-Udio AI audio first
    download_audio_files_from_metadata(
        metadata_df=other_ai_metadata_df, local_dir="./data/ai"
    )

    # Handle Udio files with limit
    max_udio_files = 13000

    # Count existing Udio files by matching against known Udio filenames
    existing_files = glob.glob("./data/ai/*.*")
    # Get set of Udio filenames from metadata for matching
    udio_filenames = {
        unquote(os.path.basename(filepath)).replace(" ", "_")
        for filepath in udio_metadata_df["filepath"]
    }
    existing_udio_files = sum(
        1 for f in existing_files if os.path.basename(f) in udio_filenames
    )

    logger.info(
        f"Found {existing_udio_files} existing Udio files out of {len(existing_files)} total AI files"
    )

    remaining_udio_files = max(0, max_udio_files - existing_udio_files)
    if remaining_udio_files > 0:
        logger.info(f"Will download up to {remaining_udio_files} additional Udio files")
        # Randomly sample from available Udio files if we have more than we need
        if len(udio_metadata_df) > remaining_udio_files:
            udio_metadata_df = udio_metadata_df.sample(n=remaining_udio_files)
        download_audio_files_from_metadata(
            metadata_df=udio_metadata_df, local_dir="./data/ai"
        )
    else:
        logger.info(
            f"Already have {existing_udio_files} Udio files, "
            f"which meets or exceeds max_udio_files={max_udio_files}"
        )

    # Download human audio from metadata first
    if not human_metadata_df.empty:
        logger.info("Downloading human files from metadata...")
        download_audio_files_from_metadata(
            metadata_df=human_metadata_df, local_dir="./data/human"
        )

    # Calculate how many additional human files we need
    logger.info("disabling additional human files for now TODO: probably don't merge this into dev")
    """
    existing_human_files = count_files("./data/human/*.*")
    max_human_files = 35000
    remaining_human_files = max(0, max_human_files - existing_human_files)

    # Download additional human audio if needed
    if remaining_human_files > 0:
        logger.info(f"Downloading {remaining_human_files} additional human files")
        download_human_audio(
            bucket_name="music-dataset-hooktheory-audio",
            prefix="youtube-scraped",
            local_dir="./data/human",
            remaining_slots=remaining_human_files,
        )
    """


if __name__ == "__main__":
    main()
