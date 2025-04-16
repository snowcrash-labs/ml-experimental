"""Snowcrash, 2024
- Downloads audio files from GCP buckets in batches
- Resamples AI and human audio files to 24kHz, 16-bit, mono
- Saves the modified files directly to new GCP buckets in a more organized way
- Uses streaming approach to avoid storing all files locally
- Parallel processing with CPU

Destination buckets:
resampled_proof_of_ai_audio/ai/musicgen_small/*.wav
resampled_proof_of_ai_audio/ai/musicldm/*.wav
resampled_proof_of_ai_audio/ai/foo/*.wav
resampled_proof_of_ai_audio/ai/musicgen_large/*.wav
resampled_proof_of_ai_audio/ai/musicgen_medium/*.wav
resampled_proof_of_ai_audio/human/*.wav
Where *.wav is destination filename

Also uploads input metadata to a new GCP bucket:
resampled_proof_of_ai_audio/metadata/*.csv
"""

import os
import logging
import sys
import argparse
import tempfile
import subprocess
import concurrent.futures
import pandas as pd
from google.cloud import storage
import torchaudio
import librosa
import soundfile as sf
from urllib.parse import unquote
import time
import random
import multiprocessing as mp
import torch
import numpy as np
from typing import List, Tuple, Optional
from datetime import timedelta

# Add project root to Python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.append(project_root)

os.environ["TORCHAUDIO_BACKEND"] = "soundfile"

logger = logging.getLogger(__name__)

# Constants
TARGET_SAMPLE_RATE = 24000
TARGET_CHANNELS = 1
TARGET_BITS = 16
BATCH_SIZE = 1000  # Number of files to process in each batch
TEMP_DIR = tempfile.mkdtemp()  # Directory for temporary files

def format_time_remaining(seconds: float) -> str:
    """Format time remaining in a human-readable format."""
    delta = timedelta(seconds=int(seconds))
    days = delta.days
    hours, remainder = divmod(delta.seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    
    parts = []
    if days > 0:
        parts.append(f"{days}d")
    if hours > 0:
        parts.append(f"{hours}h")
    if minutes > 0:
        parts.append(f"{minutes}m")
    if seconds > 0 and not parts:
        parts.append(f"{seconds}s")
    
    return " ".join(parts) if parts else "0s"

class AudioProcessor:
    def __init__(self):
        pass
        
    def load_audio_with_fallback(self, temp_path: str) -> Tuple[np.ndarray, int]:
        """Load audio file with multiple fallback options.
        
        Args:
            temp_path: Path to the audio file
            
        Returns:
            tuple[np.ndarray, int]: (waveform, sample_rate)
        """
        try:
            # Try librosa with soundfile backend first
            waveform, sr = librosa.load(temp_path, sr=TARGET_SAMPLE_RATE, mono=True)
            return waveform, sr
        except Exception as e1:
            logger.warning(f"librosa with soundfile failed for {temp_path}: {str(e1)}")
            try:
                # Try torchaudio as fallback
                waveform, sr = torchaudio.load(temp_path)
                waveform = waveform.numpy()
                if waveform.ndim > 1:
                    waveform = waveform.mean(axis=0)  # Convert to mono
                if sr != TARGET_SAMPLE_RATE:
                    waveform = librosa.resample(waveform, orig_sr=sr, target_sr=TARGET_SAMPLE_RATE)
                return waveform, TARGET_SAMPLE_RATE
            except Exception as e2:
                logger.warning(f"torchaudio fallback failed for {temp_path}: {str(e2)}")
                try:
                    # Try ffmpeg as last resort
                    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
                        ffmpeg_path = tmp.name
                    subprocess.run(
                        ['ffmpeg', '-i', temp_path, '-ar', str(TARGET_SAMPLE_RATE), 
                         '-ac', '1', '-y', ffmpeg_path],
                        check=True,
                        capture_output=True
                    )
                    waveform, sr = librosa.load(ffmpeg_path, sr=TARGET_SAMPLE_RATE, mono=True)
                    os.remove(ffmpeg_path)
                    return waveform, sr
                except Exception as e3:
                    logger.error(f"All audio loading methods failed for {temp_path}: {str(e3)}")
                    raise
        
    def process_audio(self, audio_path: str, format_hint: str = None) -> Tuple[bool, str]:
        """Process a single audio file: download, resample, and convert to target format.
        
        Args:
            audio_path: Path to the audio file in GCS
            format_hint: Optional format hint for audio loading
            
        Returns:
            tuple[bool, str]: (success, path to processed file)
        """
        temp_path = None
        try:
            # Create temporary file for processing
            temp_path = os.path.join(TEMP_DIR, f"temp_{os.urandom(8).hex()}.wav")

            # Download file from GCS
            storage_client = storage.Client()
            bucket_name = audio_path.split("/")[2]
            blob_path = "/".join(audio_path.split("/")[3:])
            bucket = storage_client.bucket(bucket_name)
            blob = bucket.blob(blob_path)
            blob.download_to_filename(temp_path)

            # Load audio with fallback options
            waveform, sr = self.load_audio_with_fallback(temp_path)
            
            # Convert to 16-bit
            waveform = (waveform * 32767).astype(np.int16)
            
            # Save processed file using soundfile
            sf.write(temp_path, waveform, TARGET_SAMPLE_RATE, 'PCM_16')
            
            return True, temp_path
            
        except Exception as e:
            logger.error(f"Error processing {audio_path}: {str(e)}")
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)
            return False, None

def upload_processed_file(processed_path: str, destination_path: str) -> bool:
    """Upload a processed audio file to GCS.
    
    Args:
        processed_path: Path to the processed audio file
        destination_path: Destination path in GCS
        
    Returns:
        bool: True if upload was successful
    """
    try:
        if not os.path.exists(processed_path):
            logger.error(f"Processed file not found: {processed_path}")
            return False
            
        storage_client = storage.Client()
        bucket_name = destination_path.split("/")[2]
        blob_path = "/".join(destination_path.split("/")[3:])
        bucket = storage_client.bucket(bucket_name)
        blob = bucket.blob(blob_path)
        
        blob.upload_from_filename(processed_path)
        return True
    except Exception as e:
        logger.error(f"Error uploading {destination_path}: {str(e)}")
        return False
    finally:
        # Clean up processed file only after successful upload
        if processed_path and os.path.exists(processed_path):
            os.remove(processed_path)

def process_file(row, processor):
    """Process a single file from the metadata.
    
    Args:
        row: Dictionary containing file metadata
        processor: AudioProcessor instance to use
        
    Returns:
        int: 1 if successful, 0 if failed
    """
    source_path = row["filepath"]
    model_type = row["model-checkpoint"]
    destination_filename = row["destination_filename"]
    
    # Normalize extension to .wav
    base_name = os.path.splitext(destination_filename)[0]
    destination_filename = f"{base_name}.wav"
    
    # Determine destination path based on model type
    if model_type.lower() == "human":
        destination_path = f"gs://resampled_proof_of_ai_audio/human/{destination_filename}"
    else:
        destination_path = f"gs://resampled_proof_of_ai_audio/ai/{model_type}/{destination_filename}"
    
    # Process and upload file
    success, processed_path = processor.process_audio(source_path)
    if success:
        upload_success = upload_processed_file(processed_path, destination_path)
        return 1 if upload_success else 0
    return 0

def process_batch_parallel(
    metadata_batch: pd.DataFrame,
    num_workers: int
) -> Tuple[int, int, float]:
    """Process a batch of files from metadata in parallel.
    
    Args:
        metadata_batch: DataFrame containing metadata for a batch of files
        num_workers: Number of parallel workers to use
        
    Returns:
        tuple[int, int, float]: (number of successful files, number of failed files, processing time)
    """
    start_time = time.time()
    success_count = 0
    fail_count = 0
    
    # Create a pool of processors
    processors = [AudioProcessor() for _ in range(num_workers)]
    
    # Process files in parallel
    with mp.Pool(processes=num_workers) as pool:
        # Create a list of (row, processor) tuples for each file
        tasks = [(row, processors[i % num_workers]) 
                for i, row in enumerate(metadata_batch.to_dict('records'))]
        results = pool.starmap(process_file, tasks)
    
    # Count successes and failures
    success_count = sum(results)
    fail_count = len(metadata_batch) - success_count
    
    processing_time = time.time() - start_time
    return success_count, fail_count, processing_time

def main():
    parser = argparse.ArgumentParser(
        description="Process and upload audio files to GCS."
    )
    parser.add_argument(
        "--metadata_path", 
        type=str, 
        help="Path to the metadata CSV file",
        default="/home/benjaminresnick/git/ml-experimental/proof_of_ai/data/ai_metadata_consolidated_20250415_rHqFM.csv"
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=mp.cpu_count(),
        help="Number of parallel workers to use"
    )
    args = parser.parse_args()

    # Load metadata
    metadata_df = pd.read_csv(args.metadata_path)
    logger.info(f"Loaded metadata with {len(metadata_df)} files")
    print(f"Loaded metadata with {len(metadata_df)} files")
    
    logger.info("Using CPU for processing")

    # Process files in batches
    total_success = 0
    total_fail = 0
    start_time = time.time()
    batch_times = []
    
    for batch_start in range(0, len(metadata_df), BATCH_SIZE):
        batch_end = min(batch_start + BATCH_SIZE, len(metadata_df))
        batch = metadata_df.iloc[batch_start:batch_end]
        
        batch_num = batch_start//BATCH_SIZE + 1
        total_batches = (len(metadata_df) + BATCH_SIZE - 1)//BATCH_SIZE
        
        logger.info(f"Processing batch {batch_num} of {total_batches}")
        
        success, fail, batch_time = process_batch_parallel(
            batch,
            num_workers=args.num_workers
        )
        total_success += success
        total_fail += fail
        batch_times.append(batch_time)
        
        # Calculate average time per batch and estimate remaining time
        avg_batch_time = sum(batch_times) / len(batch_times)
        remaining_batches = total_batches - batch_num
        estimated_remaining = avg_batch_time * remaining_batches
        
        print(
            f"audio processing and upload (est. remaining: {format_time_remaining(estimated_remaining)})"
        )
    
    # Upload metadata to GCS
    metadata_destination = f"gs://resampled_proof_of_ai_audio/metadata/{os.path.basename(args.metadata_path)}"
    storage_client = storage.Client()
    bucket_name = metadata_destination.split("/")[2]
    blob_path = "/".join(metadata_destination.split("/")[3:])
    bucket = storage_client.bucket(bucket_name)
    blob = bucket.blob(blob_path)
    blob.upload_from_filename(args.metadata_path)
    
    total_time = time.time() - start_time
    logger.info(f"Processing complete. Success: {total_success}, Failed: {total_fail}")
    logger.info(f"Total processing time: {format_time_remaining(total_time)}")
    logger.info(f"Average time per batch: {format_time_remaining(sum(batch_times)/len(batch_times))}")
    logger.info(f"Metadata uploaded to {metadata_destination}")

if __name__ == "__main__":
    main()
