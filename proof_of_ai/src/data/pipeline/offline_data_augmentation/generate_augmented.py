#!/usr/bin/env python3
"""
Scalable audio augmentation pipeline for GCS-hosted files.
Processes metadata.csv to generate augmented versions of audio files.
"""

import os
import csv
import random
import tempfile
import subprocess
import logging
import time
import argparse
import concurrent.futures
import psutil
import sys
import signal
import gc
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Tuple, Optional
from datetime import datetime, timedelta

import numpy as np
import librosa
import torchaudio
from scipy import signal as scipy_signal
from pedalboard import Pedalboard, Reverb, PitchShift, Gain
from pedalboard.io import AudioFile
from google.cloud import storage
from tqdm import tqdm

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(funcName)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('augmentation_errors.log')
    ]
)
logger = logging.getLogger(__name__)

# Global storage client to reuse
_storage_client = None

def get_storage_client():
    """Get or create a Google Cloud Storage client."""
    global _storage_client
    if _storage_client is None:
        _storage_client = storage.Client()
    return _storage_client

def time_stretch(audio: np.ndarray, sr: int) -> np.ndarray:
    """
    Apply time stretching while maintaining exact shape.
    Uses a single stretch factor for both channels.
    """
    stretch_factor = random.uniform(0.6, 1.4)
    target_length = int(len(audio[0]) * stretch_factor)
    
    # Resample both channels with the same target length
    stretched = np.stack([
        scipy_signal.resample(ch, target_length)[:len(ch)]
        for ch in audio
    ], axis=0)
        
    return stretched

# Augmentation configurations
AUGMENTATIONS = {
    "pitch_shift": lambda sr: PitchShift(random.uniform(-13.0, 13.0)),
    "time_stretch": lambda sr: lambda audio, sr: time_stretch(audio, sr),
    "reverb": lambda sr: Reverb(
        room_size=random.uniform(0.3, 0.7),  # Random room size
        damping=random.uniform(0.3, 0.7),    # Random damping
        wet_level=random.uniform(0.2, 0.4),  # Random wet/dry mix
        dry_level=random.uniform(0.6, 0.8),  # Random dry level
        width=random.uniform(0.5, 1.0),      # Random stereo width
        freeze_mode=random.random() < 0.1    # 10% chance of freeze mode
    ),
    "noise": lambda sr: lambda audio, sr: np.clip(
        audio + np.random.normal(0, random.uniform(0.005, 0.08), audio.shape), -1.0, 1.0
    ),
    "volume": lambda sr: Gain(gain_db=random.uniform(-12.0, 6.0)),
    "clipping": lambda sr: lambda audio, sr: np.clip(
        audio * random.uniform(1.5, 3.0), -1.0, 1.0
    ),
    "random_combo": lambda sr: lambda audio, sr: apply_random_combo(audio, sr)
}

def parse_gcs_url(url: str) -> Tuple[str, str]:
    """Parse GCS URL into bucket and blob path."""
    assert url.startswith("gs://"), f"Not a GCS URL: {url}"
    path = url[5:]
    bucket, blob = path.split("/", 1)
    return bucket, blob

def load_audio_with_fallbacks(path: str) -> Tuple[np.ndarray, int]:
    """
    Try multiple methods to load audio while preserving original sample rate and channels.
    Attempts: librosa -> torchaudio -> ffmpeg
    """
    waveform = None
    sr = None
    error_msgs = []
    
    # Try librosa with soundfile backend first
    try:
        waveform, sr = librosa.load(path, sr=None, mono=False)
        waveform = np.atleast_2d(waveform)  # Ensure 2D array (channels, samples)
        return waveform, sr
    except Exception as e1:
        error_msgs.append(f"librosa failed: {str(e1)}")
    
    # Try torchaudio as fallback
    try:
        waveform, sr = torchaudio.load(path)
        waveform = waveform.numpy()
        return waveform, sr
    except Exception as e2:
        error_msgs.append(f"torchaudio failed: {str(e2)}")
    
    # Try ffmpeg as last resort
    try:
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
            ffmpeg_path = tmp.name
        
        subprocess.run(
            ['ffmpeg', '-i', path, '-y', ffmpeg_path],
            check=True,
            capture_output=True
        )
        
        waveform, sr = librosa.load(ffmpeg_path, sr=None, mono=False)
        waveform = np.atleast_2d(waveform)
        
        # Clean up temp file
        try:
            os.remove(ffmpeg_path)
        except:
            pass
            
        return waveform, sr
    except Exception as e3:
        error_msgs.append(f"ffmpeg failed: {str(e3)}")
    
    # If we got here, all methods failed
    logger.error(f"All audio loading methods failed for {path}: {'; '.join(error_msgs)}")
    raise Exception(f"Could not load audio file: {path}")

def process_audio_file(
    row: dict,
    output_prefix: str,
) -> bool:
    """
    Process a single audio file:
    1. Download from GCS
    2. Load audio
    3. Apply one random augmentation
    4. Upload result to GCS
    """
    # Use the shared client
    client = get_storage_client()
    
    checkpoint = row["model-checkpoint"]
    src_url = row["filepath"]
    dst_name = row["destination_filename"]

    # Ensure destination filename has .wav extension
    if not dst_name.lower().endswith('.wav'):
        dst_name = os.path.splitext(dst_name)[0] + '.wav'

    # Determine output subpath
    if checkpoint.lower() == "human":
        subpath = f"human/{dst_name}"
    else:
        subpath = f"ai/{checkpoint}/{dst_name}"

    # Log source and destination paths
    logger.debug(f"Processing file: {src_url}")
    logger.debug(f"Destination path: {output_prefix}/augmented/*/{subpath}")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        
        # Download from GCS
        src_bucket, src_blob = parse_gcs_url(src_url)
        infile = tmpdir / dst_name
        
        try:
            logger.debug(f"Downloading from: gs://{src_bucket}/{src_blob}")
            client.bucket(src_bucket).blob(src_blob).download_to_filename(str(infile))
        except Exception as e:
            logger.error(f"Failed to download {src_url}: {str(e)}")
            return False

        try:
            # Load audio
            logger.debug(f"Loading audio file: {infile}")
            audio, sr = load_audio_with_fallbacks(str(infile))
            logger.debug(f"Audio loaded - shape: {audio.shape}, sample rate: {sr}")
            
            # Force remove input file to free disk space
            infile.unlink(missing_ok=True)
        except Exception as e:
            logger.error(f"Failed to load {src_url}: {str(e)}")
            return False

        # Randomly select one augmentation to apply
        aug_name = random.choice(list(AUGMENTATIONS.keys()))
        try:
            # Apply the selected augmentation
            fx = AUGMENTATIONS[aug_name](sr)
            out = fx(audio, sr)

            # Write locally
            local_out = tmpdir / f"{aug_name}_{dst_name}"
            with AudioFile(str(local_out), "w", sr, out.shape[0]) as af:
                af.write(out)
            
            # Explicitly free large arrays
            del audio
            del out
            gc.collect()

            # Upload to GCS
            gcs_path = f"{output_prefix.rstrip('/')}/augmented/{aug_name}/{subpath}"
            dst_bucket, dst_blob = parse_gcs_url(gcs_path)
            
            try:
                client.bucket(dst_bucket).blob(dst_blob).upload_from_filename(str(local_out))
                logger.info(f"Successfully uploaded augmented file to {gcs_path}")
                
                # Force remove output file to free disk space
                local_out.unlink(missing_ok=True)
            except Exception as e:
                logger.error(f"Failed to upload to {gcs_path}: {str(e)}")
                logger.error(f"Please verify the destination bucket exists and you have write permissions")
                return False

        except Exception as e:
            logger.error(f"Failed to process {aug_name} for {src_url}: {str(e)}")
            if "shape" in str(e):
                logger.error(f"Audio shape mismatch - input: {audio.shape}, output: {out.shape if 'out' in locals() else 'N/A'}")
            return False
            
    # Force garbage collection after processing
    gc.collect()
    return True

def apply_random_combo(audio: np.ndarray, sr: int) -> np.ndarray:
    """
    Apply a random subset of augmentations in random order.
    Always applies at least 2 augmentations, up to all of them.
    """
    # Get list of available augmentations (excluding random_combo itself)
    available_augs = list(AUGMENTATIONS.keys())
    available_augs.remove("random_combo")
    
    # Randomly select number of augmentations to apply (2 to all)
    num_augs = random.randint(2, len(available_augs))
    
    # Randomly select which augmentations to apply
    selected_augs = random.sample(available_augs, num_augs)
    
    # Randomly shuffle the order
    random.shuffle(selected_augs)
    
    # Apply each selected augmentation
    result = audio.copy()
    for aug_name in selected_augs:
        try:
            fx = AUGMENTATIONS[aug_name](sr)
            result = fx(result, sr)
            logger.debug(f"Applied {aug_name} - shape: {result.shape}")
        except Exception as e:
            logger.error(f"Error in {aug_name}: {str(e)}")
            logger.error(f"Input shape: {audio.shape}, Current shape: {result.shape}")
            raise
    
    return result

def main():
    # Flag to track if we're already shutting down
    _shutting_down = False
    
    def signal_handler(signum, frame):
        nonlocal _shutting_down
        if _shutting_down:
            # Already shutting down, exit immediately to avoid loops
            return
            
        _shutting_down = True
        logger.warning(f"Received signal {signum}, cleaning up...")
        
        # Only the parent process should clean up children
        if os.getpid() == os.getppid():
            logger.warning("Parent process cleaning up child processes...")
            for proc in psutil.process_iter(['pid', 'name', 'ppid']):
                try:
                    # Only target child Python processes
                    if ('python' in proc.info['name'] and 
                        proc.info['ppid'] == os.getpid() and
                        proc.pid != os.getpid()):
                        logger.info(f"Terminating child process {proc.info['pid']}")
                        proc.terminate()
                except Exception as e:
                    logger.error(f"Error terminating process: {e}")
        
        # Exit forcefully to avoid any hanging
        os._exit(1)
    
    # Set up signal handlers for graceful shutdown
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    parser = argparse.ArgumentParser(description="Generate augmented audio files from GCS")
    parser.add_argument("--metadata_csv", help="Path to metadata CSV file", default="./metadata_ai_metadata_consolidated_20250415_rHqFM.csv")
    parser.add_argument("--output_prefix", default="gs://resampled_proof_of_ai_audio/", 
                       help="GCS output prefix")
    parser.add_argument("--workers", type=int, default=int(os.cpu_count() * 0.85),
                       help="Number of worker processes (default: 70% of CPU cores)")
    parser.add_argument("--batch_size", type=int, default=100,
                       help="Number of files to process before checking memory usage")
    parser.add_argument("--timeout", type=int, default=100,
                       help="Timeout in seconds for each task")
    parser.add_argument("--max_processes", type=int, default=2000,
                       help="Maximum number of files to process before restarting workers (default: 2000)")
    args = parser.parse_args()

    # Initialize storage client
    client = get_storage_client()

    # Verify GCS credentials and bucket access
    try:
        # Test bucket access
        output_bucket = args.output_prefix.split('/')[2]
        logger.info(f"Verifying access to bucket: {output_bucket}")
        logger.info(f"Using {args.workers} workers (70% of {os.cpu_count()} available CPU cores)")
        bucket = client.bucket(output_bucket)
        if not bucket.exists():
            logger.error(f"Destination bucket {output_bucket} does not exist!")
            return
        # Test write permissions
        test_blob = bucket.blob("test_permission")
        test_blob.upload_from_string("test")
        test_blob.delete()
        logger.info("Successfully verified bucket access and permissions")
    except Exception as e:
        logger.error(f"Failed to verify GCS access: {str(e)}")
        logger.error("Please check your credentials and bucket permissions")
        return

    # Read metadata
    tasks = []
    with open(args.metadata_csv, newline="") as f:
        for row in csv.DictReader(f):
            tasks.append(row)
    # shuffle tasks
    random.shuffle(tasks)
    total_tasks = len(tasks)

    logger.info(f"Starting augmentation of {len(tasks)} files with {args.workers} workers")
    logger.info("Progress will be logged every 50 files")
    logger.info(f"Memory usage will be checked every {args.batch_size} files")
    logger.info(f"Task timeout set to {args.timeout} seconds")
    logger.info(f"Workers will be restarted after {args.max_processes} files")

    # Process files in batches to prevent memory leaks
    success = 0
    failures = 0
    total_processed = 0
    start_time = time.time()
    
    # Process in smaller batches to manage memory better
    processed_indices = set()
    
    while total_processed < total_tasks:
        batch_tasks = []
        batch_size = min(args.max_processes, total_tasks - total_processed)
        
        # Select unprocessed tasks
        for i, task in enumerate(tasks):
            if i not in processed_indices and len(batch_tasks) < batch_size:
                batch_tasks.append(task)
                processed_indices.add(i)
        
        if not batch_tasks:
            break
            
        batch_start = time.time()
        logger.info(f"Starting batch of {len(batch_tasks)} files (progress: {total_processed}/{total_tasks})")
        
        batch_success = 0
        last_memory_check = 0
        last_process_check = time.time()
        
        def check_processes():
            nonlocal last_process_check
            current_time = time.time()
            if current_time - last_process_check > 60:  # Check every minute
                logger.info("Checking process states...")
                for proc in psutil.process_iter(['pid', 'name', 'status', 'cpu_percent', 'memory_percent']):
                    if 'python' in proc.info['name'] and 'generate_augmented.py' in ' '.join(proc.cmdline()):
                        logger.info(f"Process {proc.info['pid']}: status={proc.info['status']}, "
                                  f"CPU={proc.info['cpu_percent']}%, MEM={proc.info['memory_percent']:.1f}%")
                last_process_check = current_time
        
        def check_memory_usage():
            process = psutil.Process()
            memory_info = process.memory_info()
            memory_percent = process.memory_percent()
            logger.info(f"Memory usage: {memory_info.rss / 1024 / 1024:.1f}MB ({memory_percent:.1f}%)")
            if memory_percent > 90:
                logger.warning("High memory usage detected! Consider reducing batch size or number of workers.")
        
        # Create a new process pool for each batch
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            # Map tasks to futures
            futures = {}
            for task in batch_tasks:
                future = executor.submit(process_audio_file, task, args.output_prefix)
                futures[future] = task
            
            # Process results as they complete
            pbar = tqdm(
                as_completed(futures),
                total=len(futures),
                desc=f"Batch {len(processed_indices)}/{total_tasks}",
                unit="file",
                bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}, {postfix}]'
            )
            
            for i, future in enumerate(pbar, 1):
                try:
                    # Check process states periodically
                    check_processes()
                    
                    # Check memory usage periodically
                    if i - last_memory_check >= args.batch_size:
                        check_memory_usage()
                        last_memory_check = i
                    
                    # Set timeout for future.result() to prevent hanging
                    result = future.result(timeout=args.timeout)
                    
                    # Log progress every 50 files
                    if i % 50 == 0:
                        elapsed = time.time() - batch_start
                        avg_time = elapsed / i
                        eta = avg_time * (len(batch_tasks) - i)
                        logger.info(
                            f"Progress: {i}/{len(batch_tasks)} files processed in current batch - "
                            f"Total: {total_processed + i}/{total_tasks} - "
                            f"Avg time: {avg_time:.1f}s/file - "
                            f"Batch ETA: {eta/60:.1f}min"
                        )
                    
                    if result:
                        batch_success += 1
                    else:
                        logger.warning(f"Failed to process file {i}/{len(batch_tasks)}")
                except concurrent.futures.TimeoutError:
                    logger.error(f"Task {i} timed out after {args.timeout} seconds")
                    # Try to cancel the future
                    future.cancel()
                except Exception as e:
                    logger.error(f"Task {i} failed with error: {str(e)}")
                    # Log the full traceback for debugging
                    logger.error("Full traceback:", exc_info=True)
        
        # Update counters
        success += batch_success
        failures += len(batch_tasks) - batch_success
        total_processed += len(batch_tasks)
        
        # Force garbage collection between batches
        gc.collect()
        
        # Log batch results
        batch_time = time.time() - batch_start
        logger.info(f"Batch completed: {batch_success}/{len(batch_tasks)} successful")
        logger.info(f"Batch time: {batch_time/60:.1f} minutes")
        logger.info(f"Average time per file in batch: {batch_time/len(batch_tasks):.1f} seconds")
        logger.info(f"Overall progress: {total_processed}/{total_tasks} ({total_processed/total_tasks*100:.1f}%)")

    # Log final results
    total_time = time.time() - start_time
    logger.info(f"Augmentation complete!")
    logger.info(f"Successfully processed {success}/{total_tasks} files ({failures} failed)")
    logger.info(f"Total time: {total_time/60:.1f} minutes")
    logger.info(f"Average time per file: {total_time/total_tasks:.1f} seconds")
    logger.info(f"Success rate: {(success/total_tasks*100):.1f}%")

if __name__ == "__main__":
    main()
