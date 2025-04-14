#!/usr/bin/env python
""" Sound Patrol, 2025

Script to create WebDataset shards for Sound Patrol human/AI detection.
Assumes audio files are already downloaded into separate directories for AI and human.
For each audio file, we:
  • load and (if needed) resample,
  • compute a mel spectrogram,
  • randomly extract a snippet between 20 and 30 seconds,
  • and write the result (with label and model type) to a shard.
"""

import os, glob, time, random, logging, io, subprocess, tempfile, multiprocessing as mp
from urllib.parse import unquote
import hashlib
import argparse

import torch, torchaudio
import webdataset as wds
from proof_of_human_service.experiments.v6.data_pipeline.utils import (
    log_progress,
)
from proof_of_human_service.experiments.v6.data_pipeline.data_augmentation import compression_simulation_augmentation
import pandas as pd
from proof_of_human_service.experiments.v6.config_and_norm import (
    normalize_model_type,
    samples_per_shard,
)
from proof_of_human_service.experiments.v6.data_pipeline.featurizer import (
    extract_features,
)

# Set torchaudio backend
os.environ["TORCHAUDIO_BACKEND"] = "sox_io"

# --- Logging ---
logger = logging.getLogger("create_webdataset")
logger.setLevel(logging.INFO)
ch = logging.StreamHandler()
ch.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
logger.addHandler(ch)
# Add file handler for logging to a dated log file
import datetime
current_date = datetime.datetime.now().strftime("%Y-%m-%d")
log_filename = f"create_dataset_{current_date}.log"
fh = logging.FileHandler(log_filename)
fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
logger.addHandler(fh)
logger.info(f"Logging to {log_filename}")


# Global variable to be set in each worker
global_dedup = None


def init_worker(counter, gpu_ids, dedup):
    global global_worker_counter, worker_device, global_dedup
    global_dedup = dedup
    global_worker_counter = counter
    with global_worker_counter.get_lock():
        worker_id = global_worker_counter.value
        global_worker_counter.value += 1
    assigned_gpu = gpu_ids[worker_id % len(gpu_ids)]
    worker_device = torch.device(f"cuda:{assigned_gpu}")
    torch.cuda.set_device(worker_device)
    print(f"Worker {os.getpid()} assigned to {worker_device}")


# Global worker variable for GPU assignment
global_worker_counter = None
worker_device = None


def load_audio_file(audio_path, format_hint=None, is_inference=False):
    try:
        if audio_path.lower().endswith(".flac"):
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                wav_path = tmp.name
            subprocess.run(
                ["ffmpeg", "-y", "-i", audio_path, wav_path],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            logger.info(f"Converted flac {audio_path} to {wav_path}")
            audio_path = wav_path

        # Open file once: read bytes, compute hash, deduplicate
        with open(audio_path, "rb") as f:
            file_bytes = f.read()

        if not is_inference:
            file_hash = hashlib.md5(file_bytes).hexdigest()
            if file_hash in global_dedup:
                logger.info(f"Skipping duplicate file: {audio_path}")
                return False, None, None
            else:
                global_dedup[file_hash] = True

        waveform, sr = torchaudio.load(audio_path)
        
        # Move waveform to GPU if available (before augmentation)
        device = worker_device if worker_device is not None else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        waveform = waveform.to(device)

        # Apply compression simulation augmentation during training (not inference)
        if not is_inference:
            waveform = compression_simulation_augmentation(waveform, sr, probability=0.25)
            logger.debug(f"Applied compression simulation to {audio_path}")

    except Exception as e:
        logger.error(f"Error loading {audio_path}: {e}")
        return False, None, None
    return True, waveform, sr


def process_file(file_tuple, is_inference=False):
    """
    Given (audio_path, is_ai, model_type, readable_filename), load the file, resample if needed,
    compute a mel spectrogram, take log transform, and extract a random snippet.
    Returns (success, snippet, is_ai, model_type, readable_filename).
    """
    audio_path, is_ai, model_type, readable_filename = file_tuple
    logger.debug(f"Processing {audio_path}")
    try:
        device = (
            worker_device
            if worker_device is not None
            else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        )
        logger.debug(f"Loading audio file {audio_path}")
        success, waveform, sr = load_audio_file(
            audio_path,
            format_hint="mp3" if audio_path.endswith(".mp3") else None,
            is_inference=is_inference,
        )
        if not success:
            return False, None, is_ai, model_type, readable_filename
        logger.debug(f"Loaded audio file {audio_path}")
        chunk_tuples = extract_features(
            waveform, sr, device, is_inference
        )
        if is_inference:
            # Handle the new structured format
            if chunk_tuples and len(chunk_tuples) > 0:
                temporal_name = chunk_tuples[0][0]
                frequency_name = chunk_tuples[0][2]
                standard_name = chunk_tuples[0][4]
                #logger.info(
                #    f"generated {len(chunk_tuples)} {temporal_name} {standard_name} {frequency_name} chunk pairs"
                #)
        return True, chunk_tuples, is_ai, model_type, readable_filename
    except Exception as e:
        logger.error(f"Error in process file {audio_path}: {e}")
        return False, None, is_ai, model_type, readable_filename


def process_subset(
    file_subset,
    shard_prefix,
    subset_name,
    samples_per_shard,
    dedup,
):
    """
    Processes a list of file tuples into WebDataset shards.
    Each sample dict includes:
      "__key__": unique key,
      "temporal_spec.pth": temporal spectrogram snippet tensor,
      "frequency_spec.pth": frequency spectrogram snippet tensor,
      "readable_filename.txt": readable filename,
      "label.cls": 1 for AI, 0 for human,
      "modeltype.cls": model type string.
    """
    # Group files by model_type
    model_type_files = {}
    for file_tuple in file_subset:
        _, is_ai, model_type, readable_filename = file_tuple
        if model_type not in model_type_files:
            model_type_files[model_type] = []
        model_type_files[model_type].append(file_tuple)
    
    logger.info(f"[{subset_name}] Grouped files by model type:")
    for model_type, files in model_type_files.items():
        logger.info(f"  {model_type}: {len(files)} files")
    
    # Process each model type separately
    for model_type, files in model_type_files.items():
        # Create model-specific directory
        model_shard_prefix = f"{shard_prefix}/{model_type}/shard"
        os.makedirs(os.path.dirname(model_shard_prefix), exist_ok=True)
        
        writer = wds.ShardWriter(f"{model_shard_prefix}-%05d.tar", maxcount=samples_per_shard)
        sample_count = 0
        shard_id = 0
        start_time = time.time()

        num_workers = 8
        counter = mp.Value("i", 0)
        
        # Detect available GPUs dynamically
        available_gpus = list(range(torch.cuda.device_count()))
        logger.info(f"Detected {len(available_gpus)} available GPUs: {available_gpus}")

        pool = mp.Pool(
            num_workers, initializer=init_worker, initargs=(counter, available_gpus, dedup)
        )
        batch_size = 100
        total_files = len(files)
        total_chunks = 0
        failed_files = 0
        
        for batch_start in range(0, total_files, batch_size):
            batch = files[batch_start : batch_start + batch_size]
            results = pool.map(
                process_file,
                batch,
            )
            for i, (success, chunks, is_ai, model_type, readable_filename) in enumerate(
                results
            ):
                if not success:
                    failed_files += 1
                    continue
                for (
                    temporal_name,
                    temporal_chunk,
                    frequency_name,
                    frequency_chunk,
                    standard_name,
                    standard_chunk,
                ) in chunks:
                    sample_dict = {
                        "__key__": f"{shard_id:05d}-{sample_count}",
                        f"{temporal_name}.pth": temporal_chunk.cpu(),
                        f"{frequency_name}.pth": frequency_chunk.cpu(),
                        f"{standard_name}.pth": standard_chunk.cpu(),
                        "label.cls": 1 if is_ai else 0,
                        "modeltype.cls": model_type,
                        "readable_filename.txt": readable_filename,
                    }
                    
                    # Log information for the very first sample dict
                    if sample_count == 0:
                        logger.info(f"First sample details for {model_type}:")
                        logger.info(f"  Readable filename: {readable_filename}")
                        logger.info(f"  {temporal_name} shape: {temporal_chunk.shape}")
                        logger.info(f"  {frequency_name} shape: {frequency_chunk.shape}")
                        logger.info(f"  {standard_name} shape: {standard_chunk.shape}")
                        logger.info(f"  Model type: {model_type}")
                        logger.info(f"  Label: {'AI' if is_ai else 'Human'}")
                    
                    writer.write(sample_dict)
                    sample_count += 1
                    total_chunks += 1
                global_i = batch_start + i
                if (global_i + 1) % 100 == 0:
                    log_progress(
                        global_i + 1,
                        len(files),
                        start_time,
                        f"{subset_name} {model_type} audio files",
                    )
                    logger.info(f"({subset_name} {model_type}) Created {total_chunks} chunks so far")
        writer.close()
        pool.close()
        pool.join()
        logger.info(f"[{subset_name}] Completed shard creation for model type {model_type}.")
        logger.info(
            f"[{subset_name} {model_type}] Number of unique files: {len(dedup)}, relative to total files: {total_files}"
        )


def main():
    # Add argument parsing
    parser = argparse.ArgumentParser(
        description="Create WebDataset shards for AI detection."
    )
    parser.add_argument(
        "--metadata_path", type=str, help="Path to the metadata CSV file",
        default="/home/benjaminresnick/git/sc-hiro-backend/data/ai_metadata_consolidated_20250320_LWOef.csv"
    )
    parser.add_argument(
        "--shard-prefix", type=str, help="Prefix for the shard files",
        default="supplemental_march_26"
    )
    args = parser.parse_args()

    mp.set_start_method("spawn", force=True)

    metadata_path = args.metadata_path
    metadata_df = pd.read_csv(metadata_path)

    logger.info(f"Found {len(metadata_df)} files from metadata at {metadata_path}")
    logger.info(metadata_df["model-checkpoint"].value_counts())

    # Directories: adjust as needed
    ai_audio_dir = "./data/ai"
    human_audio_dir = "./data/human"

    # Build list of files with (path, is_ai, model_type) based on metadata_df
    file_info = []
    model_type_files = {}

    for _, row in metadata_df.iterrows():
        # Use destination_filename from metadata which is already normalized and unique
        destination_filename = row["destination_filename"]
        readable_filename = row["filepath"]
        if row["model-checkpoint"].lower() == "human":
            # For human audio, use the human audio directory
            full_path = os.path.join(human_audio_dir, destination_filename)
            if os.path.exists(full_path):
                file_info.append((full_path, False, "human"))
                if "human" not in model_type_files:
                    model_type_files["human"] = []
                model_type_files["human"].append(
                    (full_path, False, "human", readable_filename)
                )
        else:
            # For AI audio, use the AI audio directory and normalize the model type
            full_path = os.path.join(ai_audio_dir, destination_filename)
            if os.path.exists(full_path):
                model_type = normalize_model_type(row["model-checkpoint"])
                file_info.append((full_path, True, model_type, readable_filename))
                if model_type not in model_type_files:
                    model_type_files[model_type] = []
                model_type_files[model_type].append(
                    (full_path, True, model_type, readable_filename)
                )

    # Add human files that aren't in metadata but exist in human_audio_dir
    human_files_in_metadata = {
        os.path.basename(path)
        for path, is_ai, _, _ in model_type_files.get("human", [])
    }

    # Find all audio files in human directory
    additional_human_files = 0
    max_additional_human_files = 3000
    logger.info("disabling additional human files for now. TODO fully deprecate, and pull these in via standard metadata pipeline")
    """
    for human_file in glob.glob(os.path.join(human_audio_dir, "*.*")):
        if human_file.lower().endswith((".mp3", ".wav", ".flac")):
            filename = os.path.basename(human_file)
            # Only add if not already included from metadata
            if filename not in human_files_in_metadata:
                file_info.append((human_file, False, "human"))
                if "human" not in model_type_files:
                    model_type_files["human"] = []
                model_type_files["human"].append(
                    (human_file, False, "human", human_file)
                )
                additional_human_files += 1
                if additional_human_files >= max_additional_human_files:
                    break
    """

    logger.info(
        f"Added {len(model_type_files['human']) - len(human_files_in_metadata)} additional human files from {human_audio_dir}"
    )

    # Print counts by model type
    logger.info("\nFile counts by model type:")
    for model_type, files in model_type_files.items():
        logger.info(f"{model_type}: {len(files)}")

    # print out a few unknown files
    logger.info(metadata_df["model-checkpoint"].value_counts())

    # print human files count
    logger.info(f"Human files count: {len(model_type_files['human'])}")

    # First ensure we have a certain minimum number of each model type for validation
    val_files = []
    remaining_files = []

    for model_type, files in model_type_files.items():
        random.shuffle(files)

        if model_type == "stable-audio":
            val_files.extend(files[:5])
            remaining_files.extend(files[5:])
        elif model_type == "audiogen":
            val_files.extend(files[:8])
            remaining_files.extend(files[8:])
        elif model_type == "riffusion":
            val_files.extend(files[:30])
            remaining_files.extend(files[30:])
        else:
            val_files.extend(files[:50])
            remaining_files.extend(files[50:])

    # Calculate how many more validation files we need
    total = len(file_info)
    train_split = 0.95
    target_val_size = int(total * (1 - train_split))
    additional_val_needed = max(0, target_val_size - len(val_files))

    # Randomly select remaining validation files
    random.shuffle(remaining_files)
    val_files.extend(remaining_files[:additional_val_needed])
    train_files = remaining_files[additional_val_needed:]

    # Shuffle both sets
    random.shuffle(train_files)
    random.shuffle(val_files)
    logger.info(
        f"Total files: {total}; Train: {len(train_files)}; Val: {len(val_files)}"
    )

    logger.info(f"TEST Train files: {len(train_files)}; Val files: {len(val_files)}")

    # Define output shard prefixes - now these will be parent directories for model-specific shards
    train_prefix = f"./data/{args.shard_prefix}/train"
    val_prefix = f"./data/{args.shard_prefix}/val"
    os.makedirs(train_prefix, exist_ok=True)
    os.makedirs(val_prefix, exist_ok=True)

    manager = mp.Manager()
    dedup = manager.dict()

    logger.info("Processing TRAIN subset...")
    process_subset(
        train_files,
        train_prefix,
        "TRAIN",
        samples_per_shard,
        dedup,
    )
    logger.info("Processing VAL subset...")
    process_subset(
        val_files,
        val_prefix,
        "VAL",
        samples_per_shard,
        dedup,
    )
    logger.info("WebDataset shard creation complete.")

    # Clear cache
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
