#!/usr/bin/env python3
""" Full Benchmark Script

Downloads and evaluates all audio subsets from the proof_of_human_march_test_set bucket,
organizing results by category and providing comprehensive metrics.

Use the --download flag to download the files from GCS to the local directory.
"""

import argparse
import pandas as pd
import datetime
import os
from tabulate import tabulate
from google.cloud import storage
import concurrent.futures
from tqdm import tqdm
import glob

from proof_of_human_service.experiments.v6.inference.metrics import calculate_metrics
from proof_of_human_service.experiments.v6.inference.confidence_calibration import (
    PredictionCalibrator,
)
from proof_of_human_service.experiments.v6.inference.provider_reports import (
    HUMAN_FOLDERS,
    get_vocal_deepfake_categories,
    generate_provider_reports
)
from proof_of_human_service.experiments.v6.inference.benchmark_utils import (
    run_benchmark_evaluation,
    generate_summary_report,
)
from proof_of_human_service.experiments.v6.inference.provider_reports import SONG_MODEL_MAPPING, VOCAL_DEEPFAKE_MAPPING
    
# Define constants
GCS_BUCKET_NAME = "proof_of_human_march_test_set"
LOCAL_BASE_DIR = "./data/full_benchmark"

# Define valid audio extensions
AUDIO_EXTENSIONS = ('.mp3', '.wav', '.ogg')


def download_files_from_gcs(bucket_name, local_base_dir, max_workers=16):
    """
    Download all files from GCS bucket to local directory, preserving folder structure.
    Only downloads files that don't already exist locally.
    
    Args:
        bucket_name: Name of GCS bucket
        local_base_dir: Local directory to save files
        max_workers: Maximum number of concurrent download workers
    """
    storage_client = storage.Client()
    bucket = storage_client.bucket(bucket_name)
    blobs = list(bucket.list_blobs())
    
    # Filter for audio files
    audio_blobs = [b for b in blobs if b.name.endswith(AUDIO_EXTENSIONS)]
    
    print(f"Found {len(audio_blobs)} audio files in gs://{bucket_name}")
    
    # Create a function to download a single file
    def download_blob(blob):
        local_path = os.path.join(local_base_dir, blob.name)
        os.makedirs(os.path.dirname(local_path), exist_ok=True)
        
        # Only download if file doesn't exist
        if not os.path.exists(local_path):
            blob.download_to_filename(local_path)
            return True
        return False
    
    # Use ThreadPoolExecutor for parallel downloads
    downloaded_count = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(download_blob, blob) for blob in audio_blobs]
        for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc="Downloading"):
            if future.result():
                downloaded_count += 1
    
    print(f"Downloaded {downloaded_count} new files, {len(audio_blobs) - downloaded_count} files already existed")


def get_folder_structure(base_dir):
    """
    Scans the local directory to identify folders and subfolders with audio files.
    Handles up to 3 levels of folder hierarchy by combining deeper levels as needed.
    
    Args:
        base_dir: Base directory to scan
        
    Returns:
        list: List of tuples (path, category, subcategory)
    """
    folder_structure = []
    
    # List top-level directories (categories)
    for category in os.listdir(base_dir):
        category_path = os.path.join(base_dir, category)
        if not os.path.isdir(category_path):
            continue
            
        # Check if this category has direct audio files
        if any(f.endswith(AUDIO_EXTENSIONS) for f in os.listdir(category_path)):
            folder_structure.append((category_path, category, None))
            continue
            
        # Check for subdirectories (potential subcategories)
        has_subcategories = False
        for subcategory in os.listdir(category_path):
            subcategory_path = os.path.join(category_path, subcategory)
            if not os.path.isdir(subcategory_path):
                continue
                
            # Check if the subcategory has audio files
            if any(f.endswith(AUDIO_EXTENSIONS) for f in os.listdir(subcategory_path)):
                folder_structure.append((subcategory_path, category, subcategory))
                has_subcategories = True
            else:
                # Check for sub-subdirectories with audio files (deeper hierarchy)
                for subsubcategory in os.listdir(subcategory_path):
                    subsubcategory_path = os.path.join(subcategory_path, subsubcategory)
                    if not os.path.isdir(subsubcategory_path):
                        continue
                        
                    if any(f.endswith(AUDIO_EXTENSIONS) for f in os.listdir(subsubcategory_path)):
                        # Combine subcategory and subsubcategory for the label
                        combined_subcategory = f"{subcategory}/{subsubcategory}"
                        folder_structure.append((subsubcategory_path, category, combined_subcategory))
                        has_subcategories = True
        
        # If no subcategories found with audio, check if category contains subdirs but no audio directly
        if not has_subcategories and not any(f.endswith(AUDIO_EXTENSIONS) for f in os.listdir(category_path)):
            print(f"Warning: {category} has subdirectories but no audio files found at any level")
    
    return folder_structure

def check_folder_structure(folder_structure):
    """
    Checks the folder structure for potential issues.
    
    Args:
        folder_structure: List of tuples (path, category, subcategory)
    """
    # Count files in each folder
    folder_counts = {}
    print("\nChecking folder structure:")
    
    for folder_path, category, subcategory in folder_structure:
        # Count audio files
        audio_count = len([f for f in os.listdir(folder_path) if f.endswith(AUDIO_EXTENSIONS)])
        
        key = f"{category}/{subcategory}" if subcategory else category
        folder_counts[key] = audio_count
        
        if audio_count == 0:
            print(f"Warning: No audio files found in {key}")
    
    # Check if expected models have folders
    top_level_categories = set(category for _, category, _ in folder_structure)
    
    for model_key in list(SONG_MODEL_MAPPING.keys()) + list(VOCAL_DEEPFAKE_MAPPING.keys()):
        if "/" not in model_key and model_key not in folder_counts and model_key not in top_level_categories:
            print(f"Warning: Expected folder {model_key} not found")
    
    print(f"Found {len(folder_counts)} folders with audio files")


def load_results_from_cache(cache_file, checkpoint_filepath):
    """
    Loads benchmark results from a previously saved detailed results file.
    
    Args:
        cache_file: Path to the cached detailed results CSV file
        checkpoint_filepath: Path to the model checkpoint (used to verify cache validity)
        
    Returns:
        tuple: (all_results_df, all_metrics) or (None, None) if cache not usable
    """
    if not os.path.exists(cache_file):
        print(f"Cache file {cache_file} not found")
        return None, None
    
    try:
        print(f"Loading results from cache: {cache_file}")
        all_results_df = pd.read_csv(cache_file)
        
        # Check if the dataframe has the required columns
        required_columns = ['is_human', 'human_probability', 'ground_truth', 'category', 'subcategory']
        missing_columns = [col for col in required_columns if col not in all_results_df.columns]
        
        if missing_columns:
            print(f"Cache file is missing required columns: {missing_columns}")
            return None, None
        
        # Calculate metrics for each folder
        all_metrics = {}
        
        # Group by category and subcategory
        for (category, subcategory), group_df in all_results_df.groupby(['category', 'subcategory']):
            key = f"{category}/{subcategory}" if not pd.isna(subcategory) and subcategory else category
            all_metrics[key] = calculate_metrics(group_df)
            
        print(f"Successfully loaded results for {len(all_metrics)} folders and {len(all_results_df)} files")
        return all_results_df, all_metrics
        
    except Exception as e:
        print(f"Error loading results from cache: {e}")
        return None, None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint_filepath",
        nargs='+',
        default=["./wandb_logs/audio_ai_aggregator_v4/emiivsfr/checkpoints/best-epoch=47-val_loss_final=0.03-val_acc_final=0.99.ckpt",
                 "./wandb_logs/audio_ai_aggregator_v4/0621j17j/checkpoints/periodic-epochepoch=56.ckpt"],
        help="Path to model checkpoint(s). Can provide multiple."
    )
    parser.add_argument(
        "--download", 
        action="store_true",
        help="Download files from GCS (skip if files already exist locally)"
    )
    parser.add_argument(
        "--local_dir", 
        default=LOCAL_BASE_DIR,
        help="Local directory to store/read files"
    )
    parser.add_argument(
        "--no-calibration",
        action="store_true",
        help="Disable confidence calibration"
    )
    parser.add_argument(
        "--use-cache",
        action="store_true",
        help="Use cached results if available instead of running inference"
    )
    parser.add_argument(
        "--cache-file",
        help="Specific cache file to use (defaults to [date]_[model]_detailed_results.csv)"
    )
    parser.add_argument(
        "--target-folder",
        help="Test only a specific folder (e.g., 'sonauto')"
    )
    parser.add_argument(
        "--savefile",
        default="ensemble_v1",
        help="Base filename to use for saving results (default: ensemble_v1)"
    )
    args = parser.parse_args()
    
    # Download files if requested
    if args.download:
        print(f"Downloading files from gs://{GCS_BUCKET_NAME} to {args.local_dir}...")
        download_files_from_gcs(GCS_BUCKET_NAME, args.local_dir)
    
    # Initialize confidence calibrator if needed
    calibrator = None if args.no_calibration else PredictionCalibrator()
    
    # Get folder structure
    folder_structure = get_folder_structure(args.local_dir)
    
    # Filter to target folder if specified
    if args.target_folder:
        original_folder_count = len(folder_structure)
        folder_structure = [
            (path, category, subcategory) 
            for path, category, subcategory in folder_structure 
            if category == args.target_folder
        ]
        print(f"Filtered from {original_folder_count} folders to {len(folder_structure)} matching '{args.target_folder}'")
        
        if not folder_structure:
            print(f"No folders found matching '{args.target_folder}'")
            return
    
    # Check folder structure for issues
    check_folder_structure(folder_structure)
    
    print(f"Found {len(folder_structure)} folders to evaluate")
    
    # Set up the model name and date for filenames
    model_name = args.savefile  # Use the savefile argument instead of the checkpoint path
    current_date = datetime.datetime.now().strftime('%Y%m%d')
    
    # Try loading from cache if requested
    all_results_df = None
    all_metrics = None
    
    if args.use_cache:
        # Determine cache file to use
        cache_file = args.cache_file
        if not cache_file:
            # Look for most recent detailed results file matching the model name
            pattern = f"*_{model_name}_detailed_results.csv"
            matching_files = sorted(glob.glob(pattern), key=os.path.getmtime, reverse=True)
            
            if matching_files:
                cache_file = matching_files[0]
                print(f"Using most recent cache file: {cache_file}")
            else:
                print(f"No cache file found matching pattern: {pattern}")
        
        if cache_file:
            all_results_df, all_metrics = load_results_from_cache(cache_file, args.checkpoint_filepath)
    
    # Run benchmark evaluation if we don't have results from cache
    if all_results_df is None or all_metrics is None:
        all_results_df, all_metrics = run_benchmark_evaluation(
            args.checkpoint_filepath, 
            folder_structure, 
            calibrator
        )
    
    # Continue with reporting if we have results
    if not all_results_df.empty:
        # Get vocal deepfake categories for filtering
        vocal_deepfake_categories = get_vocal_deepfake_categories()
        
        # Generate summary report
        table_data, headers, overall_metrics = generate_summary_report(
            all_results_df, 
            all_metrics, 
            vocal_deepfake_categories
        )
        
        # Print summary table
        print("\n===== BENCHMARK SUMMARY =====")
        print(tabulate(table_data, headers=headers, tablefmt="grid"))
        
        # Save results to CSV (only if we ran inference, not if loaded from cache)
        if not args.use_cache:
            detailed_filename = f"{current_date}_{model_name}_detailed_results.csv"
            detailed_df = all_results_df.drop(
                columns=[
                    "chunk_human_probabilities",
                    "chunk_model_types",
                    "chunk_model_type_probabilities",
                ],
                errors='ignore'  # Ignore columns that don't exist
            )
            detailed_df.to_csv(detailed_filename)
            print(f"Saved detailed results to {detailed_filename}")
            
            # Save summary table
            summary_filename = f"{current_date}_{model_name}_summary.csv"
            summary_df = pd.DataFrame(table_data, columns=headers)
            summary_df.to_csv(summary_filename, index=False)
            print(f"Saved summary to {summary_filename}")
        
        # Print confusion matrix
        print("\nOverall Confusion Matrix (excluding vocal deepfakes):")
        print(f"True Positives: {overall_metrics['true_positives']}")
        print(f"True Negatives: {overall_metrics['true_negatives']}")
        print(f"False Positives: {overall_metrics['false_positives']}")
        print(f"False Negatives: {overall_metrics['false_negatives']}")
        
        # Generate provider-based reports
        generate_provider_reports(all_results_df, all_metrics, current_date, model_name)
    else:
        print("No files were processed.")


if __name__ == "__main__":
    main()
