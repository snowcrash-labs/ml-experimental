#!/usr/bin/env python3
""" Run Sonics benchmark script

Runs inference and evaluation on all Sonics benchmark folders,
which contain various AI-generated audio samples.
"""

import argparse
import pandas as pd
import numpy as np
import datetime
import os
import glob
from tabulate import tabulate

from proof_of_human_service.experiments.v6.inference.aggregator_inference import (
    run_inference_on_dir,
)
from proof_of_human_service.experiments.v6.inference.metrics import calculate_metrics
from proof_of_human_service.experiments.v6.inference.confidence_calibration import (
    PredictionCalibrator,
)


def evaluate_folder(checkpoint_filepath, audio_dir, label, calibrator=None):
    """
    Evaluate a single folder of audio files.
    
    Args:
        checkpoint_filepath: Path to the model checkpoint
        audio_dir: Directory containing audio files
        label: Class label for the audio files ("human" or "ai")
        calibrator: Optional calibrator for confidence calibration
        
    Returns:
        tuple: (DataFrame with results, metrics dictionary)
    """
    print(f"\n=== Evaluating {audio_dir} (label: {label}) ===")
    
    # Run inference
    results_df = run_inference_on_dir(checkpoint_filepath, [(audio_dir, label)])
    
    # Apply confidence calibration if provided
    if calibrator:
        print("Applying confidence calibration...")
        results_df["confidence_level"] = [
            calibrator.predict_from_inference_json(
                {
                    "is_human": row["is_human"],
                    "human_probability": row["human_probability"],
                    "chunk_human_probabilities": row["chunk_human_probabilities"],
                    "chunk_model_types": row["chunk_model_types"],
                    "chunk_model_type_probabilities": row["chunk_model_type_probabilities"],
                }
            )
            for _, row in results_df.iterrows()
        ]
    
    # Calculate metrics
    metrics = calculate_metrics(results_df)
    
    return results_df, metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint_filepath",
        #default="./wandb_logs/audio_ai_aggregator_v4/d43q8p8y/checkpoints/best-epoch=59-val_loss=0.00-val_acc=0.00.ckpt", # best model
        default="./wandb_logs/audio_ai_aggregator_v4/emiivsfr/checkpoints/best-epoch=47-val_loss_final=0.03-val_acc_final=0.99.ckpt", # last model"
    )
    parser.add_argument(
        "--sonics_base_dir", 
        default="./data/sonics",
        help="Base directory containing Sonics benchmark folders"
    )
    parser.add_argument(
        "--save_results", 
        action="store_true",
        help="Save the results to CSV files"
    )
    
    args = parser.parse_args()
    
    # Initialize confidence calibrator
    calibrator = PredictionCalibrator()
    
    # Get all AI folder directories
    ai_folders = []
    for item in os.listdir(args.sonics_base_dir):
        folder_path = os.path.join(args.sonics_base_dir, item)
        if os.path.isdir(folder_path):
            # Check if folder contains audio files
            audio_files = glob.glob(os.path.join(folder_path, "*.wav")) + glob.glob(os.path.join(folder_path, "*.mp3"))
            if audio_files:
                ai_folders.append((folder_path, item))
    
    if not ai_folders:
        print(f"No valid audio folders found in {args.sonics_base_dir}")
        return
    
    print(f"Found {len(ai_folders)} AI folders to evaluate")
    
    # Dictionary to store metrics for all folders
    all_metrics = {}
    
    # Evaluate each AI folder
    for folder_path, folder_name in ai_folders:
        results_df, metrics = evaluate_folder(
            args.checkpoint_filepath, 
            folder_path, 
            "ai", 
            calibrator
        )
        
        # Store metrics
        all_metrics[folder_name] = metrics
        
        # Save results if requested
        if args.save_results:
            # Prepare filename
            model_name = os.path.basename(args.checkpoint_filepath)
            current_date = datetime.datetime.now().strftime('%Y%m%d')
            results_filename = f"{current_date}_{model_name}_{folder_name}.csv"
            
            # Drop large columns before saving
            save_df = results_df.drop(
                columns=[
                    "chunk_human_probabilities",
                    "chunk_model_types",
                    "chunk_model_type_probabilities",
                ]
            )
            save_df.to_csv(results_filename)
            print(f"Saved results to {results_filename}")
    
    # Print summary table of metrics
    print("\n===== BENCHMARK SUMMARY =====")
    
    # Prepare table data
    table_data = []
    headers = ["Folder", "Accuracy", "F1 Score", "Precision", "Recall", "Processed/Total"]
    
    for folder_name, metrics in all_metrics.items():
        if metrics["processed_samples"] > 0:
            table_data.append([
                folder_name,
                f"{metrics['accuracy']:.4f}",
                f"{metrics['f1']:.4f}",
                f"{metrics['precision']:.4f}",
                f"{metrics['recall']:.4f}",
                f"{metrics['processed_samples']}/{metrics['total_samples']}"
            ])
        else:
            table_data.append([
                folder_name,
                "N/A", "N/A", "N/A", "N/A",
                f"0/{metrics['total_samples']}"
            ])
    
    # Print table
    print(tabulate(table_data, headers=headers, tablefmt="grid"))


if __name__ == "__main__":
    main() 