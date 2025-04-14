"""
Evaluates the performance of a model on 5 variations of augmented test samples, plus baseline.
"""

import argparse
import os
import pandas as pd
import numpy as np
import datetime
from tabulate import tabulate

from proof_of_human_service.experiments.v6.inference.aggregator_inference import (
    run_inference_on_dir,
)
from proof_of_human_service.experiments.v6.inference.metrics import calculate_metrics
from proof_of_human_service.experiments.v6.inference.confidence_calibration import (
    PredictionCalibrator,
)

CONDITIONS = ["baseline", "pitch_shift", "time_stretch", "reverb", "noise", "all"]

def run_benchmarks(checkpoint_filepath, augmented_base_dir, output_dir=None):
    """Run benchmarks on all augmented test samples."""
    results = {}
    all_predictions = []
    
    print("\n=== AUGMENTED BENCHMARK EVALUATION ===")
    
    # Process each condition
    for condition in CONDITIONS:
        print(f"\n--- Condition: {condition} ---")
        
        human_dir = os.path.join(augmented_base_dir, f"human_{condition}")
        ai_dir = os.path.join(augmented_base_dir, f"ai_{condition}")
        
        if not os.path.exists(human_dir) or not os.path.exists(ai_dir):
            print(f"Warning: Missing directories for condition '{condition}', skipping.")
            continue
            
        audio_dirs = [(human_dir, "human"), (ai_dir, "ai")]
        
        # Run inference
        results_df = run_inference_on_dir(checkpoint_filepath, audio_dirs)
        
        # Apply confidence calibration
        calibrator = PredictionCalibrator()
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
        
        # Add condition column
        results_df["condition"] = condition
        
        # Calculate metrics
        metrics = calculate_metrics(results_df)
        results[condition] = metrics
        
        # Store predictions for later saving
        clean_df = results_df.drop(
            columns=[
                "chunk_human_probabilities",
                "chunk_model_types",
                "chunk_model_type_probabilities",
            ]
        )
        all_predictions.append(clean_df)
    
    # Combine all prediction results
    if all_predictions:
        combined_df = pd.concat(all_predictions)
        
        # Save results if output directory is specified
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            model_name = os.path.basename(checkpoint_filepath)
            current_date = datetime.datetime.now().strftime('%Y%m%d')
            filename = f"{current_date}_{model_name}_augmented_results.csv"
            filepath = os.path.join(output_dir, filename)
            combined_df.to_csv(filepath, index=False)
            print(f"\nSaved results to: {filepath}")
    
    return results

def display_results_table(results):
    """Display results in a formatted table."""
    if not results:
        print("No results to display.")
        return
        
    # Prepare table rows
    rows = []
    metrics = ['accuracy', 'precision', 'recall', 'f1', 'auroc']
    
    for condition in CONDITIONS:
        if condition not in results:
            continue
            
        row = [condition]
        for metric in metrics:
            if metric in results[condition]:
                value = results[condition][metric]
                row.append(f"{value:.4f}")
            else:
                row.append("N/A")
        rows.append(row)
    
    # Print table
    headers = ["Condition"] + [m.upper() for m in metrics]
    print("\n=== BENCHMARK RESULTS ===")
    print(tabulate(rows, headers=headers, tablefmt="pipe"))

def main():
    parser = argparse.ArgumentParser(description="Run model benchmarks on augmented test samples")
    parser.add_argument(
        "--checkpoint_filepath",
        default="./wandb_logs/audio_ai_aggregator_v4/emiivsfr/checkpoints/best-epoch=47-val_loss_final=0.03-val_acc_final=0.99.ckpt",
        help="Path to model checkpoint"
    )
    parser.add_argument(
        "--augmented_dir", 
        default="./data/augmented",
        help="Base directory containing augmented test samples"
    )
    parser.add_argument(
        "--output_dir",
        default="./benchmark_results",
        help="Directory to save benchmark results"
    )
    args = parser.parse_args()
    
    # Run benchmarks
    results = run_benchmarks(
        args.checkpoint_filepath,
        args.augmented_dir,
        args.output_dir
    )
    
    # Display results
    display_results_table(results)

if __name__ == "__main__":
    main()
