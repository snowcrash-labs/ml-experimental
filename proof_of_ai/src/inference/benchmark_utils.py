#!/usr/bin/env python3
"""
Benchmark Utilities

Utility functions for running benchmarks and processing results.
"""

import os
import pandas as pd
from tabulate import tabulate
from tqdm import tqdm

from proof_of_human_service.experiments.v6.inference.metrics import calculate_metrics
from proof_of_human_service.experiments.v6.inference.provider_reports import HUMAN_FOLDERS

from proof_of_human_service.experiments.v6.inference.aggregator_inference import (
    run_inference_on_dir,
    run_ensembled_inference_on_dir,
)

def evaluate_folder(checkpoint_filepath, folder_path, ground_truth, calibrator=None):
    """
    Evaluate a single folder of audio files.
    
    Args:
        checkpoint_filepath: Path to the model checkpoint or list of checkpoints
        folder_path: Directory containing audio files
        ground_truth: Ground truth label ("human" or "ai")
        calibrator: Optional calibrator for confidence calibration
        
    Returns:
        tuple: (DataFrame with results, metrics dictionary)
    """
    # Make sure folder path doesn't end with slash
    folder_path = folder_path.rstrip("/")
    folder_name = os.path.basename(folder_path)
    
    print(f"\nEvaluating {folder_name} (ground truth: {ground_truth})")
    
    # Run inference - check if we have multiple checkpoints
    if isinstance(checkpoint_filepath, list):
        results_df, _ = run_ensembled_inference_on_dir(checkpoint_filepath, [(folder_path, ground_truth)])
    else:
        results_df = run_inference_on_dir(checkpoint_filepath, [(folder_path, ground_truth)])
    
    # If no results, return empty dataframe and metrics
    if results_df.empty:
        empty_metrics = {
            "accuracy": 0,
            "precision": 0,
            "recall": 0,
            "f1": 0,
            "processed_samples": 0,
            "total_samples": 0,
            "true_positives": 0,
            "true_negatives": 0,
            "false_positives": 0,
            "false_negatives": 0,
        }
        return results_df, empty_metrics
    
    # Apply confidence calibration if provided AND enabled
    if calibrator:  # Disabled by setting to False
        try:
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
        except Exception as e:
            print(f"Warning: Confidence calibration failed with error: {e}")
            print("Continuing without confidence calibration...")
    
    # Calculate metrics
    metrics = calculate_metrics(results_df)
    
    # Print a short summary
    print(f"  Processed {metrics['processed_samples']} files")
    print(f"  Accuracy: {metrics['accuracy']:.4f}, F1: {metrics['f1']:.4f}")
    
    return results_df, metrics

def run_benchmark_evaluation(checkpoint_filepath, folder_structure, calibrator=None):
    """
    Runs evaluation on all folders in the folder structure.
    
    Args:
        checkpoint_filepath: Path to the model checkpoint
        folder_structure: List of tuples (path, category, subcategory)
        calibrator: Optional calibrator for confidence calibration
        
    Returns:
        tuple: (all_results_df, all_metrics) - Results DataFrame and metrics dictionary
    """
    
    
    # Prepare dataframes and metrics for results
    all_results_df = pd.DataFrame()
    all_metrics = {}
    
    # Process each folder
    print(f"Evaluating {len(folder_structure)} folders...")
    for folder_path, category, subcategory in folder_structure:
        # Determine ground truth
        ground_truth = "human" if category in HUMAN_FOLDERS else "ai"
        
        # Run evaluation
        results_df, metrics = evaluate_folder(
            checkpoint_filepath, 
            folder_path, 
            ground_truth, 
            calibrator
        )
        
        if results_df.empty:
            continue
            
        # Add category and subcategory columns
        results_df["category"] = category
        results_df["subcategory"] = subcategory if subcategory else ""
        results_df["ground_truth"] = ground_truth
        
        # Store results
        all_results_df = pd.concat([all_results_df, results_df])
        
        # Store metrics with category/subcategory key
        key = f"{category}/{subcategory}" if subcategory else category
        all_metrics[key] = metrics
    
    return all_results_df, all_metrics


def generate_summary_report(all_results_df, all_metrics, vocal_deepfake_categories):
    """
    Generates a summary report table from the evaluation results.
    
    Args:
        all_results_df: DataFrame with all evaluation results
        all_metrics: Dictionary of metrics by folder
        vocal_deepfake_categories: List of categories to be considered as vocal deepfakes
        
    Returns:
        tuple: (table_data, headers, overall_metrics) - Table data, headers, and overall metrics
    """
    if all_results_df.empty:
        return [], [], {}
    
    # Filter out vocal deepfakes from the overall metrics
    filtered_results_df = all_results_df[~all_results_df["category"].isin(vocal_deepfake_categories)]
    
    # Calculate metrics on filtered data
    overall_metrics = calculate_metrics(filtered_results_df)
    
    # Prepare table data with proper grouping
    table_data = []
    headers = ["Category", "Subcategory", "Accuracy", "F1 Score", "Precision", "Recall", "Samples"]
    
    # Categorize rows
    human_rows = []
    ai_rows = []
    vocal_deepfake_rows = []
    
    for key, metrics in all_metrics.items():
        if "/" in key:
            # Handle keys with potentially multiple slashes
            parts = key.split("/", 1)  # Split on first slash only
            category = parts[0]
            subcategory = parts[1] if len(parts) > 1 else ""
        else:
            category, subcategory = key, ""
            
        if metrics["processed_samples"] > 0:
            row_data = [
                category,
                subcategory,
                f"{metrics['accuracy']:.4f}",
                f"{metrics['f1']:.4f}",
                f"{metrics['precision']:.4f}",
                f"{metrics['recall']:.4f}",
                f"{metrics['processed_samples']}"
            ]
        else:
            row_data = [
                category,
                subcategory,
                "N/A", "N/A", "N/A", "N/A",
                "0"
            ]
        
        # Sort into appropriate category
        if category in HUMAN_FOLDERS:
            human_rows.append(row_data)
        elif category in vocal_deepfake_categories:
            vocal_deepfake_rows.append(row_data)
        else:
            ai_rows.append(row_data)
    
    # Build the table
    # Add human rows first
    table_data.extend(sorted(human_rows, key=lambda x: x[0]))
    
    # Add a blank separator row
    table_data.append(["", "", "", "", "", "", ""])
    
    # Add AI rows
    table_data.extend(sorted(ai_rows, key=lambda x: x[0]))
    
    # Add overall row
    table_data.append([
        "OVERALL",
        "",
        f"{overall_metrics['accuracy']:.4f}",
        f"{overall_metrics['f1']:.4f}",
        f"{overall_metrics['precision']:.4f}",
        f"{overall_metrics['recall']:.4f}",
        f"{overall_metrics['processed_samples']}"
    ])
    
    # Add separator before vocal deepfakes
    table_data.append(["", "", "", "", "", "", ""])
    table_data.append(["VOCAL DEEPFAKES", "", "", "", "", "", ""])
    
    # Add vocal deepfake rows
    table_data.extend(sorted(vocal_deepfake_rows, key=lambda x: x[0]))
    
    return table_data, headers, overall_metrics


def save_benchmark_results(all_results_df, table_data, headers, current_date, model_name):
    """
    Saves benchmark results to CSV files.
    
    Args:
        all_results_df: DataFrame with all evaluation results
        table_data: List of rows for the summary table
        headers: Column headers for the summary table
        current_date: Date string for filenames
        model_name: Model name for filenames
    """
    # Save detailed results
    detailed_filename = f"{current_date}_{model_name}_detailed_results.csv"
    detailed_df = all_results_df.drop(
        columns=[
            "chunk_human_probabilities",
            "chunk_model_types",
            "chunk_model_type_probabilities",
        ]
    )
    detailed_df.to_csv(detailed_filename)
    print(f"Saved detailed results to {detailed_filename}")
    
    # Save summary table
    summary_filename = f"{current_date}_{model_name}_summary.csv"
    summary_df = pd.DataFrame(table_data, columns=headers)
    summary_df.to_csv(summary_filename, index=False)
    print(f"Saved summary to {summary_filename}") 