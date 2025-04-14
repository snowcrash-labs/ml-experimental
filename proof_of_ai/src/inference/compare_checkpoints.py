"""
Compares the performance of different checkpoints across the course of a training run.

Outputs a CSV, and png plots showing provider and macro_avg_recall scores across the course of a training run.

"""

import os
import re
import argparse
import pandas as pd
import matplotlib.pyplot as plt
import glob
from collections import defaultdict
import sys
# Import relevant functions from existing modules
from proof_of_human_service.experiments.v6.inference.run_full_benchmark import main as run_benchmark


def extract_epoch_number(checkpoint_path):
    """Extract the epoch number from a checkpoint filename."""
    # Handle various checkpoint filename patterns
    if "best-epoch=" in checkpoint_path:
        match = re.search(r'best-epoch=(\d+)', checkpoint_path)
        if match:
            return int(match.group(1))
    elif "periodic-epochepoch=" in checkpoint_path:
        match = re.search(r'periodic-epochepoch=(\d+)', checkpoint_path)
        if match:
            return int(match.group(1))
    elif "epoch=" in checkpoint_path:
        match = re.search(r'epoch=(\d+)', checkpoint_path)
        if match:
            return int(match.group(1))
    return None


def find_checkpoints(checkpoint_dir):
    """Find all checkpoint files in the specified directory and sort by epoch."""
    checkpoint_files = glob.glob(os.path.join(checkpoint_dir, "*.ckpt"))
    
    # Extract epoch number and create (epoch, path) pairs
    checkpoint_info = []
    for path in checkpoint_files:
        epoch = extract_epoch_number(path)
        if epoch is not None:
            checkpoint_info.append((epoch, path))
    
    # Sort by epoch number
    checkpoint_info.sort(key=lambda x: x[0])
    return checkpoint_info


def find_benchmark_files(model_name):
    """
    Find benchmark files for a specific model checkpoint.
    
    Args:
        model_name: Name of the model checkpoint file
        
    Returns:
        dict: Dictionary with paths to benchmark files
    """
    date_pattern = r'\d{8}'  # Match date format YYYYMMDD
    
    # Look for song detection benchmark files
    song_pattern = f"*_{model_name}_song_detection_benchmark.csv"
    song_files = glob.glob(song_pattern)
    
    # Get the most recent file if multiple exist
    song_file = None
    if song_files:
        # Sort by date in filename (newest first)
        song_files.sort(reverse=True)
        song_file = song_files[0]
    
    return {'song_detection': song_file}


def load_provider_results(provider_file):
    """Load and parse a provider benchmark CSV file."""
    try:
        df = pd.read_csv(provider_file)
        # Convert data to appropriate format
        # Ensure Score is numeric
        if 'Score' in df.columns:
            df['Score'] = pd.to_numeric(df['Score'], errors='coerce')
        return df
    except Exception as e:
        print(f"Error loading provider file {provider_file}: {e}")
        return None


def compare_checkpoints(checkpoint_dir, output_dir, max_checkpoints=3):
    """
    Compare performance across different checkpoints.
    
    Args:
        checkpoint_dir: Directory containing checkpoint files
        output_dir: Directory to save results and plots
        max_checkpoints: Maximum number of checkpoints to process (for testing)
    """
    # Find and sort checkpoints
    checkpoint_info = find_checkpoints(checkpoint_dir)
    print(f"Found {len(checkpoint_info)} checkpoints")
    
    # Limit the number of checkpoints for testing
    if max_checkpoints and max_checkpoints < len(checkpoint_info):
        # Take distributed checkpoints for better representation of training progress
        if max_checkpoints == 3 and len(checkpoint_info) >= 3:
            idx1 = 0  # First checkpoint
            idx2 = len(checkpoint_info) // 2  # Middle checkpoint
            idx3 = len(checkpoint_info) - 1  # Last checkpoint
            checkpoint_info = [checkpoint_info[idx1], checkpoint_info[idx2], checkpoint_info[idx3]]
        elif max_checkpoints == 7 and len(checkpoint_info) >= 7:
            # Distribute 7 checkpoints evenly throughout training
            indices = [
                0,  # First checkpoint
                len(checkpoint_info) // 6,  # ~16% through training
                len(checkpoint_info) // 3,  # ~33% through training
                len(checkpoint_info) // 2,  # Middle checkpoint
                (len(checkpoint_info) * 2) // 3,  # ~66% through training
                (len(checkpoint_info) * 5) // 6,  # ~83% through training
                len(checkpoint_info) - 1  # Last checkpoint
            ]
            checkpoint_info = [checkpoint_info[idx] for idx in indices]
        else:
            # Just take the first max_checkpoints
            checkpoint_info = checkpoint_info[:max_checkpoints]
        print(f"Limited to {len(checkpoint_info)} checkpoints for testing")
        
    # Track results for each checkpoint
    provider_scores = defaultdict(list)
    epochs = []
    
    # Process each checkpoint
    for epoch, checkpoint_path in checkpoint_info:
        print(f"\nProcessing checkpoint from epoch {epoch}")
        model_name = os.path.basename(checkpoint_path)
        
        # Run benchmark for this checkpoint
        print(f"  Running benchmark on {checkpoint_path}")       
        original_argv = sys.argv.copy()
        sys.argv = [original_argv[0], "--checkpoint_filepath", checkpoint_path, "--use-cache"]
        run_benchmark()
        sys.argv = original_argv
        
        # After running, find and load the song detection benchmark file
        benchmark_files = find_benchmark_files(model_name)
        song_file = benchmark_files.get('song_detection')
        
        if song_file:
            print(f"  Found song detection benchmark file: {song_file}")
            song_df = load_provider_results(song_file)
            
            if song_df is not None and 'Model Provider' in song_df.columns and 'Score' in song_df.columns:
                # Add epoch to list
                epochs.append(epoch)
                
                # Extract scores for each provider
                for _, row in song_df.iterrows():
                    provider = row['Model Provider']
                    score = row['Score']
                    provider_scores[provider].append(score)
                    
                # Fill any missing providers with None
                for provider in provider_scores:
                    if len(provider_scores[provider]) < len(epochs):
                        provider_scores[provider].append(None)
            else:
                print("  Warning: Song detection file has unexpected format")
        else:
            print("  Warning: Song detection benchmark file not found")
    
    # Combine results
    combined_results = {
        'epochs': epochs,
        'provider_scores': provider_scores
    }
    
    # Generate plots and save files
    generate_plots(combined_results, output_dir)
    save_combined_results(combined_results, output_dir)
    
    print(f"Results saved to {output_dir}")


def generate_plots(combined_results, output_dir):
    """Generate plots showing performance trends across checkpoints."""
    epochs = combined_results['epochs']
    provider_scores = combined_results['provider_scores']
    
    # Create directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Get providers (excluding Macro-avg and Human metrics)
    regular_providers = [p for p in provider_scores.keys() if 'Macro-avg' not in p and 'Human' not in p]
    
    # Calculate grid dimensions - aim for a balanced grid
    n_providers = len(regular_providers)
    n_cols = min(3, n_providers)  # Max 3 columns
    n_rows = (n_providers + n_cols - 1) // n_cols  # Ceiling division
    
    # Create grid plot for providers
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows), squeeze=False)
    
    # Plot each provider in its own subplot
    for i, provider in enumerate(regular_providers):
        row, col = i // n_cols, i % n_cols
        ax = axes[row, col]
        
        scores = provider_scores[provider]
        ax.plot(epochs, scores, marker='o', color='blue', linewidth=2)
        
        ax.set_title(provider)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Recall Score')
        ax.grid(True)
    
    # Hide unused subplots
    for i in range(n_providers, n_rows * n_cols):
        row, col = i // n_cols, i % n_cols
        axes[row, col].set_visible(False)
    
    plt.tight_layout()
    
    # Save the grid plot
    plt.savefig(os.path.join(output_dir, 'provider_performance.png'))
    plt.close()
    
    # Track if we have any macro avg data
    has_macro_avg = False
    
    # Create a separate plot for macro avg and human specificity
    for provider in provider_scores.keys():
        if 'Macro-avg' in provider:
            has_macro_avg = True
            break
    
    if has_macro_avg:
        plt.figure(figsize=(12, 8))
        
        # Plot macro avg
        for provider, scores in provider_scores.items():
            if 'Macro-avg' in provider:
                plt.plot(epochs, scores, marker='o', label=provider, linewidth=2)
        
        # Plot human specificity if available
        for provider, scores in provider_scores.items():
            if 'Human' in provider:
                plt.plot(epochs, scores, marker='s', label=provider, linewidth=2, linestyle='--')
        
        plt.xlabel('Epoch')
        plt.ylabel('Score')
        plt.title('Overall Model Performance Metrics Across Training')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        
        # Save the plot
        plt.savefig(os.path.join(output_dir, 'overall_performance.png'))
        plt.close()


def save_combined_results(combined_results, output_dir):
    """Save combined results to CSV files."""
    os.makedirs(output_dir, exist_ok=True)
    
    epochs = combined_results['epochs']
    provider_scores = combined_results['provider_scores']
    
    # Create a DataFrame with epochs as columns
    df = pd.DataFrame(columns=['Model Provider'] + [f'Epoch_{e}' for e in epochs])
    
    # Add data for each provider
    for i, (provider, scores) in enumerate(provider_scores.items()):
        row_data = [provider] + scores
        df.loc[i] = row_data
    
    # Save to CSV
    output_file = os.path.join(output_dir, 'provider_scores_by_epoch.csv')
    df.to_csv(output_file, index=False)
    print(f"Saved provider scores to {output_file}")
    
    # Create a transposed version with epochs as rows
    df_transposed = pd.DataFrame({'Epoch': epochs})
    
    for provider, scores in provider_scores.items():
        df_transposed[provider] = scores
    
    # Save transposed version
    output_file_transposed = os.path.join(output_dir, 'epoch_scores_by_provider.csv')
    df_transposed.to_csv(output_file_transposed, index=False)
    print(f"Saved epoch scores to {output_file_transposed}")


def main():
    parser = argparse.ArgumentParser(description='Compare model performance across checkpoints')
    parser.add_argument(
        '--checkpoint_dir', 
        default='/home/benjaminresnick/git/sc-hiro-backend/wandb_logs/audio_ai_aggregator_v4/0621j17j/checkpoints',
        help='Directory containing checkpoint files'
    )
    parser.add_argument(
        '--output_dir', 
        default='./checkpoint_comparison', 
        help='Directory to save results and plots'
    )
    parser.add_argument(
        '--max_checkpoints',
        type=int,
        default=7,
        help='Maximum number of checkpoints to process (for testing)'
    )
    
    args = parser.parse_args()
    compare_checkpoints(args.checkpoint_dir, args.output_dir, args.max_checkpoints)


if __name__ == "__main__":
    main()