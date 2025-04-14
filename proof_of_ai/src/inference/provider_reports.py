#!/usr/bin/env python3
"""
Provider Reports Module

Provides functionality for mapping folder structures to model providers and
generating consolidated performance reports by model provider.
"""

import pandas as pd
import numpy as np
from tabulate import tabulate

from proof_of_human_service.experiments.v6.inference.metrics import calculate_metrics

# Mapping of GCS folders/subfolders to model providers for song generation
SONG_MODEL_MAPPING = {
    # Udio models
    "udio_trending_march_21": "Udio (all)",
    "sonics/udio-120s_suno": "Udio (all)",
    "sonics/udio-30s_suno": "Udio (all)",
    # Suno models
    "suno": "Suno (all)",
    "sonics/chirp-v2-xxl-alpha_suno": "Suno (all)",
    "sonics/chirp-v3.5_suno": "Suno (all)",
    "sonics/chirp-v3_suno": "Suno (all)",
    # Riffusion models
    "riffusion": "Riffusion New",
    "riffusion_old": "Riffusion Old",
    # Other models - direct mapping
    "yue_fal": "Yue",
    "sonauto": "Sonauto",
    "minimax_fal": "minimax",
    "lalals_songs": "lalals full song",
    "diffrhythm_project_page": "diffrhythm",
    "stable_audio_mar_24th": "Stable Audio",
    "stable_audio_old": "Stable Audio",
    "musicgen_sample_page": "musicgen",
    "jukebox": "jukebox",
    "uberduck": "uberduck",
    "music_lm": "Google MusicLM",
    "musai": "Musai",
    "mubert": "Mubert",
    # Ignore these folders for song detection
    "SP_88_AI": None,
}

# Mapping for vocal deepfake models
VOCAL_DEEPFAKE_MAPPING = {
    "lalals_vocal": "lalals vocal",
    "audio_me": "audio me",
    "kits_ai": "kits ai",
    "singfake_ai": "singfake (mix of models)",
    # Additional mappings can be added here as needed.
}

# List of vocal deepfake categories (used for separating these in the results)
VOCAL_DEEPFAKE_CATEGORIES = list(set(VOCAL_DEEPFAKE_MAPPING.values()))

# List of folders containing human audio samples
HUMAN_FOLDERS = [
    "misc_human",
    "bob_dylan",
    "singfake_human",
    "SP_88_HUMAN",
    "more_human",
    "afrobeat_human",
    "EDM_human",
    "bandcamp_human",
    "trap_beats_human",
]


def get_model_provider(category, subcategory=None):
    """
    Maps a folder category/subcategory to a model provider.
    Only falls back to the category mapping when no subcategory is provided.
    Logs when a mapping is not found.

    Args:
        category: The top-level folder name.
        subcategory: Optional subfolder name.

    Returns:
        tuple: (model_provider, is_vocal_deepfake)
    """
    if subcategory:
        folder_key = f"{category}/{subcategory}"
        if folder_key in VOCAL_DEEPFAKE_MAPPING:
            return VOCAL_DEEPFAKE_MAPPING[folder_key], True
        if folder_key in SONG_MODEL_MAPPING:
            return SONG_MODEL_MAPPING[folder_key], False
        print(f"Mapping for folder key '{folder_key}' not found. Mapping to None.")
        return None, False
    else:
        if category in VOCAL_DEEPFAKE_MAPPING:
            return VOCAL_DEEPFAKE_MAPPING[category], True
        if category in SONG_MODEL_MAPPING:
            return SONG_MODEL_MAPPING[category], False
        print(f"Mapping for category '{category}' not found. Mapping to None.")
        return None, False


def aggregate_results_by_provider(all_results_df, all_metrics):
    """
    Aggregates results by model provider rather than by folder.

    Args:
        all_results_df: DataFrame with all evaluation results.
        all_metrics: Dictionary of metrics by folder.

    Returns:
        tuple: (song_detection_df, vocal_deepfake_df, human_metrics)
    """
    if all_results_df.empty:
        return pd.DataFrame(), pd.DataFrame(), {}

    # Extract human samples metrics.
    human_df = all_results_df[all_results_df["ground_truth"] == "human"]
    human_metrics = calculate_metrics(human_df) if not human_df.empty else {}

    # Add model provider columns.
    all_results_df["model_provider"] = None
    all_results_df["is_vocal_deepfake"] = False

    # Track unmapped categories.
    unmapped_categories = set()

    for idx, row in all_results_df.iterrows():
        if row["ground_truth"] == "human":
            continue  # Skip human samples.
        category = row["category"]
        subcategory = row["subcategory"] if pd.notna(row["subcategory"]) else None
        provider, is_deepfake = get_model_provider(category, subcategory)
        if provider:
            all_results_df.at[idx, "model_provider"] = provider
            all_results_df.at[idx, "is_vocal_deepfake"] = is_deepfake
        else:
            folder_key = f"{category}/{subcategory}" if subcategory else category
            unmapped_categories.add(folder_key)

    if unmapped_categories:
        print(
            f"Warning: The following categories were not mapped to any provider: {unmapped_categories}"
        )

    song_providers = {}
    vocal_providers = {}

    # Group by provider and calculate metrics.
    for provider in sorted(set(all_results_df["model_provider"].dropna())):
        provider_df = all_results_df[all_results_df["model_provider"] == provider]
        if provider_df.empty:
            continue
        provider_metrics = calculate_metrics(provider_df)
        if provider in VOCAL_DEEPFAKE_CATEGORIES:
            vocal_providers[provider] = provider_metrics
        else:
            song_providers[provider] = provider_metrics

    # Create song detection DataFrame.
    song_detection_data = []
    for provider, metrics in song_providers.items():
        song_detection_data.append(
            {
                "Model Provider": provider,
                "Score": metrics.get("recall", 0.0),
                "Test Sample Size": metrics["processed_samples"],
            }
        )

    if song_detection_data:
        macro_avg_recall = np.mean([data["Score"] for data in song_detection_data])
        song_detection_data.append(
            {
                "Model Provider": "Macro-avg Recall",
                "Score": macro_avg_recall,
                "Test Sample Size": sum(
                    data["Test Sample Size"] for data in song_detection_data
                ),
            }
        )

    song_detection_df = pd.DataFrame(song_detection_data)

    # For human samples, specificity is set as the accuracy.
    if human_metrics:
        human_metrics["specificity"] = human_metrics.get("accuracy", 0)

    # Create vocal deepfake DataFrame.
    vocal_deepfake_data = []
    for provider, metrics in vocal_providers.items():
        vocal_deepfake_data.append(
            {
                "Model Provider": provider,
                "Score": metrics.get("recall", 0.0),
                "Test Sample Size": metrics["processed_samples"],
            }
        )

    if vocal_deepfake_data:
        macro_avg_recall = np.mean([data["Score"] for data in vocal_deepfake_data])
        vocal_deepfake_data.append(
            {
                "Model Provider": "Macro-avg Recall",
                "Score": macro_avg_recall,
                "Test Sample Size": sum(
                    data["Test Sample Size"] for data in vocal_deepfake_data
                ),
            }
        )

    vocal_deepfake_df = pd.DataFrame(vocal_deepfake_data)

    return song_detection_df, vocal_deepfake_df, human_metrics


def generate_provider_reports(all_results_df, all_metrics, current_date, model_name):
    """
    Generates reports by model provider rather than by folder.

    Args:
        all_results_df: DataFrame with all evaluation results.
        all_metrics: Dictionary of metrics by folder.
        current_date: Date string for filenames.
        model_name: Model name for filenames.

    Returns:
        tuple: (song_detection_df, vocal_deepfake_df) - DataFrames with provider-level metrics.
    """
    song_detection_df, vocal_deepfake_df, human_metrics = aggregate_results_by_provider(
        all_results_df, all_metrics
    )

    # Add human specificity as a separate row in the song detection results.
    if not song_detection_df.empty:
        human_row = pd.DataFrame(
            [
                {
                    "Model Provider": "Human (specificity)",
                    "Score": human_metrics.get(
                        "specificity", human_metrics.get("precision", 0)
                    ),
                    "Test Sample Size": human_metrics.get("processed_samples", 0),
                }
            ]
        )
        song_detection_df = pd.concat([human_row, song_detection_df]).reset_index(
            drop=True
        )

    # Save Song Detection Benchmarking CSV.
    song_csv_filename = f"{current_date}_{model_name}_song_detection_benchmark.csv"
    if not song_detection_df.empty:
        song_detection_df.to_csv(song_csv_filename, index=False)
        print(f"Saved Song Detection Benchmark to {song_csv_filename}")
        print(tabulate(song_detection_df, headers="keys", tablefmt="grid"))

    # Save Vocal Deepfake Benchmarking CSV.
    vocal_csv_filename = f"{current_date}_{model_name}_vocal_deepfake_benchmark.csv"
    if not vocal_deepfake_df.empty:
        vocal_deepfake_df.to_csv(vocal_csv_filename, index=False)
        print(f"Saved Vocal Deepfake Benchmark to {vocal_csv_filename}")
        print(tabulate(vocal_deepfake_df, headers="keys", tablefmt="grid"))

    return song_detection_df, vocal_deepfake_df


def get_vocal_deepfake_categories():
    """
    Returns the list of categories considered to be vocal deepfakes.
    Used for filtering out these categories from general song detection metrics.

    Returns:
        list: Category names for vocal deepfake folders.
    """
    return ["kits_ai", "audio_me", "singfake_ai", "lalals_vocal"]
