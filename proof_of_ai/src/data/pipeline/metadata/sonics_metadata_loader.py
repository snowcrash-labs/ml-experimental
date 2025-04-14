"""Module to load and process Sonics metadata for integration with prepare_metadata.py

This module provides functions to download and process data from the Sonics dataset 
(https://awsaf49.github.io/sonics-website/), filtering to specific criteria.
"""

import os
import pandas as pd
from google.cloud import storage
import tempfile
import logging

logger = logging.getLogger("metadata")

# GCS bucket information
BUCKET_NAME = "sonics_real_vs_fake"
FAKE_BLOB_NAME = "fake_songs.csv"
REAL_BLOB_NAME = "real_songs.csv"


def download_from_gcs(bucket_name, blob_name, local_path):
    """Download a specific file from a GCS bucket.

    Returns:
        str or None: Local path if download was successful, None if file wasn't found
    """
    # Initialize the GCS client
    storage_client = storage.Client()

    # Get the bucket
    bucket = storage_client.bucket(bucket_name)

    # Get the blob (file)
    blob = bucket.blob(blob_name)

    # Construct full GS URL for logging
    full_gs_url = f"gs://{bucket_name}/{blob_name}"

    # Make sure the directory exists
    os.makedirs(os.path.dirname(local_path), exist_ok=True)

    try:
        # Download the file
        blob.download_to_filename(local_path)
        logger.info(f"Downloaded {full_gs_url} to {local_path}")
        return local_path
    except Exception as e:
        if "404" in str(e) or "NotFound" in str(e):
            # Silent 404 errors
            return None
        else:
            # Re-raise if it's not a 404 error
            logger.error(f"Error downloading {full_gs_url}: {str(e)}")
            raise


def map_algorithm_to_model_checkpoint(algorithm):
    """Maps Sonics algorithm names to standardized model checkpoint names.
    
    Args:
        algorithm: Algorithm name from Sonics dataset
        
    Returns:
        Standardized model checkpoint name
    """
    mapping = {
        "chirp-v3.5": "suno-3.5",
        "chirp-v3": "suno-3.0",
        "chirp-v2-xxl-alpha": "suno-2.0",
        "udio-30s": "udio",
        "udio-120s": "udio",
    }
    return mapping.get(algorithm, algorithm)


def load_and_process_sonics_metadata():
    """Downloads and processes Sonics metadata for AI audio detection.
    
    Filters to include only "mostly fake" rows in the test split.
    
    Returns:
        pd.DataFrame: DataFrame with processed metadata containing:
        - filepath: GCS URI to the audio file
        - model-checkpoint: The model that generated the audio
    """
    # Create a temporary directory for downloading CSV files
    with tempfile.TemporaryDirectory() as temp_dir:
        logger.info("Downloading and processing Sonics metadata...")
        
        # Download CSV files
        fake_csv_path = os.path.join(temp_dir, "fake_songs.csv")
        download_from_gcs(BUCKET_NAME, FAKE_BLOB_NAME, fake_csv_path)
        
        # Load the CSV with pandas
        fake_df = pd.read_csv(fake_csv_path, low_memory=False)
        
        # Filter to include only "mostly fake" rows in the test split
        filtered_df = fake_df[(fake_df["label"] == "mostly fake") & (fake_df["split"] == "test")]
        
        logger.info(f"Found {len(filtered_df)} 'mostly fake' samples in test split")
        
        # Log algorithm distribution
        algorithm_counts = filtered_df["algorithm"].value_counts()
        for algo, count in algorithm_counts.items():
            logger.info(f"Algorithm '{algo}': {count} samples")
        
        # Create filepath and model-checkpoint columns
        result_data = []
        for _, row in filtered_df.iterrows():
            filename = row['filename']
            
            # Ensure filename has .mp3 extension (following download script logic)
            if not filename.endswith('.mp3'):
                filename_with_ext = f"{filename}.mp3"
            else:
                filename_with_ext = filename
                
            # Construct GCS filepath using the bucket name and path
            filepath = f"gs://{BUCKET_NAME}/fake_songs/{filename_with_ext}"
            
            # Map algorithm to model checkpoint
            model_checkpoint = map_algorithm_to_model_checkpoint(row["algorithm"])
            
            result_data.append({
                "filepath": filepath,
                "model-checkpoint": model_checkpoint
            })
        
        result_df = pd.DataFrame(result_data)
        
        logger.info(f"Processed {len(result_df)} samples from Sonics dataset")
        logger.info(f"Model checkpoint distribution: {result_df['model-checkpoint'].value_counts().to_dict()}")
        
        return result_df


if __name__ == "__main__":
    # Configure logging
    logging.basicConfig(level=logging.INFO)
    
    # Test the function
    df = load_and_process_sonics_metadata()
    print(f"Processed {len(df)} samples")
    print(df.head())
    print(df["model-checkpoint"].value_counts()) 