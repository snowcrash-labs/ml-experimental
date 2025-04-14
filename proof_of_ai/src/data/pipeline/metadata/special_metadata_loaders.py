"""
One-off metadata loaders that don't fit into the generic metadata loader.
"""

import pandas as pd
import os
import logging
import sys
from google.cloud import storage

# Add project root to Python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.append(project_root)


import logging

logger = logging.getLogger("metadata")
logger.setLevel(logging.INFO)


def load_and_process_yue_metadata() -> pd.DataFrame:
    """Scrape YUE MP3s from gs://sc_yue_data/outputs/batch_jobs/ (in mix or stems folders)."""
    client = storage.Client()
    bucket = client.bucket("sc_yue_data")
    prefix = "outputs/batch_jobs/"
    blobs = list(bucket.list_blobs(prefix=prefix))
    records = []
    for blob in blobs:
        if blob.name.endswith("/") or not blob.name.endswith(".mp3"):
            continue
        # Only consider files in subfolders "mix" or "stems"
        if "/mix/" in blob.name or "/stems/" in blob.name:
            records.append(
                {"model-checkpoint": "yue", "filepath": f"gs://sc_yue_data/{blob.name}"}
            )
    df = pd.DataFrame(records)
    logger.info(f"Found {len(df)} YUE files")
    return df


def load_and_process_10k_metadata() -> pd.DataFrame:
    """Load and process the 10k metadata CSV containing Udio and Suno samples."""
    path = "gs://music-dataset-suno-udio/ai-audio/10000-ai-songs-metadata.csv"
    df = pd.read_csv(path)

    # Create filepath column from Song GCloud url
    df["filepath"] = df["Song GCloud url"]

    df["model-checkpoint"] = df["Source & Model"]

    return df[["model-checkpoint", "filepath"]]


def load_and_process_in_house_metadata() -> pd.DataFrame:
    """Load and process the in-house metadata CSV containing mostly Udio samples."""
    path = "gs://music-dataset-suno-udio/ai-songs-metadata.csv"
    df = pd.read_csv(path)

    # Clean up GCS URLs - convert web URLs to gs:// format and strip query params
    def clean_gcs_url(url: str) -> str:
        # Strip query parameters
        url = url.split("?")[0]
        # Convert web URL to gs:// format if needed
        if url.startswith("https://storage.cloud.google.com/"):
            bucket_and_path = url.replace("https://storage.cloud.google.com/", "")
            url = f"gs://{bucket_and_path}"
        return url

    df["filepath"] = df["Song GCloud url"].apply(clean_gcs_url)


    # Infer model-checkpoint (mostly Udio samples)
    def infer_checkpoint(row):
        if row["Udio/Suno"].lower() == "udio":
            return "udio"  # Assuming all Udio samples are 130
        return "suno-3.5"

    df["model-checkpoint"] = df.apply(infer_checkpoint, axis=1)

    return df[["model-checkpoint", "filepath"]]


def process_batch2_unlisted() -> pd.DataFrame:
    """Process unlisted files in sc-batch-2 that aren't in metadata CSVs."""
    from google.cloud import storage

    client = storage.Client()
    bucket = client.bucket("music-dataset-suno-udio")

    # List all files in sc-batch-2
    blobs = list(bucket.list_blobs(prefix="ai-audio/sc-batch-2/"))
    filenames = [
        os.path.basename(blob.name) for blob in blobs if not blob.name.endswith("/")
    ]

    # Create DataFrame
    df = pd.DataFrame({"filename": filenames})
    df["filepath"] = df.apply(
        lambda x: f"gs://music-dataset-suno-udio/ai-audio/sc-batch-2/{x['filename']}",
        axis=1,
    )

    # Infer model-checkpoint
    def infer_checkpoint(filename: str) -> str:
        if "AudioGen" in filename:
            return "audiogen"
        elif "Suno" in filename:
            return "suno"  # Unlisted Suno files don't make an assumption
        return "unknown"

    df["model-checkpoint"] = df["filename"].apply(infer_checkpoint)

    # Filter to only keep Audiogen and Suno 4.0 files
    df = df[df["model-checkpoint"].isin(["audiogen", "suno-4.0"])]

    return df[["model-checkpoint", "filepath"]]
