"""Source-specific metadata loaders, utilized by `prepare_all_metadata.py`.

Most loaders utilize the generic `_process_datasplit` function, but some have source-specific logic.
"""

import pandas as pd
import os
import logging
import sys
from google.cloud import storage
import random

# Add project root to Python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.append(project_root)
# Set up a generic logger
logger = logging.getLogger("metadata")
logger.setLevel(logging.INFO)


def _process_datasplit(
    client,
    bucket_name: str,
    prefix: str,
    model_checkpoint: str,
    file_extensions: list[str],
    source_name: str,
) -> list:
    """Generic function to process data splits with a basic pattern.

    Args:
        client: GCS client
        bucket_name: Name of the GCS bucket
        prefix: Prefix for listing blobs
        model_checkpoint: Model checkpoint identifier
        file_extensions: List of file extensions to filter (e.g. [".mp3", ".m4a"])
        source_name: Name of the source for logging

    Returns:
        List of file metadata dictionaries
    """
    bucket = client.bucket(bucket_name)
    files = []

    blobs = list(bucket.list_blobs(prefix=prefix))

    count = 0
    for blob in blobs:
        if any(blob.name.endswith(ext) for ext in file_extensions):
            files.append(
                {
                    "model-checkpoint": model_checkpoint,
                    "filepath": f"gs://{bucket_name}/{blob.name}",
                }
            )
            count += 1

    logger.info(f"Found {count} files from {source_name}")
    return files


def _process_musicgen_large(client) -> list:
    """Process MusicGen large files."""
    return _process_datasplit(
        client=client,
        bucket_name="music_dataset_ai_music",
        prefix="music-gen-large/",
        model_checkpoint="musicgen_large",
        file_extensions=[".mp3", ".wav", ".flac"],
        source_name="MusicGen large",
    )


def _process_musicgen_small(client) -> list:
    """Process MusicGen small files."""
    return _process_datasplit(
        client=client,
        bucket_name="music_dataset_ai_music",
        prefix="music-gen-small/",
        model_checkpoint="musicgen_small",
        file_extensions=[".mp3", ".wav", ".flac"],
        source_name="MusicGen small",
    )


def _old_riffusion(client) -> list:
    """Process old Riffusion files."""
    return _process_datasplit(
        client=client,
        bucket_name="music_dataset_ai_music",
        prefix="old_riffusion/",
        model_checkpoint="riffusion_old",
        file_extensions=[".mp3", ".wav", ".flac"],
        source_name="old Riffusion",
    )


def _process_suno_gema(client) -> list:
    """Process Suno GEMA lawsuit files."""
    return _process_datasplit(
        client=client,
        bucket_name="music-dataset-suno-udio",
        prefix="ai-audio/suno-gema-lawsuit/",
        model_checkpoint="suno-3.5",
        file_extensions=[".mp3"],
        source_name="GEMA lawsuit",
    )


def _process_mureka(client) -> list:
    """Process Mureka files."""
    return _process_datasplit(
        client=client,
        bucket_name="music_dataset_ai_music",
        prefix="mureka/",
        model_checkpoint="mureka",
        file_extensions=[".mp3"],
        source_name="Mureka",
    )


def _process_suno_caps(client) -> list:
    """Process Suno Caps 3.0 files."""
    return _process_datasplit(
        client=client,
        bucket_name="music-dataset-suno-udio",
        prefix="ai-audio/suno_caps_3_0/",
        model_checkpoint="suno-3.0",
        file_extensions=[".mp3"],
        source_name="Suno Caps 3.0",
    )


def _process_stable_audio(client) -> list:
    """Process stable audio files."""
    return _process_datasplit(
        client=client,
        bucket_name="music-dataset-suno-udio",
        prefix="ai-audio/stable-audio-segments/",
        model_checkpoint="stable-audio",
        file_extensions=[".mp3"],
        source_name="stable audio",
    )


def _process_udio_scrape(client) -> list:
    """Process Udio scraped files."""
    return _process_datasplit(
        client=client,
        bucket_name="music-dataset-suno-udio",
        prefix="ai-audio/udio_scrape/",
        model_checkpoint="udio",
        file_extensions=[".mp3", ".wav"],
        source_name="Udio scrape",
    )


def _process_udio_monthly(client) -> list:
    """Process Udio monthly scrape files."""
    return _process_datasplit(
        client=client,
        bucket_name="music-dataset-suno-udio",
        prefix="ai-audio/udio_monthly_scrape/",
        model_checkpoint="udio",
        file_extensions=[".mp3"],
        source_name="Udio monthly scrape",
    )


def _process_riffusion_new(client) -> list:
    """Process new Riffusion scraped files."""
    return _process_datasplit(
        client=client,
        bucket_name="music-dataset-suno-udio",
        prefix="ai-audio/riffusion_new/",
        model_checkpoint="riffusion_new",
        file_extensions=[".m4a"],
        source_name="new Riffusion scrape",
    )


def _process_riffusion_original(client) -> list:
    """Process original Riffusion files."""
    return _process_datasplit(
        client=client,
        bucket_name="music-dataset-suno-udio",
        prefix="ai-audio/riffusion/",
        model_checkpoint="riffusion_old",
        file_extensions=[".mp3"],
        source_name="original Riffusion",
    )


def _process_human_high_fidelity(client) -> list:
    """Process human high-fidelity audio files."""
    return _process_datasplit(
        client=client,
        bucket_name="high-fidelity-audio",
        prefix="WAV_SCRAPE/",
        model_checkpoint="human",
        file_extensions=[".wav", ".mp3", ".flac"],
        source_name="high-fidelity-audio bucket",
    )


def _process_human_web_archive(client) -> list:
    """Process human web archive audio files."""
    return _process_datasplit(
        client=client,
        bucket_name="music-dataset-suno-udio",
        prefix="original-audio/human_scraped_web_archive/",
        model_checkpoint="human",
        file_extensions=[".mp3", ".flac", ".wav"],
        source_name="web archive",
    )


def _process_soulseek_v2(client) -> list:
    """Process Soulseek v2 files."""
    return _process_datasplit(
        client=client,
        bucket_name="music-dataset-soulseek",
        prefix="vondrook4/flac_songs/",
        model_checkpoint="human",
        file_extensions=[".mp3", ".flac", ".wav"],
        source_name="soulseek v2",
    )


def _process_stable_audio_2(client) -> list:
    """Process stable audio 2 files."""
    return _process_datasplit(
        client=client,
        bucket_name="music_dataset_ai_music",
        prefix="stable_audio_2/",
        model_checkpoint="stable-audio",
        file_extensions=[".mp3", ".flac", ".wav"],
        source_name="stable audio 2",
    )


def _process_diff_rhythm(client) -> list:
    """Process diff rhythm files."""
    return _process_datasplit(
        client=client,
        bucket_name="music_dataset_ai_music",
        prefix="DiffRhythm/",
        model_checkpoint="diff_rhythm",
        file_extensions=[".mp3", ".flac", ".wav"],
        source_name="DiffRhythm",
    )


def _process_stable_audio_fal(client) -> list:
    """Process stable audio fal files."""
    return _process_datasplit(
        client=client,
        bucket_name="music_dataset_ai_music",
        prefix="stable_audio_fal_ai/",
        model_checkpoint="stable-audio",
        file_extensions=[".mp3", ".flac", ".wav"],
        source_name="stable audio fal ai",
    )


def _process_suno_scrape(client) -> list:
    """Process Suno scraped files."""
    bucket = client.bucket("music-dataset-suno-udio")
    files = []

    suno_versions = ["v2", "v3", "v3.5", "v4"]
    suno_scrape_count = 0
    for version in suno_versions:
        prefix = f"ai-audio/suno_scrape/{version}/"
        blobs = list(bucket.list_blobs(prefix=prefix))

        for blob in blobs:
            if blob.name.endswith(".mp3"):
                model_checkpoint = f'suno-{version.replace("v", "")}'
                files.append(
                    {
                        "model-checkpoint": model_checkpoint,
                        "filepath": f"gs://music-dataset-suno-udio/{blob.name}",
                    }
                )
                suno_scrape_count += 1
    logger.info(f"Found {suno_scrape_count} files from Suno scrape")
    return files


def _process_hooktheory(client) -> list:
    """Process hooktheory audio files."""
    files = []

    hooktheory_bucket = client.bucket("music-dataset-hooktheory-audio")
    audio_prefix = "audio/"
    hooktheory_blobs = list(hooktheory_bucket.list_blobs(prefix=audio_prefix))

    # Filter for .mp3 files and randomly sample
    mp3_blobs = [blob for blob in hooktheory_blobs if blob.name.endswith(".mp3")]
    max_samples = 34000
    if len(mp3_blobs) > max_samples:
        random.seed(42)  # Fixed random seed for reproducibility
        mp3_blobs = random.sample(mp3_blobs, max_samples)

    hooktheory_count = 0
    for blob in mp3_blobs:
        files.append(
            {
                "model-checkpoint": "human",
                "filepath": f"gs://music-dataset-hooktheory-audio/{blob.name}",
            }
        )
        hooktheory_count += 1

    logger.info(f"Added {hooktheory_count} human songs from hooktheory audio bucket")
    return files


def _process_lawsuit_v1(client) -> list:
    """Process lawsuit v1 files."""
    bucket = client.bucket("music-dataset-suno-udio")
    files = []

    lawsuit_v1_prefix = "ai-audio/lawsuit_v1/"
    lawsuit_v1_blobs = list(bucket.list_blobs(prefix=lawsuit_v1_prefix))

    lawsuit_v1_count = 0
    for blob in lawsuit_v1_blobs:
        if blob.name.endswith(".wav"):
            path_parts = blob.name.split("/")
            if len(path_parts) >= 3:  # Ensure we have lawsuit_v1/song_folder/file.wav
                song_folder = path_parts[-2]
                model_checkpoint = (
                    "suno-3.0" if song_folder.startswith("ai_") else "udio"
                )

                files.append(
                    {
                        "model-checkpoint": model_checkpoint,
                        "filepath": f"gs://music-dataset-suno-udio/{blob.name}",
                    }
                )
                lawsuit_v1_count += 1
    logger.info(f"Found {lawsuit_v1_count} files from lawsuit v1")
    return files


def _process_suno_huggingface(client) -> list:
    """Process Suno HuggingFace files."""
    bucket = client.bucket("music-dataset-suno-udio")
    files = []

    suno_hf_prefix = "ai-audio/suno_huggingface_by_version/"
    suno_hf_blobs = list(bucket.list_blobs(prefix=suno_hf_prefix))

    hf_count = 0
    for blob in suno_hf_blobs:
        if blob.name.endswith(".mp3"):
            # Extract version from path which looks like:
            # ai-audio/suno_huggingface_by_version/version_4/song_id.mp3
            path_parts = blob.name.split("/")
            if len(path_parts) >= 4:  # Ensure we have the version folder
                version = path_parts[-2].replace("version_", "").replace("v", "")
                model_checkpoint = f"suno-{version}.0"
                if model_checkpoint == "suno-.0":
                    continue

                files.append(
                    {
                        "model-checkpoint": model_checkpoint,
                        "filepath": f"gs://music-dataset-suno-udio/{blob.name}",
                    }
                )
                hf_count += 1
    logger.info(f"Found {hf_count} files from HuggingFace")
    return files


def _process_sonauto(client) -> list:
    """Process Sonauto files."""
    return _process_datasplit(
        client=client,
        bucket_name="music-dataset-suno-udio",
        prefix="ai-audio/sonauto_scrape/",
        model_checkpoint="sonauto",
        file_extensions=[".mp3", ".wav", ".flac"],
        source_name="Sonauto scrape",
    )


def _process_mididb_songs(client) -> list:
    """Process MIDIDBSongs files."""
    files = []

    covers_bucket = client.bucket("music-dataset-covers")
    midi_db_prefix = "original-audio/MIDIDBSongs/"
    midi_db_blobs = list(covers_bucket.list_blobs(prefix=midi_db_prefix))

    # Filter for .mp3, .wav, .flac files and randomly sample n
    midi_db_files = [
        blob for blob in midi_db_blobs if blob.name.endswith((".mp3", ".wav", ".flac"))
    ]
    max_samples = 68000
    if len(midi_db_files) > max_samples:
        random.seed(42)  # Fixed random seed for reproducibility
        midi_db_files = random.sample(midi_db_files, max_samples)

    # Keep prior logic for random seed. Now cut down to n
    max_samples = 32000
    if len(midi_db_files) > max_samples:
        midi_db_files = random.sample(midi_db_files, max_samples)

    midi_db_count = 0
    for blob in midi_db_files:
        files.append(
            {
                "model-checkpoint": "human",
                "filepath": f"gs://music-dataset-covers/{blob.name}",
            }
        )
        midi_db_count += 1

    logger.info(f"Added {midi_db_count} human songs from MIDIDBSongs bucket")
    return files


def _process_soulseek(client) -> list:
    """Process Soulseek files."""
    files = []

    soulseek_bucket = client.bucket("music-dataset-soulseek")
    soulseek_prefix = "vondrook4"
    soulseek_blobs = soulseek_bucket.list_blobs(prefix=soulseek_prefix)

    soulseek_count = 0
    for blob in soulseek_blobs:
        if blob.name.endswith((".mp3", ".wav", ".flac")):
            files.append(
                {
                    "model-checkpoint": "human",
                    "filepath": f"gs://music-dataset-soulseek/{blob.name}",
                }
            )
            soulseek_count += 1
    logger.info(f"Found {soulseek_count} files from Soulseek bucket")
    return files


def _process_music_caps(
    client,
    bucket_name: str,
    prefix: str,
    model_checkpoint: str,
    file_extensions: list[str],
    source_name: str,
    max_samples: int = 1500,
) -> list:
    """Generic function to process folders with sample limit.

    Args:
        client: GCS client
        bucket_name: Name of the GCS bucket
        prefix: Prefix for listing blobs
        model_checkpoint: Model checkpoint identifier
        file_extensions: List of file extensions to filter (e.g. [".mp3", ".m4a"])
        source_name: Name of the source for logging
        max_samples: Maximum number of samples to take (default: 1500)

    Returns:
        List of file metadata dictionaries
    """
    bucket = client.bucket(bucket_name)
    files = []

    # Get all blobs with the given prefix
    blobs = list(bucket.list_blobs(prefix=prefix))

    # Filter for files with the correct extensions
    filtered_blobs = [
        blob
        for blob in blobs
        if any(blob.name.endswith(ext) for ext in file_extensions)
    ]

    # Randomly sample if we have more than max_samples
    if len(filtered_blobs) > max_samples:
        random.seed(42)  # Fixed random seed for reproducibility
        filtered_blobs = random.sample(filtered_blobs, max_samples)

    count = 0
    for blob in filtered_blobs:
        files.append(
            {
                "model-checkpoint": model_checkpoint,
                "filepath": f"gs://{bucket_name}/{blob.name}",
            }
        )
        count += 1

    logger.info(f"Found {count} files from {source_name} (max {max_samples})")
    return files


def _process_suno_caps_fake(client) -> list:
    """Process FakeMusicCaps SunoCaps files."""
    return _process_music_caps(
        client=client,
        bucket_name="fake-music-caps",
        prefix="FakeMusicCaps/SunoCaps/",
        model_checkpoint="suno-3.0",
        file_extensions=[".wav", ".mp3"],
        source_name="FakeMusicCaps SunoCaps",
    )


def _process_stable_audio_open(client) -> list:
    """Process FakeMusicCaps stable_audio_open files."""
    return _process_music_caps(
        client=client,
        bucket_name="fake-music-caps",
        prefix="FakeMusicCaps/stable_audio_open/",
        model_checkpoint="stable-audio",
        file_extensions=[".wav", ".mp3"],
        source_name="FakeMusicCaps stable_audio_open",
    )


def _process_mustango(client) -> list:
    """Process FakeMusicCaps mustango files."""
    return _process_music_caps(
        client=client,
        bucket_name="fake-music-caps",
        prefix="FakeMusicCaps/mustango",
        model_checkpoint="mustango",
        file_extensions=[".wav", ".mp3"],
        source_name="FakeMusicCaps mustango",
    )


def _process_musicldm(client) -> list:
    """Process FakeMusicCaps musicldm files."""
    return _process_music_caps(
        client=client,
        bucket_name="fake-music-caps",
        prefix="FakeMusicCaps/musicldm",
        model_checkpoint="musicldm",
        file_extensions=[".wav", ".mp3"],
        source_name="FakeMusicCaps musicldm",
    )


def _process_musicgen_medium(client) -> list:
    """Process FakeMusicCaps MusicGen_medium files."""
    return _process_music_caps(
        client=client,
        bucket_name="fake-music-caps",
        prefix="FakeMusicCaps/MusicGen_medium",
        model_checkpoint="musicgen_medium",
        file_extensions=[".wav", ".mp3"],
        source_name="FakeMusicCaps MusicGen_medium",
    )


def _process_audioldm2(client) -> list:
    """Process FakeMusicCaps audioldm2 files."""
    return _process_music_caps(
        client=client,
        bucket_name="fake-music-caps",
        prefix="FakeMusicCaps/audioldm2",
        model_checkpoint="audioldm2",
        file_extensions=[".wav", ".mp3"],
        source_name="FakeMusicCaps audioldm2",
    )


def process_misc_scraped_files() -> pd.DataFrame:
    """Process scraped files from various GCP buckets."""
    client = storage.Client()

    all_files = []

    # Get Suno scraped files
    all_files.extend(_process_suno_scrape(client))
    all_files.extend(_process_suno_gema(client))
    all_files.extend(_process_suno_caps(client))
    all_files.extend(_process_suno_huggingface(client))

    # Get stable audio files
    all_files.extend(_process_stable_audio(client))

    # Get lawsuit files
    all_files.extend(_process_lawsuit_v1(client))

    # Get Udio scraped files
    all_files.extend(_process_udio_scrape(client))
    all_files.extend(_process_udio_monthly(client))

    # Get Riffusion scraped files
    all_files.extend(_process_riffusion_new(client))
    all_files.extend(_process_riffusion_original(client))

    # Get human files
    all_files.extend(_process_human_high_fidelity(client))
    all_files.extend(_process_human_web_archive(client))
    all_files.extend(_process_hooktheory(client))
    all_files.extend(_process_mididb_songs(client))
    all_files.extend(_process_soulseek(client))

    # Get FakeMusicCaps files
    all_files.extend(_process_suno_caps_fake(client))
    all_files.extend(_process_stable_audio_open(client))
    all_files.extend(_process_mustango(client))
    all_files.extend(_process_musicldm(client))
    all_files.extend(_process_musicgen_medium(client))
    all_files.extend(_process_audioldm2(client))

    # Get March 26th supplemental files
    all_files.extend(_process_soulseek_v2(client))
    all_files.extend(_process_stable_audio_2(client))
    all_files.extend(_process_diff_rhythm(client))
    all_files.extend(_process_stable_audio_fal(client))

    # Get Sonauto files
    all_files.extend(_process_sonauto(client))

    # Get March 27th supplemental files
    all_files.extend(_process_musicgen_large(client))
    all_files.extend(_process_musicgen_small(client))
    all_files.extend(_old_riffusion(client))

    # Get Mureka files
    all_files.extend(_process_mureka(client))

    df = pd.DataFrame(all_files)
    logger.info(f"Found {len(df)} total files")

    return df
