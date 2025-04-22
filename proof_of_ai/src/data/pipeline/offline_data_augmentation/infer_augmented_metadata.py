""" Sound Patrol, 2025

Script to write augmented audio files to webdataset shards

Iterates through each of the gs:// folders containing augmented audio files
e.g. gs://resampled_proof_of_ai_audio/augmented/foo/ai/bar/*.wav
and
gs://resampled_proof_of_ai_audio/augmented/foo/human/*.wav

where foo is the name of the augmentation, and bar is the name of the genAI model type.

For each category of file
    - downloads the files to a local directory
    - Serializes everything in that directory to a webdataset shard
    - Uploads the shard to GCS
    - Deletes the shard and audio files from local disk
"""

import os
import glob
import webdataset as wds
