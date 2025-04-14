"""Sound Patrol, 2025

Configurations, constants, and normalization functions for the v6 proof-of-human-service experiments.
"""

# Hyperparameters for processing audio files
samples_per_shard = 600
target_sr = 44100

# Hyperparameters for three different melspectrogram representations
FINE_TEMPORAL_HOP = 128
STANDARD_HOP = FINE_TEMPORAL_HOP*4
FINE_FREQUENCY_HOP = FINE_TEMPORAL_HOP*8

duration = 16  # seconds
def get_chunk_len_in_frames(hop_length):
    """ Calculate the # of frames which our model will process at once (16 seconds worth)
    """
    # Calculate frames per second (approximate)
    fps = target_sr / hop_length  # 344 FPS for small hop

    return int(duration * fps)  # 16 * 344 frames for small hop, length of one sample

FINE_TEMPORAL_CHUNK_LEN_IN_FRAMES = get_chunk_len_in_frames(FINE_TEMPORAL_HOP) # shortest hop length, longest chunk length
STANDARD_CHUNK_LEN_IN_FRAMES = get_chunk_len_in_frames(STANDARD_HOP)
FINE_FREQUENCY_CHUNK_LEN_IN_FRAMES = get_chunk_len_in_frames(FINE_FREQUENCY_HOP)

# Training hyperparameters
TRAINING = {
    "num_layers": 1,
    "lr": 3e-5,
    "batch_size": 100,
    "num_workers": 2,
}

MODEL_TYPES = [
    "unknown",
    "udio",
    "suno-2-0",
    "suno-3-0",
    "suno-3-5",
    "suno-4-0",
    "yue",
    "riffusion",
    "sonauto",
    "stable-audio",
    "audiogen",
]

HPARAMS = {
    "human_sample_weight": 1,
}

# Whitelist of model types to include in training
# Set to None or empty list to use all model types
MODEL_WHITELIST = None  # e.g. ["human", "udio", "suno-4-0"]

def parse_modeltype(m):
    """Convert model type string to integer ID by looking up normalized model type in MODEL_TYPES list.
    Returns index in MODEL_TYPES, defaulting to 0 (unknown) if not found."""
    s = str(m).lower()
    for i, model_type in enumerate(MODEL_TYPES):
        if model_type in s:
            return i
    return 0  # Default to unknown


def normalize_model_type(model_type: str) -> str:
    """Normalize model type to consistent format"""
    model_type = model_type.lower().replace(".", "-")
    if model_type in ["udio", "udio-130", "udio-v130"]:
        return "udio"
    if model_type == "suno-2":
        return "suno-2-0"
    if model_type == "suno-3":
        return "suno-3-0"
    if model_type == "suno-4":
        return "suno-4-0"
    if model_type in ["suno-2-0", "suno-3-0", "suno-3-5", "suno-4-0"]:
        return model_type
    if model_type in ["yue"]:
        return "yue"
    if model_type in ["riffusion"]:
        return "riffusion"
    if model_type in ["sonauto"]:
        return "sonauto"
    if model_type in ["stable-audio"]:
        return "stable-audio"
    if model_type in ["audiogen"]:
        return "audiogen"
    
    return "unknown"
