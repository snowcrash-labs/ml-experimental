"""Sound Patrol, 2025

Extracts features from audio files.
"""

import torch
import torchaudio
import logging

logger = logging.getLogger("create_webdataset")
logger.setLevel(logging.INFO)

from proof_of_human_service.experiments.v6.config_and_norm import (
    target_sr,
    FINE_TEMPORAL_HOP,
    STANDARD_HOP,
    FINE_FREQUENCY_HOP,
    FINE_TEMPORAL_CHUNK_LEN_IN_FRAMES,
    STANDARD_CHUNK_LEN_IN_FRAMES,
    FINE_FREQUENCY_CHUNK_LEN_IN_FRAMES,
)


def extract_chunks(spec, step, is_inference=False):
    """
    Given a spectrogram tensor of shape (1, n_mels, total_frames),
    extracts multiple chunks.

    Steps through the spectrogram by step size.
    If a chunk would extend past the end, it is padded.

    By convention, we extract 16 second chunks ("chunk_len_in_frames" == step)
    """
    #if is_inference:
    #    print(f"generating chunks with args {step}")
    #    print(f"spec shape: {spec.shape}")
    _, _, total_frames = spec.shape
    chunks = []
    start = 0

    while start < total_frames:
        end = start + step

        if end <= total_frames:
            # Extract chunk directly
            chunk = spec[:, :, start:end]
        else:
            # Pad if needed
            chunk = spec[:, :, start:]
            pad_needed = end - total_frames
            chunk = torch.nn.functional.pad(chunk, (0, pad_needed))

        # Regardless of the chosen chunk length, pad the output tensor to max_frames.
        if chunk.shape[-1] < step:
            pad_amount = step - chunk.shape[-1]
            chunk = torch.nn.functional.pad(chunk, (0, pad_amount))

        chunks.append(chunk)
        start += step

    return chunks



def mel_transform_fine_temporal(device):
    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=target_sr,
        n_fft=256,  # smaller FFT window means more time resolution, less frequency resolution
        win_length=None,  # defaults to n_fft
        hop_length=FINE_TEMPORAL_HOP,  # smaller hop length to enhance temporal resolution
        n_mels=32,
        mel_scale="slaney",
        f_max=target_sr / 2,
        norm="slaney",
    ).to(device)
    return mel_transform


def mel_transform_standard(device):
    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=target_sr,
        n_fft=1024,
        hop_length=STANDARD_HOP,
        n_mels=128,
        win_length=None,
        mel_scale="slaney",
        f_max=target_sr / 2,
        norm="slaney",
    ).to(device)
    return mel_transform


def mel_transform_fine_frequency(device):
    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=target_sr,
        n_fft=2048,  # larger FFT window means more frequency resolution, less time resolution
        win_length=None,  # defaults to n_fft
        hop_length=FINE_FREQUENCY_HOP,  # moderate hop length
        n_mels=256,
        mel_scale="slaney",
        f_max=target_sr / 2,
        norm="slaney",
    ).to(device)
    return mel_transform


def extract_features(waveform, sr, device, is_inference=False):
    if sr != target_sr:
        resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=target_sr).to(
            device
        )
        waveform = resampler(waveform.to(device))
    else:
        waveform = waveform.to(device)
    waveform = torch.clamp(waveform, -1, 1)
    # Define mel spectrogram transform (parameters can be tweaked)

    logger.debug(f"Defining mel spectrogram transform")

    mel_transforms = [
        ("fine_temporal_mels", mel_transform_fine_temporal(device)),
        ("fine_frequency_mels", mel_transform_fine_frequency(device)),
        ("standard_mels", mel_transform_standard(device)),
    ]

    transform_chunks = {}
    for name, mel_transform in mel_transforms:
        if name == "fine_temporal_mels":
            step = FINE_TEMPORAL_CHUNK_LEN_IN_FRAMES
        elif name == "fine_frequency_mels":
            step = FINE_FREQUENCY_CHUNK_LEN_IN_FRAMES
        elif name == "standard_mels":
            step = STANDARD_CHUNK_LEN_IN_FRAMES
        spec = mel_transform(waveform)
        EPSILON = 1e-6
        spec = torch.log(spec + EPSILON)
        spec = spec[:1]
        # log shape of spec
        #logger.info(f"Spec shape: {name} {spec.shape}")
        logger.debug(f"Extracting chunks with args {step}")
        chunks = extract_chunks(spec, step, is_inference)
        transform_chunks[name] = chunks

    # Create a list of chunk sets for each time position
    # Each item is (temporal_name, temporal_chunk, frequency_name, frequency_chunk)
    temporal_name, frequency_name, standard_name = mel_transforms[0][0], mel_transforms[1][0], mel_transforms[2][0] 
    temporal_chunks = transform_chunks[temporal_name]
    frequency_chunks = transform_chunks[frequency_name]
    standard_chunks = transform_chunks[standard_name]

    # Make sure we have the same number of chunks from both transforms
    assert len(temporal_chunks) == len(
        frequency_chunks
    ) == len(standard_chunks), "Chunk lists should have the same length"


    # Create structured chunks with metadata
    structured_chunks = [
        (temporal_name, temp_chunk, frequency_name, freq_chunk, standard_name, standard_chunk)
        for temp_chunk, freq_chunk, standard_chunk in zip(temporal_chunks, frequency_chunks, standard_chunks)
    ]

    return structured_chunks
