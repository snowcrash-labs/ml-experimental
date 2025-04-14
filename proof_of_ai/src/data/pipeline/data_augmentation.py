import torch
import random
import torchaudio
import logging
logger = logging.getLogger("data aug")

def add_quantization_noise(waveform, bits):
    """Simulate lower bit depth encoding"""
    max_val = 2**(bits-1)
    # Apply quantization
    waveform_quantized = torch.round(waveform * max_val) / max_val
    return waveform_quantized

def resample_augmentation(waveform, orig_sr, severity=None, target_sr=None, use_common_rates_prob=0.6):
    """Simulate compression artifacts through downsampling and upsampling
    
    Args:
        waveform: Input audio waveform
        orig_sr: Original sample rate
        severity: Severity of the effect (0.2-0.8) if using random logic
        target_sr: Optional specific target sample rate
        use_common_rates_prob: Probability of using common sample rates (x)
        use_random_logic_prob: Probability of using existing random logic (y)
    """
    # Define common sample rates used in compression
    common_sample_rates = [11025, 16000, 22050, 32000]
    
    # Determine which approach to use
    rand_val = random.random()
    
    # If target_sr is explicitly provided, use it
    if target_sr is not None:
        pass  # Keep the provided target_sr
    # Otherwise, decide based on probabilities
    elif rand_val < use_common_rates_prob:
        # Use one of the common sample rates (lower than original)
        valid_rates = [sr for sr in common_sample_rates if sr < orig_sr]
        if valid_rates:
            target_sr = random.choice(valid_rates)
        else:
            target_sr = orig_sr // 2  # Fallback if no valid common rates
    else:  # use_random_logic_prob
        # Use the existing random logic
        if severity is None:
            # Random severity between 0.2 (mild) and 0.8 (severe)
            severity = random.uniform(0.2, 0.8)
        
        # Calculate target sample rate for downsampling
        # More severe = lower sample rate
        min_sr = 11025  # Most aggressive downsampling
        max_sr = orig_sr * 0.9  # Mild downsampling
        target_sr = int(max_sr - severity * (max_sr - min_sr))
        
        # Optionally add some jitter to make artifacts less predictable
        target_sr = int(target_sr * random.uniform(0.95, 1.05))
    
    # Make sure target_sr is valid
    target_sr = max(8000, min(orig_sr-1000, target_sr))
    
    # Downsample
    resampler_down = torchaudio.transforms.Resample(
        orig_freq=orig_sr, new_freq=target_sr
    ).to(waveform.device)
    downsampled = resampler_down(waveform)
    
    # Upsample back to original
    resampler_up = torchaudio.transforms.Resample(
        orig_freq=target_sr, new_freq=orig_sr
    ).to(waveform.device)
    upsampled = resampler_up(downsampled)
    
    # Ensure output has same length as input
    if upsampled.size(-1) != waveform.size(-1):
        if upsampled.size(-1) > waveform.size(-1):
            upsampled = upsampled[..., :waveform.size(-1)]
        else:
            # Pad with zeros or replicate last value
            padding = torch.zeros_like(waveform[..., :waveform.size(-1) - upsampled.size(-1)])
            upsampled = torch.cat([upsampled, padding], dim=-1)
    
    return upsampled


def compression_simulation_augmentation(waveform, orig_sr, probability):
    """Apply a combination of different compression-like artifacts"""
    # Make sure waveform is on the right device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if waveform.device.type == "cpu" and device.type == "cuda":
        logger.debug(f"Moving waveform to {device}")
        waveform = waveform.to(device)
    
    if random.random() < probability:
        # Apply resampling
        waveform = resample_augmentation(waveform, orig_sr)
        logger.debug(f"resampled waveform")
    
    if random.random() < probability:
        # Apply quantization noise
        common_bit_depths = [8, 12, 16, 24]  # Emphasize lower quality
        bits = random.choice(common_bit_depths)
        waveform = add_quantization_noise(waveform, bits=bits)
        logger.debug(f"quantized waveform")
    
    return waveform