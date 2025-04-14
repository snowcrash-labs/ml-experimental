"""
Script to generate augmented test samples.

Uses spotify pedalboard, and other libraries to apply
- Pitch shift
- Time stretch
- Reverb
- Light noise
- all of the above
"""

import argparse
import os
import random
import shutil
import logging
from pathlib import Path
import numpy as np
from tqdm import tqdm
from scipy import signal

# Fix the imports - all effects are directly in the pedalboard package
from pedalboard import Pedalboard, Reverb, PitchShift
from pedalboard.io import AudioFile
from librosa import effects as librosa_effects

# Setup logging
logging.basicConfig(level=logging.INFO, 
                    format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def ensure_dir(directory):
    """Make sure directory exists."""
    Path(directory).mkdir(parents=True, exist_ok=True)

def sample_files(directory, n=15):
    """Sample n audio files from directory."""
    all_files = [f for f in os.listdir(directory) if f.endswith(('.wav', '.mp3', '.flac'))]
    if len(all_files) <= n:
        return all_files
    return random.sample(all_files, n)

def read_audio_file(input_path, min_samples=2048):
    """Read audio file and perform basic validation"""
    try:
        with AudioFile(input_path) as f:
            audio = f.read(f.frames)
            sample_rate = f.samplerate
            
            # Check audio dimensions and size
            num_samples = len(audio) if audio.ndim == 1 else audio.shape[1]
            channels = 1 if audio.ndim == 1 else audio.shape[0]
            
            logger.debug(f"File: {input_path}, samples: {num_samples}, channels: {channels}")
            
            # Skip files with very few samples
            if num_samples < min_samples:
                logger.warning(f"File too short: {input_path} (samples: {num_samples})")
                return None, None
                
            return audio, sample_rate
    except Exception as e:
        logger.error(f"Error reading {input_path}: {e}")
        return None, None

def apply_effect(input_path, output_path, effect_func):
    """Generic function to apply an audio effect"""
    audio, sample_rate = read_audio_file(input_path)
    if audio is None:
        return False
    
    try:
        effected = effect_func(audio, sample_rate)
        
        with AudioFile(output_path, 'w', sample_rate, effected.shape[0]) as f:
            f.write(effected)
        return True
    except Exception as e:
        logger.error(f"Error processing {input_path}: {e}")
        return False

def pitch_shift_effect(audio, sample_rate, semitones=2):
    """Apply pitch shift to audio"""
    board = Pedalboard([PitchShift(semitones)])
    return board(audio, sample_rate)

def apply_pitch_shift(input_path, output_path, semitones=2):
    """Apply pitch shift to audio file."""
    return apply_effect(input_path, output_path, 
                        lambda a, sr: pitch_shift_effect(a, sr, semitones))

def time_stretch_effect(audio, sample_rate):
    """
    Apply time stretching to audio using simple resampling with a random factor.
    
    Randomly selects a stretch factor between 0.6 and 1.4:
    > 1: Speeds up audio (shorter duration)
    < 1: Slows down audio (longer duration)
    """
    try:
        # Randomly select a stretch factor between 0.6 and 1.4
        stretch_factor = random.uniform(0.6, 1.4)
        logger.info(f"Using random stretch factor: {stretch_factor:.2f}")
        
        logger.info(f"Audio shape prior to time stretch: {audio.shape}")
        
        # Calculate the number of output samples after stretching
        output_samples = int(audio.shape[-1] / stretch_factor)
        
        # For mono audio
        if audio.ndim == 1:
            stretched = signal.resample(audio, output_samples)
        # For stereo audio
        else:
            # Process each channel separately
            stretched = np.zeros((audio.shape[0], output_samples))
            for channel in range(audio.shape[0]):
                stretched[channel] = signal.resample(audio[channel], output_samples)
        
        logger.info(f"Audio shape after time stretch: {stretched.shape}")
        return stretched
        
    except Exception as e:
        logger.error(f"Error in time stretch: {e}")
        return audio  # Return original on error

def apply_time_stretch(input_path, output_path):
    """Apply time stretching with random factor to audio file."""
    return apply_effect(input_path, output_path, time_stretch_effect)

def reverb_effect(audio, sample_rate):
    """Apply reverb to audio"""
    board = Pedalboard([Reverb(room_size=0.5, damping=0.5, wet_level=0.3, dry_level=0.8)])
    return board(audio, sample_rate)

def apply_reverb(input_path, output_path):
    """Apply reverb to audio file."""
    return apply_effect(input_path, output_path, reverb_effect)

def noise_effect(audio, sample_rate, noise_level=0.01):
    """Apply light noise to audio"""
    noise = np.random.normal(0, noise_level, audio.shape)
    noisy_audio = audio + noise
    return np.clip(noisy_audio, -1.0, 1.0)  # Normalize to avoid clipping

def apply_noise(input_path, output_path, noise_level=0.01):
    """Apply light noise to audio file."""
    return apply_effect(input_path, output_path, 
                        lambda a, sr: noise_effect(a, sr, noise_level))

def all_effects(audio, sample_rate):
    """Apply all effects in sequence"""
    # Apply pitch shift
    audio = pitch_shift_effect(audio, sample_rate, 1.5)
    
    # Apply time stretch (randomly)
    audio = time_stretch_effect(audio, sample_rate)
    
    # Apply reverb
    audio = reverb_effect(audio, sample_rate)
    
    # Apply light noise
    audio = noise_effect(audio, sample_rate, 0.005)
    
    return audio

def apply_all(input_path, output_path):
    """Apply all augmentations in sequence."""
    return apply_effect(input_path, output_path, all_effects)

def main():
    parser = argparse.ArgumentParser(description="Generate augmented test samples from AI and human audio directories.")
    parser.add_argument("--human_dir", default="/home/benjaminresnick/git/sc-hiro-backend/data/human_small_test/test_set/", help="Directory containing human audio files")
    parser.add_argument("--ai_dir", default="/home/benjaminresnick/git/sc-hiro-backend/data/ai_small_test/sample_ai/", help="Directory containing AI audio files")
    parser.add_argument("--output_dir", default="./data/augmented", help="Base output directory for augmented files")
    parser.add_argument("--n_samples", type=int, default=15, help="Number of samples to take from each directory")
    parser.add_argument("--debug", action="store_true", help="Enable debug logging")
    args = parser.parse_args()
    
    if args.debug:
        logger.setLevel(logging.DEBUG)

    # Define conditions and their corresponding augmentation functions
    conditions = {
        "pitch_shift": apply_pitch_shift,
        "time_stretch": apply_time_stretch,
        "reverb": apply_reverb,
        "noise": apply_noise,
        "all": apply_all
    }

    # Create output directories
    for source in ["human", "ai"]:
        # Create baseline directory
        baseline_dir = os.path.join(args.output_dir, f"{source}_baseline")
        ensure_dir(baseline_dir)
        
        # Create augmentation directories
        for condition in conditions.keys():
            output_path = os.path.join(args.output_dir, f"{source}_{condition}")
            ensure_dir(output_path)

    # Process human files
    human_files = sample_files(args.human_dir, args.n_samples)
    successful = 0
    for filename in tqdm(human_files, desc="Processing human files"):
        input_path = os.path.join(args.human_dir, filename)
        
        # Copy to baseline directory
        baseline_dir = os.path.join(args.output_dir, "human_baseline")
        baseline_path = os.path.join(baseline_dir, filename)
        try:
            shutil.copy(input_path, baseline_path)
        except Exception as e:
            logger.error(f"Error copying {input_path}: {e}")
            continue
        
        # Apply augmentations
        success_count = 0
        for condition, augment_func in conditions.items():
            output_dir = os.path.join(args.output_dir, f"human_{condition}")
            output_path = os.path.join(output_dir, filename)
            if augment_func(input_path, output_path):
                success_count += 1
        
        if success_count == len(conditions):
            successful += 1

    # Process AI files
    ai_files = sample_files(args.ai_dir, args.n_samples)
    ai_successful = 0
    for filename in tqdm(ai_files, desc="Processing AI files"):
        input_path = os.path.join(args.ai_dir, filename)
        
        # Copy to baseline directory
        baseline_dir = os.path.join(args.output_dir, "ai_baseline")
        baseline_path = os.path.join(baseline_dir, filename)
        try:
            shutil.copy(input_path, baseline_path)
        except Exception as e:
            logger.error(f"Error copying {input_path}: {e}")
            continue
            
        # Apply augmentations
        success_count = 0
        for condition, augment_func in conditions.items():
            output_dir = os.path.join(args.output_dir, f"ai_{condition}")
            output_path = os.path.join(output_dir, filename)
            if augment_func(input_path, output_path):
                success_count += 1
                
        if success_count == len(conditions):
            ai_successful += 1

    # Print summary
    logger.info(f"Successfully processed {successful}/{len(human_files)} human files")
    logger.info(f"Successfully processed {ai_successful}/{len(ai_files)} AI files")
    logger.info(f"Augmentations applied: baseline, {', '.join(conditions.keys())}")
    logger.info(f"Files saved to: {args.output_dir}")

if __name__ == "__main__":
    main() 