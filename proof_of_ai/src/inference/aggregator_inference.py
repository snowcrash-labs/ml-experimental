import os, glob, torch, torch.nn.functional as F
import pandas as pd
from tqdm import tqdm

from proof_of_human_service.experiments.v6.train.aggregator_module import (
    AggregatorModule,
)
from proof_of_human_service.experiments.v6.data_pipeline.create_dataset import (
    process_file,
)
from proof_of_human_service.experiments.v6.config_and_norm import MODEL_TYPES, TRAINING
import traceback


def run_inference_on_dir(aggregator_ckpt, test_tuples):
    results = []
    for test_tuple in test_tuples:  # test and train tuples
        audio_dir, true_label = test_tuple
        print(f"running inference using {aggregator_ckpt}")
        model = AggregatorModule.load_from_checkpoint(
            aggregator_ckpt,
            num_layers=TRAINING["num_layers"],
            lr=3e-5,
        )
        model.eval()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)

        # Correctly handle multiple file extensions
        audio_files = glob.glob(os.path.join(audio_dir, "*.wav")) + \
                     glob.glob(os.path.join(audio_dir, "*.mp3")) + \
                     glob.glob(os.path.join(audio_dir, "*.ogg"))

        for audio_file in tqdm(audio_files, desc=f"Running inference on {len(audio_files)} files"):
            results.append(
                {
                    "true_label": true_label,
                    **run_aggregator_inference(model, audio_file),
                }
            )
    return pd.DataFrame(results)


def run_aggregator_inference(model, audio_file):

    try:
        # print(f"processing file {audio_file}...")
        # Note: other args aren't used at inference
        _, chunk_tuples, _, _, _ = process_file(
            (audio_file, None, None, None),
            is_inference=True,
        )
        
        with torch.no_grad():
            # Take up to 10 chunks to avoid memory issues
            chunks_to_process = chunk_tuples[:10] if len(chunk_tuples) > 10 else chunk_tuples
            
            # Extract temporal and frequency chunks
            temporal_chunks = [chunk[1] for chunk in chunks_to_process]  # temporal_chunk is at index 1
            frequency_chunks = [chunk[3] for chunk in chunks_to_process]  # frequency_chunk is at index 3
            
            # Convert lists to tensors and prepare for model
            temporal_specs = torch.stack(temporal_chunks, dim=0)
            frequency_specs = torch.stack(frequency_chunks, dim=0)

            # Do batched inference on all chunks at once
            binary_logits, model_type_logits = model(temporal_specs, frequency_specs)

            # Average logits across chunks for binary prediction
            avg_binary_logits = torch.mean(binary_logits, dim=0, keepdim=True)

            # Get model type predictions for each chunk
            model_type_probs = F.softmax(model_type_logits, dim=1)
            model_type_preds = torch.argmax(model_type_probs, dim=1)

            # Check if all chunks agree on model type
            string_pred_types = [MODEL_TYPES[pred.item()] for pred in model_type_preds]
            if torch.all(model_type_preds == model_type_preds[0]):
                model_type = MODEL_TYPES[model_type_preds[0].item()]
            else:
                # Check if all predictions are suno variants
                all_suno = all("suno" in pred_type for pred_type in string_pred_types)
                if all_suno:
                    model_type = "suno"
                else:
                    model_type = "unknown"

            # Get per-chunk binary predictions
            chunk_probs = F.softmax(binary_logits, dim=1)
            chunk_human_probs = 1.0 - chunk_probs[:, 1]

            # Get final binary prediction from averaged logits
            prob = F.softmax(avg_binary_logits, dim=1)[0, 1].item()
            human_prob = 1.0 - prob
            is_human = human_prob > 0.5

            return {
                "file": os.path.basename(audio_file),
                "is_human": is_human,
                "human_probability": human_prob,
                "chunk_human_probabilities": chunk_human_probs.tolist(),
                "chunk_model_types": string_pred_types,
                "chunk_model_type_probabilities": model_type_probs.tolist(),
                "model_type": model_type,
            }
    except Exception as e:
        print(f"error processing file {audio_file}: {e}")
        print("Stack trace:")
        print(traceback.format_exc())
        return {"file": os.path.basename(audio_file), "is_human": None, "human_probability": None, "error": str(e)}


def run_ensembled_inference_on_dir(aggregator_ckpts, test_tuples):
    """
    Run inference using multiple model checkpoints and average the results.
    
    Args:
        aggregator_ckpts: List of checkpoint paths
        test_tuples: List of tuples containing (audio_dir, true_label)
        
    Returns:
        tuple: (averaged_df, list_of_dfs)
            - averaged_df: DataFrame with averaged human_probability across checkpoints
            - list_of_dfs: List of DataFrames, one per checkpoint
    """
    all_dfs = []
    
    # Run inference for each checkpoint
    for ckpt in aggregator_ckpts:
        df = run_inference_on_dir(ckpt, test_tuples)
        all_dfs.append(df)
    
    # Create an averaged dataframe
    if all_dfs:
        # Ensure we have exactly 2 checkpoints as required
        assert len(all_dfs) == 2, "This function requires exactly 2 checkpoints"
        
        # Get DataFrames for each checkpoint
        df1 = all_dfs[0]
        df2 = all_dfs[1]
        
        # Merge the two dataframes on 'file'
        merged_df = pd.merge(df1, df2, on=['file', 'true_label'], suffixes=('_ckpt1', '_ckpt2'))
        
        # Apply weighted averaging - 0.3 for first checkpoint, 0.7 for second
        merged_df['human_probability'] = 0.3 * merged_df['human_probability_ckpt1'] + 0.7 * merged_df['human_probability_ckpt2']
        merged_df['is_human'] = merged_df['human_probability'] > 0.5
        
        # Determine model type
        def get_model_type(row):
            if row['model_type_ckpt1'] == row['model_type_ckpt2']:
                return row['model_type_ckpt1']
            return "unknown"
        
        merged_df['model_type'] = merged_df.apply(get_model_type, axis=1)
        
        # Select the columns for the final output
        averaged_df = merged_df[['file', 'true_label', 'is_human', 'human_probability', 'model_type']]
    else:
        averaged_df = pd.DataFrame()
    
    return averaged_df, all_dfs
