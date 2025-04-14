""" Test samples script 

Ablates / benchmarksdifferent aggregator inference methods.
"""

import argparse
import pandas as pd
import numpy as np
import datetime


from proof_of_human_service.experiments.v6.inference.aggregator_inference import (
    run_inference_on_dir,
)
from proof_of_human_service.experiments.v6.inference.metrics import calculate_metrics
from proof_of_human_service.experiments.v6.inference.confidence_calibration import (
    PredictionCalibrator,
)



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint_filepath",
        #default="./wandb_logs/audio_ai_aggregator_v4/cyqvh9xz/checkpoints/best-epoch=43-val_loss_final=0.05-val_acc_final=1.00.ckpt",
        #default="./wandb_logs/audio_ai_aggregator_v4/d43q8p8y/checkpoints/best-epoch=59-val_loss=0.00-val_acc=0.00.ckpt", # best model
        default="./wandb_logs/audio_ai_aggregator_v4/0621j17j/checkpoints/periodic-epochepoch=56.ckpt", # last model
    )


    #parser.add_argument("--human_dir", default="./data/singfake/ai/")
    #parser.add_argument("--ai_dir", default="./data/singfake/human/")
    #parser.add_argument("--human_dir", default="./data/human_bigger_test/human_test/")
    #parser.add_argument("--ai_dir", default="./data/ai_bigger_test/ai_test/")
    parser.add_argument("--human_dir", default="./data/human_small_test/test_set/")
    parser.add_argument("--ai_dir", default="./data/full_benchmark/suno/")
    args = parser.parse_args()

    audio_dirs = [(args.human_dir, "human"), (args.ai_dir, "ai")]
    print("\n=== MODEL BENCHMARK ===")

    results_df = run_inference_on_dir(args.checkpoint_filepath, audio_dirs)

    print(results_df.head())

    # Apply confidence calibration
    print("\n=== Applying Confidence Calibration ===")
    calibrator = PredictionCalibrator()
    results_df["confidence_level"] = [
        calibrator.predict_from_inference_json(
            {
                "is_human": row["is_human"],
                "human_probability": row["human_probability"],
                "chunk_human_probabilities": row["chunk_human_probabilities"],
                "chunk_model_types": row["chunk_model_types"],
                "chunk_model_type_probabilities": row["chunk_model_type_probabilities"],
            }
        )
        for _, row in results_df.iterrows()
    ]

    # Drop columns before saving chunk_human_probabilities,chunk_model_types,chunk_model_type_probabilities
    results_df = results_df.drop(
        columns=[
            "chunk_human_probabilities",
            "chunk_model_types",
            "chunk_model_type_probabilities",
        ]
    )
    model_name = args.checkpoint_filepath.split('/')[-1]
    current_date = datetime.datetime.now().strftime('%Y%m%d')
    results_filename = f"{current_date}_{model_name}.csv"
    results_df.to_csv(results_filename)

    print("Suno v4 metrics:")
    # print(calculate_metrics(results_df, optional_file_filter="Suno v4"))
    print("Suno v3.5 metrics:")
    # print(calculate_metrics(results_df, optional_file_filter="Suno v3.5"))
    print("Udio metrics:")
    # print(calculate_metrics(results_df, optional_file_filter="Udio"))
    print("\nOverall classification metrics:")
    print(calculate_metrics(results_df))


if __name__ == "__main__":
    main()
