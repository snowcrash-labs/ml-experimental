import os, sys, logging
import torch, torch.nn as nn, torch.nn.functional as F
import pytorch_lightning as pl
from torchmetrics import Accuracy, F1Score, Precision, Recall
import torchmetrics

from proof_of_human_service.experiments.v6.config_and_norm import (
    FINE_TEMPORAL_CHUNK_LEN_IN_FRAMES,
    MODEL_TYPES,
)

from proof_of_human_service.experiments.v6.train.resnet import ResnetFeatureExtractor
from proof_of_human_service.experiments.v6.train.transformer import (
    TransformerAggregator,
)
from proof_of_human_service.experiments.v6.config_and_norm import (
    MODEL_TYPES,
    HPARAMS,
)

# Add project root if needed
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
sys.path.append(project_root)

# --- Logging ---
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("train_lstm_aggregator")


# --- Lightning module combining snippet model (for feature extraction) and aggregator ---
num_model_logits = len(MODEL_TYPES)
logger.info(f"Number of model logits: {num_model_logits}")
class AggregatorModule(pl.LightningModule):
    def __init__(self, num_layers, lr=3e-5, num_model_types=num_model_logits):
        """
        snippet_model: frozen backbone with a .backbone attribute.
        aggregator_input_dim: embedding dimension from snippet_model.backbone.
        num_model_types: number of model type classes.
        """
        super().__init__()
        # Internally instantiate the snippet model from scratch.
        self.snippet_model = ResnetFeatureExtractor()

        # Use 2-channel dummy input to determine aggregator input dimension
        dummy_chunk = torch.randn(1, 2, 256, 200)
        with torch.no_grad():
            dummy_feat = self.snippet_model(dummy_chunk)
        aggregator_input_dim = dummy_feat.shape[-1]
        logger.info(f"Determined aggregator input dim: {aggregator_input_dim}")

        self.aggregator = TransformerAggregator(
            input_dim=aggregator_input_dim,
            num_heads=4,
            max_len=FINE_TEMPORAL_CHUNK_LEN_IN_FRAMES,
            num_model_types=num_model_types,
            dropout=0.1,
            num_layers=num_layers,
        )

        self.lr = lr



        # Train metrics
        self.train_acc = Accuracy(task="binary")
        self.train_f1 = F1Score(task="binary")
        self.train_precision = Precision(task="binary")
        self.train_recall = Recall(task="binary")
        self.train_model_type_acc = Accuracy(
            task="multiclass", num_classes=num_model_types
        )

        self.val_acc = Accuracy(task="binary")
        self.val_f1 = F1Score(task="binary")
        self.val_precision = Precision(task="binary")
        self.val_recall = Recall(task="binary")
        self.val_model_type_acc = Accuracy(
            task="multiclass", num_classes=num_model_types
        )
        
        # Add specificity (True Negative Rate) metric for tracking human sample classification accuracy
        self.val_TN_rate = torchmetrics.Specificity(task="binary")
        
        # Add validation loss metric
        self.val_loss_metric = torchmetrics.MeanMetric()
        
        # Update model type mapping for module-level metrics. DRY up by iterating MODEL_TYPES
        # For per-model-type metrics, we typically want to track non-binary samples.
        # We exclude "unknown" and "human" from per-model-type breakdowns.
        self.model_types_to_track = [
            mt for mt in MODEL_TYPES if mt not in ("unknown", "human")
        ]
        self.model_type_to_module_name = {
            mt: mt.replace("-", "_") for mt in self.model_types_to_track
        }
        self.module_name_to_model_type = {
            v: k for k, v in self.model_type_to_module_name.items()
        }

        # Initialize per-model-type accuracy metrics
        self.train_model_accs = nn.ModuleList(
            [Accuracy(task="binary") for _ in range(len(MODEL_TYPES))]
        )
        self.val_model_accs = nn.ModuleList(
            [Accuracy(task="binary") for _ in range(len(MODEL_TYPES))]
        )

        # Define model type weights - unknown (index 0) gets higher weight
        # Register as buffer so it's automatically moved to correct device and included in state dict
        model_type_weights = torch.ones(num_model_types)
        model_type_weights[0] = 2.0  # Higher penalty for misclassifying true "unknown" samples
        self.register_buffer("model_type_weights", model_type_weights)

        self.incorrect_predictions = []

    def extract_embeddings(self, temp_specs, freq_specs):
        """
        Given batches of temporal and frequency spectrograms (both B, 1, n_mels, T),
        splits each into 0.8‑s chunks, combines them into 2-channel inputs,
        runs all chunks through snippet_model.backbone, and returns a list of tensors [(num_chunks_i, embed_dim)].
        """
        # Ensure both inputs have the same batch size
        assert temp_specs.size(0) == freq_specs.size(0), "Batch sizes must match"
        # Ensure both inputs have the same mel dimension after interpolation
        assert temp_specs.size(2) == freq_specs.size(2), "Mel dimensions must match after interpolation"
        # Ensure both inputs have the same time dimension after interpolation
        assert temp_specs.size(3) == freq_specs.size(3), "Time dimensions must match after interpolation"
        
        # Stack the temporal and frequency specs along channel dimension
        # From [(B, 1, n_mels, T), (B, 1, n_mels, T)] to (B, 2, n_mels, T)
        combined_specs = torch.cat([temp_specs, freq_specs], dim=1)
        
        # Batch size and dimensions
        B = combined_specs.size(0)
        n_mels = combined_specs.size(2)
        max_len = combined_specs.size(3)
        
        # Reshape to merge batch and channel dimensions for unfold operation
        # (B, 2, n_mels, T) -> (B*2, n_mels, T)
        specs_3d = combined_specs.view(-1, n_mels, max_len)
        
        # Get chunks for all specs at once: (B*2, n_mels, num_chunks, chunk_len)
        chunks = specs_3d.unfold(dimension=2, size=200, step=200)
        
        # Get dimensions
        _, M, C, L = chunks.shape  # M=n_mels, C=num_chunks, L=chunk_len
        
        # Reshape to maintain the 2-channel information while vectorizing the batch processing
        # (B*2, n_mels, num_chunks, chunk_len) -> (B, 2, n_mels, num_chunks, chunk_len) -> (B*num_chunks, 2, n_mels, chunk_len)
        chunks = chunks.view(B, 2, M, C, L)
        chunks = chunks.permute(0, 3, 1, 2, 4).contiguous()  # (B, num_chunks, 2, n_mels, chunk_len)
        chunks = chunks.view(-1, 2, M, L)  # (B*num_chunks, 2, n_mels, chunk_len)
        
        # Process all chunks at once through the backbone
        feats = self.snippet_model.backbone(chunks.to(self.device))
        
        # Split back into per-sequence chunks using actual number of chunks per sequence
        # Each sequence has C chunks
        return feats.split([C] * B)

    def forward(self, temp_specs, freq_specs):
        """
        Expects two batches of spectrogram tensors: temporal and frequency.
        Returns (binary_logits, model_type_logits) for the batch.
        """
        # Interpolate to make the dimensions match
        temp_specs = F.interpolate(temp_specs, scale_factor=(8, 1), mode='bilinear', align_corners=False)
        freq_specs = F.interpolate(freq_specs, scale_factor=(1, 8), mode='bilinear', align_corners=False)
        
        # Extract embeddings using both spectrograms
        embeddings_list = self.extract_embeddings(temp_specs, freq_specs)
        
        # Pad sequences to same length for batch processing
        padded = nn.utils.rnn.pad_sequence(embeddings_list, batch_first=True)
        
        # Pass through transformer aggregator
        return self.aggregator(padded)

    def _maybe_convert(self, labels):
        if isinstance(labels, list):
            return torch.tensor(labels, dtype=torch.long, device=self.device)
        return labels.to(self.device)
    
    def _get_sample_weighted_binary_loss(self, binary_logits, binary_labels):
        binary_loss = F.cross_entropy(binary_logits, binary_labels, reduction="none")
        sample_weights = torch.ones_like(binary_labels, dtype=torch.float32)
        human_mask = (binary_labels == 0) # Identify human samples
        sample_weights[human_mask] = HPARAMS["human_sample_weight"] # Apply weight to human samples
        weighted_binary_loss = binary_loss * sample_weights
        return weighted_binary_loss.mean()

    def training_step(self, batch, batch_idx):
        temp_specs, freq_specs, binary_labels, model_type_labels, filenames = batch
        binary_labels = self._maybe_convert(binary_labels)
        model_type_labels = self._maybe_convert(model_type_labels)
        binary_logits, model_type_logits = self.forward(temp_specs, freq_specs)

        # Binary loss remains unchanged
        binary_loss = self._get_sample_weighted_binary_loss(binary_logits, binary_labels)

        # Weighted model type loss
        model_type_loss = F.cross_entropy(
            model_type_logits,
            model_type_labels,
            weight=self.model_type_weights,  # Weights automatically on correct device
            reduction="mean",
        )

        loss = binary_loss + 0.1 * model_type_loss
        preds = torch.argmax(binary_logits, dim=1)
        self.train_acc.update(preds, binary_labels)
        self.train_f1.update(preds, binary_labels)
        self.train_precision.update(preds, binary_labels)
        self.train_recall.update(preds, binary_labels)
        self.train_model_type_acc.update(
            torch.argmax(model_type_logits, dim=1), model_type_labels
        )

        binary_probs = F.softmax(binary_logits, dim=1)[:, 1]
        # Update per-model-type metrics
        for model_idx in range(len(MODEL_TYPES)):
            mask = model_type_labels == model_idx
            if mask.any():
                self.train_model_accs[model_idx].update(
                    binary_probs[mask], binary_labels[mask]
                )

        self.log("train_loss", loss, prog_bar=True, on_epoch=True)
        self.log("train_binary_loss", binary_loss, prog_bar=True, on_epoch=True)
        self.log("train_model_type_loss", model_type_loss, prog_bar=True, on_epoch=True)
        self.log("train_acc", self.train_acc, prog_bar=True, on_epoch=True)
        self.log("train_f1", self.train_f1, prog_bar=True, on_epoch=True)
        self.log("train_precision", self.train_precision, prog_bar=True, on_epoch=True)
        self.log("train_recall", self.train_recall, prog_bar=True, on_epoch=True)
        self.log(
            "train_model_type_acc",
            self.train_model_type_acc,
            prog_bar=True,
            on_epoch=True,
        )
        return loss

    def on_train_epoch_end(self):
        # Log per-model-type metrics computed over the whole epoch.
        metric_dict = {}
        for model_idx, model_name in enumerate(MODEL_TYPES):
            acc = self.train_model_accs[model_idx].compute()
            metric_dict[f"val_acc_{model_name}"] = acc
            self.train_model_accs[model_idx].reset()
        self.log_dict(metric_dict, sync_dist=True)

    def validation_step(self, batch, batch_idx):
        temp_specs, freq_specs, binary_labels, model_type_labels, filenames = batch
        binary_labels = self._maybe_convert(binary_labels)
        model_type_labels = self._maybe_convert(model_type_labels)
        binary_logits, model_type_logits = self.forward(temp_specs, freq_specs)
        
        # Use the same loss calculation as in training_step
        # Sample-weighted binary loss
        binary_loss = self._get_sample_weighted_binary_loss(binary_logits, binary_labels)
        
        # Weighted model type loss
        model_type_loss = F.cross_entropy(
            model_type_logits,
            model_type_labels,
            weight=self.model_type_weights,  # Weights automatically on correct device
            reduction="mean",
        )
        
        # Use the same weighting factor as in training
        loss = binary_loss + 0.1 * model_type_loss

        preds = torch.argmax(binary_logits, dim=1)
        binary_probs = F.softmax(binary_logits, dim=1)[:, 1]
        self.val_acc.update(preds, binary_labels)
        self.val_f1.update(preds, binary_labels)
        self.val_precision.update(binary_probs, binary_labels)
        self.val_recall.update(binary_probs, binary_labels)
        self.val_model_type_acc.update(
            torch.argmax(model_type_logits, dim=1), model_type_labels
        )
        
        # Update specificity metric
        # For binary classification where 0=human, 1=AI, specificity = % of humans correctly classified
        self.val_TN_rate.update(binary_probs, binary_labels)

        # Update per-model-type metrics
        for model_idx in range(len(MODEL_TYPES)):
            mask = model_type_labels == model_idx
            if mask.any():
                self.val_model_accs[model_idx].update(
                    binary_probs[mask], binary_labels[mask]
                )

        # Update the loss metric
        self.val_loss_metric.update(loss)
        
        # Log the validation loss at step level with on_epoch=True
        # This ensures the ModelCheckpoint callback can see it
        self.log("val_loss_final", loss, on_step=False, on_epoch=True, sync_dist=True)
        
        # Additionally log component losses for debugging
        self.log("val_binary_loss", binary_loss, on_step=False, on_epoch=True, sync_dist=True)
        self.log("val_model_type_loss", model_type_loss, on_step=False, on_epoch=True, sync_dist=True)
        
        # We keep these step-wise logs,
        # but don't use them for checkpointing
        self.log(
            "val_loss_step",
            loss,
            prog_bar=True,
            sync_dist=False,
            on_step=True,
            on_epoch=False,
        )
        
        # Find incorrect predictions
        incorrect_mask = preds != binary_labels
        if len(self.incorrect_predictions) < 50 and incorrect_mask.any():
            incorrect_filenames = [filenames[i] for i in range(len(filenames)) if incorrect_mask[i]]
            incorrect_types = [MODEL_TYPES[model_type_labels[i].item()] for i in range(len(model_type_labels)) if incorrect_mask[i]]
            incorrect_labels = [binary_labels[i].item() for i in range(len(binary_labels)) if incorrect_mask[i]]
            incorrect_preds = [preds[i].item() for i in range(len(preds)) if incorrect_mask[i]]
            
            # Store tuples of (filename, actual_label, predicted_label, model_type)
            for i in range(len(incorrect_filenames)):
                self.incorrect_predictions.append({
                    'filename': incorrect_filenames[i],
                    'actual': 'AI' if incorrect_labels[i] else 'Human',
                    'predicted': 'AI' if incorrect_preds[i] else 'Human',
                    'model_type': incorrect_types[i]
                })
                if len(self.incorrect_predictions) >= 50:
                    break

        
        return loss

    def on_validation_epoch_end(self):
        # Log per-model-type metrics computed over the whole epoch.
        metric_dict = {}
        for model_idx, model_name in enumerate(MODEL_TYPES):
            acc = self.val_model_accs[model_idx].compute()
            metric_dict[f"val_acc_{model_name}"] = acc
            self.val_model_accs[model_idx].reset()

        # Explicitly compute and reset the main metrics too
        metric_dict["val_acc_final"] = self.val_acc.compute()
        metric_dict["val_f1_final"] = self.val_f1.compute()
        metric_dict["val_precision_final"] = self.val_precision.compute()
        metric_dict["val_recall_final"] = self.val_recall.compute()
        metric_dict["val_TN_rate_final"] = self.val_TN_rate.compute()  # Human sample classification accuracy
        
        # Compute model type accuracy final (multiclass accuracy for model type prediction)
        metric_dict["val_model_type_accuracy_final"] = self.val_model_type_acc.compute()
        
        # Reset main metrics
        self.val_acc.reset()
        self.val_f1.reset()
        self.val_precision.reset()
        self.val_recall.reset()
        self.val_TN_rate.reset()
        self.val_model_type_acc.reset()  # Reset the model type accuracy metric

        # Add val_loss_final to metric_dict for logging purposes
        # This is redundant with the step-level logging but provides a record in metric_dict
        metric_dict["val_loss_final_epoch"] = self.val_loss_metric.compute()
        
        # Reset loss metric
        self.val_loss_metric.reset()

        # Log all metrics, ensuring they're treated as epoch-level metrics
        self.log_dict(metric_dict, sync_dist=True, on_epoch=True)

        # Log incorrect predictions to wandb
        self._log_incorrect_predictions()
        
        # Reset for next epoch
        self.incorrect_predictions = []

    def _log_incorrect_predictions(self):
        """Log a random sample of incorrect predictions to wandb as a table."""
        if len(self.incorrect_predictions) > 0:
            # Only log from rank 0 to avoid duplicate entries
            if self.trainer.is_global_zero:
                # Create a wandb table
                import wandb
                columns = ["Filename", "Actual", "Predicted", "Model Type"]
                incorrect_table = wandb.Table(columns=columns)
                
                # Randomly sample up to N incorrect predictions if we have more
                import random
                sample_size = min(50, len(self.incorrect_predictions))
                samples = random.sample(self.incorrect_predictions, sample_size)
                
                # Add each incorrect prediction to the table
                for pred in samples:
                    incorrect_table.add_data(
                        pred['filename'],
                        pred['actual'],
                        pred['predicted'],
                        pred['model_type']
                    )
                
                # Log the table to wandb
                self.logger.experiment.log({"incorrect_predictions": incorrect_table})
                
                # Also log to console for visibility
                logger.info(f"Validation: Logged {sample_size} incorrect predictions to wandb")
                for i, pred in enumerate(samples):
                    logger.info(f"  {i+1}. {pred['filename']} - Actual: {pred['actual']}, Predicted: {pred['predicted']}, Type: {pred['model_type']}")

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr)
        logger.info(f"NOTE WARMUP DISABLED")
        # Comment out the warmup scheduler and replace with constant LR
        # scheduler = torch.optim.lr_scheduler.LambdaLR(
        #     optimizer, lr_lambda=lambda epoch: min(1.0, (epoch + 1) / 5)
        # )
        # Return just the optimizer without a scheduler
        # return [optimizer], [scheduler]
        
        # For fine-tuning, use constant learning rate
        return optimizer
