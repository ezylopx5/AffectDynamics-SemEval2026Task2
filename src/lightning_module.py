import lightning as L
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import OneCycleLR
from typing import Dict, Any

class EcologicalAffectLightningModule(L.LightningModule):
    # Default phase configurations (can be customized)
    # This dictionary defines different training phases and their respective epochs.
    # main.py expects this to be present on the class to calculate total_epochs.
    phase_configs: Dict[str, Dict[str, int]] = {
        "phase1_subtask1_only": {"epochs": 10}, # Example: 10 epochs for this phase
        # You can add more phases here if your training strategy evolves
        # "phase2_subtask2": {"epochs": 5},
    }

    def __init__(
        self,
        model: nn.Module,
        learning_rate: float,
        num_training_steps: int,
        train_all_valence_values: torch.Tensor,
        train_all_arousal_values: torch.Tensor,
        **kwargs: Any, # Allows for additional keyword arguments if needed
    ):
        super().__init__()
        self.model = model
        self.learning_rate = learning_rate
        self.num_training_steps = num_training_steps
        self.train_all_valence_values = train_all_valence_values
        self.train_all_arousal_values = train_all_arousal_values
        
        # Save hyperparameters
        self.save_hyperparameters(ignore=['model', 'train_all_valence_values', 'train_all_arousal_values'])

        # Placeholder for metrics
        # You'll likely want to define and use specific metrics here
        # self.train_valence_pearson = PearsonCorrCoef()
        # self.val_valence_pearson = PearsonCorrCoef()

    def training_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        # This is a placeholder for your actual training logic.
        # It should take a batch and return the loss.
        # The main.py uses a model for prediction, so let's assume a forward pass and loss calculation.
        
        # Example of how you might use your model
        # The exact input to model and output depend on EcologicalAffectPredictor
        valence_preds, arousal_preds = self.model(
            input_ids=batch['input_ids'],
            attention_mask=batch['attention_mask'],
            is_words=batch['is_words'],
            collection_phase=batch['collection_phase'],
            user_id_batch=batch['user_id'],
            text_lengths=batch['text_lengths'],
            timestamps=batch['timestamps'],
            sequence_position=batch['sequence_position']
        )

        # Assuming your batch contains 'valence' and 'arousal' targets
        target_valence = batch['valence']
        target_arousal = batch['arousal']

        # Mask out NaN values from targets for loss calculation
        valid_mask = ~torch.isnan(target_valence) & ~torch.isnan(target_arousal)
        
        if valid_mask.sum() == 0:
            # No valid targets in this batch, return a dummy loss to prevent errors
            loss = torch.tensor(0.0, device=self.device, requires_grad=True)
            self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)
            return loss

        # Calculate loss only for valid targets
        valence_loss = F.mse_loss(valence_preds[valid_mask], target_valence[valid_mask])
        arousal_loss = F.mse_loss(arousal_preds[valid_mask], target_arousal[valid_mask])
        
        loss = valence_loss + arousal_loss # Combined loss
        
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)
        # Log other metrics if defined, e.g., self.train_valence_pearson(valence_preds, target_valence)
        return loss

    def validation_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> Dict[str, torch.Tensor]:
        # This is a placeholder for your actual validation logic.
        valence_preds, arousal_preds = self.model(
            input_ids=batch['input_ids'],
            attention_mask=batch['attention_mask'],
            is_words=batch['is_words'],
            collection_phase=batch['collection_phase'],
            user_id_batch=batch['user_id'],
            text_lengths=batch['text_lengths'],
            timestamps=batch['timestamps'],
            sequence_position=batch['sequence_position']
        )
        
        target_valence = batch['valence']
        target_arousal = batch['arousal']

        # Mask out NaN values for metrics
        valid_mask = ~torch.isnan(target_valence) & ~torch.isnan(target_arousal)

        if valid_mask.sum() > 0:
            valence_preds_clean = valence_preds[valid_mask]
            arousal_preds_clean = arousal_preds[valid_mask]
            target_valence_clean = target_valence[valid_mask]
            target_arousal_clean = target_arousal[valid_mask]

            # Calculate validation loss for valid targets
            valence_loss = F.mse_loss(valence_preds_clean, target_valence_clean)
            arousal_loss = F.mse_loss(arousal_preds_clean, target_arousal_clean)
            val_loss = valence_loss + arousal_loss
            self.log("val_loss", val_loss, on_step=False, on_epoch=True, prog_bar=True, logger=True)

            # Calculate Pearson correlation for valence and arousal
            # Ensure there's enough data points for correlation
            if len(valence_preds_clean) > 1 and torch.std(valence_preds_clean) > 0 and torch.std(target_valence_clean) > 0:
                val_valence_corr = torch.corrcoef(torch.stack([valence_preds_clean, target_valence_clean]))[0, 1]
                self.log("val_valence_corr", val_valence_corr, on_step=False, on_epoch=True, prog_bar=True, logger=True)
            else:
                val_valence_corr = torch.tensor(0.0, device=self.device) # Log 0 if cannot calculate

            if len(arousal_preds_clean) > 1 and torch.std(arousal_preds_clean) > 0 and torch.std(target_arousal_clean) > 0:
                val_arousal_corr = torch.corrcoef(torch.stack([arousal_preds_clean, target_arousal_clean]))[0, 1]
                self.log("val_arousal_corr", val_arousal_corr, on_step=False, on_epoch=True, prog_bar=True, logger=True)
            else:
                val_arousal_corr = torch.tensor(0.0, device=self.device) # Log 0 if cannot calculate

            # A combined metric for monitoring, if applicable (e.g., average Pearson correlation)
            val_avg_combined_corr = (val_valence_corr + val_arousal_corr) / 2
            self.log("val_avg_combined_corr", val_avg_combined_corr, on_step=False, on_epoch=True, prog_bar=True, logger=True)

        return {"valence_preds": valence_preds, "arousal_preds": arousal_preds, 
                "target_valence": target_valence, "target_arousal": target_arousal}

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.learning_rate)
        # You might want a learning rate scheduler, for example OneCycleLR
        scheduler = OneCycleLR(
            optimizer,
            max_lr=self.learning_rate,
            total_steps=self.num_training_steps,
            pct_start=0.1, # 10% of total steps for warm-up
            anneal_strategy='linear',
            cycle_momentum=False,
            div_factor=25,
            final_div_factor=1000
        )
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'interval': 'step',  # 'step' or 'epoch'
                'frequency': 1,
            }
        }