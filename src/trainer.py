"""
Fixed Standalone Trainer for Ecological Affect Prediction
WARNING: Use PyTorch Lightning (src/lightning_module.py) instead!
This is only for debugging/prototyping.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from scipy.stats import pearsonr
from typing import Dict, List
import logging
from tqdm import tqdm
import json
import os
from collections import defaultdict

logger = logging.getLogger(__name__)


class OrdinalRegressionLoss(nn.Module):
    """
    Ordinal BCE loss (Cumulative Link Model)
    Your actual implementation uses this, not MSE+correlation!
    """
    
    def __init__(self, num_classes=5, label_smoothing=0.05):
        super().__init__()
        self.num_classes = num_classes
        self.label_smoothing = label_smoothing
        self.bce = nn.BCEWithLogitsLoss()
    
    def forward(self, logits, targets, mask=None):
        """
        Args:
            logits: (batch, seq_len, num_classes-1) cumulative logits
            targets: (batch, seq_len) ordinal labels [0, num_classes-1]
            mask: (batch, seq_len) boolean mask
        """
        if mask is None:
            mask = ~torch.isnan(targets)
        
        # Filter valid positions
        logits_valid = logits[mask]  # (N, num_classes-1)
        targets_valid = targets[mask].long()  # (N,)
        
        if len(targets_valid) == 0:
            return torch.tensor(0.0, device=logits.device)
        
        # Create cumulative binary targets
        # For ordinal label k, targets are: [1,1,...,1,0,0,...,0]
        #                                     ^---- k ones ----^
        batch_size = len(targets_valid)
        cumulative_targets = torch.zeros(batch_size, self.num_classes - 1, device=logits.device)
        
        for i in range(batch_size):
            k = targets_valid[i].item()
            if k > 0:
                cumulative_targets[i, :k] = 1.0
        
        # Label smoothing
        if self.label_smoothing > 0:
            cumulative_targets = cumulative_targets * (1 - self.label_smoothing) + 0.5 * self.label_smoothing
        
        # BCE loss
        loss = self.bce(logits_valid, cumulative_targets)
        return loss


class EvaluationMetrics:
    """Evaluation metrics for SemEval-2026 Task 2"""
    
    @staticmethod
    def compute_between_user_correlation(predictions: Dict[str, List[float]], 
                                       targets: Dict[str, List[float]]) -> float:
        """Compute between-user correlation (user means)"""
        user_pred_means = []
        user_target_means = []
        
        for user_id in predictions.keys():
            if user_id in targets and len(predictions[user_id]) > 0:
                user_pred_means.append(np.mean(predictions[user_id]))
                user_target_means.append(np.mean(targets[user_id]))
        
        if len(user_pred_means) > 1:
            try:
                corr, _ = pearsonr(user_pred_means, user_target_means)
                return corr if not np.isnan(corr) else 0.0
            except:
                return 0.0
        return 0.0
    
    @staticmethod
    def compute_within_user_correlation(predictions: Dict[str, List[float]], 
                                      targets: Dict[str, List[float]]) -> float:
        """Compute within-user correlation (average per user)"""
        user_correlations = []
        
        for user_id in predictions.keys():
            if user_id in targets and len(predictions[user_id]) > 1:
                pred = np.array(predictions[user_id])
                target = np.array(targets[user_id])
                
                if pred.std() > 1e-6:  # Need variance
                    try:
                        corr, _ = pearsonr(pred, target)
                        if not np.isnan(corr):
                            user_correlations.append(corr)
                    except:
                        continue
        
        return np.mean(user_correlations) if user_correlations else 0.0


class StandaloneTrainer:
    """
    Standalone trainer (simplified version)
    
    WARNING: This is NOT what you're using in production!
    Your actual training uses:
      - src/lightning_module.py (multi-task, 4-phase curriculum)
      - src/temporal_affect_model.py (GRU-based architecture)
    
    This trainer is only for debugging/experimentation.
    """
    
    def __init__(
        self,
        model,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        learning_rate: float = 2e-5,
        weight_decay: float = 0.01
    ):
        self.model = model.to(device)
        self.device = device
        
        # Optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        # Loss functions
        self.valence_criterion = OrdinalRegressionLoss(num_classes=5)  # -2 to +2
        self.arousal_criterion = OrdinalRegressionLoss(num_classes=3)  # 0 to 2
        
        self.evaluator = EvaluationMetrics()
        
        self.training_history = {
            'train_loss': [],
            'val_correlations': []
        }
    
    def train_epoch(self, dataloader: DataLoader, epoch: int) -> float:
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        num_batches = 0
        
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}")
        
        for batch in pbar:
            # Move to device
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                    for k, v in batch.items()}
            
            # Update user mapping (if model has this method)
            if hasattr(self.model, 'encoder'):
                if hasattr(self.model.encoder, 'update_user_mapping'):
                    self.model.encoder.update_user_mapping(batch['user_id'])
            
            # Forward pass (Subtask 1 only for simplicity)
            outputs = self.model.forward_subtask1(batch)
            
            # Compute loss
            # Assuming outputs are ordinal logits, not final predictions
            mask = ~torch.isnan(batch['valence'])
            
            valence_loss = self.valence_criterion(
                outputs['valence_logits'] if 'valence_logits' in outputs else outputs['valence'],
                batch['valence'],
                mask
            )
            
            arousal_loss = self.arousal_criterion(
                outputs['arousal_logits'] if 'arousal_logits' in outputs else outputs['arousal'],
                batch['arousal'],
                mask
            )
            
            loss = valence_loss + arousal_loss
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        avg_loss = total_loss / num_batches
        self.training_history['train_loss'].append(avg_loss)
        
        return avg_loss
    
    def evaluate(self, dataloader: DataLoader) -> Dict[str, float]:
        """Evaluate model and compute correlation metrics"""
        self.model.eval()
        
        user_predictions = defaultdict(lambda: {'valence': [], 'arousal': []})
        user_targets = defaultdict(lambda: {'valence': [], 'arousal': []})
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Evaluating"):
                # Move to device
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                        for k, v in batch.items()}
                
                # Forward pass
                outputs = self.model.forward_subtask1(batch)
                
                # Get predictions (convert logits to expected values if needed)
                if 'valence_logits' in outputs:
                    # Ordinal regression: convert cumulative probs to expected value
                    valence_pred = self.logits_to_expected_value(outputs['valence_logits'], num_classes=5, offset=-2)
                    arousal_pred = self.logits_to_expected_value(outputs['arousal_logits'], num_classes=3, offset=0)
                else:
                    valence_pred = outputs['valence']
                    arousal_pred = outputs['arousal']
                
                # Collect by user
                batch_size = valence_pred.shape[0]
                for i in range(batch_size):
                    user_id = batch['user_id'][i]
                    mask = ~torch.isnan(batch['valence'][i])
                    
                    if mask.sum() == 0:
                        continue
                    
                    v_pred = valence_pred[i, mask].cpu().numpy()
                    a_pred = arousal_pred[i, mask].cpu().numpy()
                    v_target = batch['valence'][i, mask].cpu().numpy()
                    a_target = batch['arousal'][i, mask].cpu().numpy()
                    
                    user_predictions[user_id]['valence'].extend(v_pred)
                    user_predictions[user_id]['arousal'].extend(a_pred)
                    user_targets[user_id]['valence'].extend(v_target)
                    user_targets[user_id]['arousal'].extend(a_target)
        
        # Compute metrics
        metrics = {}
        
        for dimension in ['valence', 'arousal']:
            pred_dict = {uid: data[dimension] for uid, data in user_predictions.items()}
            target_dict = {uid: data[dimension] for uid, data in user_targets.items()}
            
            between = self.evaluator.compute_between_user_correlation(pred_dict, target_dict)
            within = self.evaluator.compute_within_user_correlation(pred_dict, target_dict)
            
            metrics[f'{dimension}_between'] = between
            metrics[f'{dimension}_within'] = within
        
        # Average
        metrics['avg_between'] = (metrics['valence_between'] + metrics['arousal_between']) / 2
        metrics['avg_within'] = (metrics['valence_within'] + metrics['arousal_within']) / 2
        metrics['avg_combined'] = (metrics['avg_between'] + metrics['avg_within']) / 2
        
        return metrics
    
    @staticmethod
    def logits_to_expected_value(logits, num_classes, offset=0):
        """
        Convert ordinal logits to expected value
        
        Args:
            logits: (batch, seq_len, num_classes-1) cumulative logits
            num_classes: Number of ordinal classes
            offset: Offset for class labels (e.g., -2 for valence)
        
        Returns:
            expected_values: (batch, seq_len)
        """
        # Cumulative probabilities
        cumulative_probs = torch.sigmoid(logits)  # (batch, seq_len, num_classes-1)
        
        # Pad with 0 and 1
        batch_size, seq_len = cumulative_probs.shape[:2]
        probs_with_bounds = torch.cat([
            torch.zeros(batch_size, seq_len, 1, device=logits.device),
            cumulative_probs,
            torch.ones(batch_size, seq_len, 1, device=logits.device)
        ], dim=-1)  # (batch, seq_len, num_classes+1)
        
        # Class probabilities: P(y=k) = F(k) - F(k-1)
        class_probs = probs_with_bounds[..., 1:] - probs_with_bounds[..., :-1]  # (batch, seq_len, num_classes)
        
        # Expected value: E[y] = sum(k * P(y=k))
        class_labels = torch.arange(num_classes, device=logits.device, dtype=torch.float) + offset
        expected = (class_probs * class_labels).sum(dim=-1)  # (batch, seq_len)
        
        return expected
    
    def train(
        self,
        train_dataloader: DataLoader,
        val_dataloader: DataLoader,
        num_epochs: int = 10,
        save_dir: str = "models",
        best_metric: str = "avg_combined"
    ) -> Dict[str, float]:
        """Full training loop"""
        
        os.makedirs(save_dir, exist_ok=True)
        best_score = -float('inf')
        
        for epoch in range(num_epochs):
            # Train
            train_loss = self.train_epoch(train_dataloader, epoch)
            
            # Evaluate
            val_metrics = self.evaluate(val_dataloader)
            self.training_history['val_correlations'].append(val_metrics)
            
            # Print
            print(f"\nEpoch {epoch+1}/{num_epochs}")
            print(f"Train Loss: {train_loss:.4f}")
            print(f"Valence:  Between={val_metrics['valence_between']:.3f}  Within={val_metrics['valence_within']:.3f}")
            print(f"Arousal:  Between={val_metrics['arousal_between']:.3f}  Within={val_metrics['arousal_within']:.3f}")
            print(f"Combined: {val_metrics['avg_combined']:.3f}")
            
            # Save best
            current_score = val_metrics[best_metric]
            if current_score > best_score:
                best_score = current_score
                checkpoint = {
                    'epoch': epoch + 1,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'metrics': val_metrics,
                    'best_score': best_score
                }
                
                save_path = os.path.join(save_dir, 'best_model.pt')
                torch.save(checkpoint, save_path)
                print(f"✓ Best model saved ({best_metric}={best_score:.3f})")
            
            # Save history
            with open(os.path.join(save_dir, 'training_history.json'), 'w') as f:
                json.dump(self.training_history, f, indent=2)
        
        return self.training_history['val_correlations'][-1]


# ============================================================================
# Example Usage (If You Really Need Standalone Trainer)
# ============================================================================

if __name__ == "__main__":
    print("="*80)
    print("WARNING: This is a SIMPLIFIED standalone trainer!")
    print("Your actual training uses:")
    print("  - src/lightning_module.py (multi-task, 4-phase)")
    print("  - main.py (recommended entry point)")
    print("="*80)
    
    # Example (would need proper data loading):
    # from src.temporal_affect_model import EcologicalAffectPredictor
    # from torch.utils.data import DataLoader
    # 
    # model = EcologicalAffectPredictor(...)
    # trainer = StandaloneTrainer(model)
    # 
    # trainer.train(
    #     train_dataloader=train_loader,
    #     val_dataloader=val_loader,
    #     num_epochs=10
    # )