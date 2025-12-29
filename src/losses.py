"""
Loss functions for correlation-first affect prediction.

Key insight from training:
- Correlation loss is scale-invariant
- Per-user centering removes mean signal
- Model learns minimal-amplitude fluctuations that correlate but don't explore amplitude

Solution: Add variance proximity incentive (not just floor) in Phase 1-2
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple
from collections import defaultdict


def check_variance_sanity(var_ratio: float, low: float = 0.4, high: float = 2.5) -> bool:
    """
    Check if variance ratio is within safe bounds.
    From reviewer: abort if val_var_ratio < 0.4 or val_var_ratio > 2.5
    """
    return low <= var_ratio <= high


class PerUserCorrelationLoss(nn.Module):
    """
    Per-user correlation loss with phase-specific weights.
    
    NEW IN THIS VERSION:
    - Variance proximity incentive (log-ratio to gold variance)
    - Only active in Phase 1-2 with small weight
    - Pulls variance toward gold, not just above floor
    
    Phase weight schedule:
        Phase 1: corr=1.0, mse=0.3, var=0.0, var_floor=0.02, var_proximity=0.03
        Phase 2: corr=0.6, mse=0.6, var=0.0, var_floor=0.01, var_proximity=0.02
        Phase 3: corr=0.4, mse=0.6, var=0.0, var_floor=0.01, var_proximity=0.0
        Phase 4: corr=0.5, mse=0.3, var=0.2, var_floor=0.0, var_proximity=0.0
    """
    
    # Phase-specific weight configurations
    PHASE_WEIGHTS = {
        1: {'corr': 1.0, 'mse': 0.3, 'var': 0.0, 'var_floor': 0.02, 'var_proximity': 0.03},
        2: {'corr': 0.6, 'mse': 0.6, 'var': 0.0, 'var_floor': 0.01, 'var_proximity': 0.02},
        3: {'corr': 0.4, 'mse': 0.6, 'var': 0.0, 'var_floor': 0.01, 'var_proximity': 0.0},
        4: {'corr': 0.5, 'mse': 0.3, 'var': 0.2, 'var_floor': 0.0, 'var_proximity': 0.0},
    }
    
    def __init__(
        self,
        mse_weight: float = 1.0,
        var_weight: float = 0.1,
        corr_weight: float = 0.1,
        target_var_ratio: float = 0.3,
        min_samples_per_user: int = 2,
    ):
        super().__init__()
        self.mse_weight = mse_weight
        self.var_weight = var_weight
        self.corr_weight = corr_weight
        self.target_var_ratio = target_var_ratio
        self.min_samples_per_user = min_samples_per_user
        self.mse_loss = nn.MSELoss()
    
    def forward(
        self, 
        predictions: torch.Tensor, 
        targets: torch.Tensor, 
        user_ids: List[str],
        phase: int = 1,
        gold_variance: float = 1.0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute per-user correlation loss with phase-specific weights.
        
        Args:
            predictions: (N,) predicted values
            targets: (N,) target values
            user_ids: List of N user ID strings
            phase: Training phase (1-4)
            gold_variance: Gold standard variance for this dimension
        
        Returns:
            loss: Scalar loss tensor
            details: Dict with diagnostic values
        """
        device = predictions.device
        weights = self.PHASE_WEIGHTS.get(phase, self.PHASE_WEIGHTS[1])
        
        # Group by user
        user_preds = defaultdict(list)
        user_targets = defaultdict(list)
        
        for i, uid in enumerate(user_ids):
            user_preds[uid].append(predictions[i])
            user_targets[uid].append(targets[i])
        
        # Compute per-user correlation proxy (negative squared diff of z-scores)
        corr_losses = []
        num_users_in_corr = 0
        
        for uid in user_preds:
            preds = torch.stack(user_preds[uid])
            tgts = torch.stack(user_targets[uid])
            
            if len(preds) < self.min_samples_per_user:
                continue
            
            # Check for variance
            pred_std = preds.std()
            tgt_std = tgts.std()
            
            if pred_std < 1e-6 or tgt_std < 1e-6:
                continue
            
            # Z-score normalization (deferred - compute but backprop through raw)
            pred_centered = preds - preds.mean()
            tgt_centered = tgts - tgts.mean()
            
            # Correlation proxy: negative mean squared diff of normalized values
            # This encourages correlation without explicit normalization in forward pass
            pred_z = pred_centered / (pred_std + 1e-8)
            tgt_z = tgt_centered / (tgt_std + 1e-8)
            
            # Negative correlation proxy (minimize this = maximize correlation)
            corr_proxy = ((pred_z - tgt_z) ** 2).mean()
            corr_losses.append(corr_proxy)
            num_users_in_corr += 1
        
        # Aggregate correlation loss
        if len(corr_losses) > 0:
            corr_loss = torch.stack(corr_losses).mean()
            corr_proxy_val = -corr_loss.item()  # Convert to positive correlation proxy
        else:
            corr_loss = torch.tensor(0.0, device=device)
            corr_proxy_val = 0.0
        
        # MSE loss (global)
        mse_loss = self.mse_loss(predictions, targets)
        
        # Variance ratio
        pred_var = predictions.var()
        target_var = targets.var()
        var_ratio = (pred_var / (target_var + 1e-8)).item()
        
        # Variance floor penalty (prevents collapse)
        var_floor_threshold = weights['var_floor']
        if var_ratio < var_floor_threshold and var_floor_threshold > 0:
            var_floor_penalty = (var_floor_threshold - var_ratio) ** 2
        else:
            var_floor_penalty = 0.0
        
        # NEW: Variance proximity incentive (pulls toward gold variance)
        # log(var_ratio) where var_ratio = pred_var / gold_var
        # Target: log(1.0) = 0, so we minimize |log(var_ratio)|
        var_proximity_weight = weights['var_proximity']
        if var_proximity_weight > 0:
            # Use gold_variance instead of target_var for stability
            var_ratio_to_gold = pred_var / (gold_variance + 1e-8)
            # Clamp to prevent extreme log values
            var_ratio_to_gold_clamped = torch.clamp(var_ratio_to_gold, min=0.01, max=100.0)
            var_proximity_loss = torch.abs(torch.log(var_ratio_to_gold_clamped))
        else:
            var_proximity_loss = torch.tensor(0.0, device=device)
        
        # Variance loss (for Phase 4)
        var_loss_weight = weights['var']
        if var_loss_weight > 0:
            var_loss = ((pred_var - target_var) ** 2) / (target_var + 1e-8)
        else:
            var_loss = torch.tensor(0.0, device=device)
        
        # Combine losses with phase-specific weights
        total_loss = (
            weights['corr'] * corr_loss +
            weights['mse'] * mse_loss +
            var_loss_weight * var_loss +
            0.1 * var_floor_penalty +  # Fixed weight for floor penalty
            var_proximity_weight * var_proximity_loss  # NEW: proximity incentive
        )
        
        # Diagnostic details
        details = {
            'corr_proxy': corr_proxy_val,
            'mse_loss': mse_loss.item(),
            'var_ratio': var_ratio,
            'var_floor_penalty': var_floor_penalty if isinstance(var_floor_penalty, float) else var_floor_penalty,
            'var_proximity_loss': var_proximity_loss.item() if isinstance(var_proximity_loss, torch.Tensor) else var_proximity_loss,
            'var_loss': var_loss.item() if isinstance(var_loss, torch.Tensor) else var_loss,
            'num_users_in_corr': num_users_in_corr,
            'pred_var': pred_var.item(),
            'gold_variance': gold_variance,
        }
        
        return total_loss, details


class VariancePreservingMSEPerUser(nn.Module):
    """
    MSE loss with per-user variance preservation term.
    
    This ensures the model doesn't collapse to predicting user means.
    """
    
    def __init__(self, var_weight: float = 0.1, min_samples: int = 2):
        super().__init__()
        self.var_weight = var_weight
        self.min_samples = min_samples
        self.mse_loss = nn.MSELoss()
    
    def forward(
        self, 
        predictions: torch.Tensor, 
        targets: torch.Tensor, 
        user_ids: List[str]
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute MSE with variance preservation.
        
        Args:
            predictions: (N,) predicted values
            targets: (N,) target values
            user_ids: List of N user ID strings
        
        Returns:
            loss: Scalar loss tensor
            details: Dict with diagnostic values
        """
        device = predictions.device
        
        # Global MSE
        mse_loss = self.mse_loss(predictions, targets)
        
        # Group by user for variance computation
        user_preds = defaultdict(list)
        user_targets = defaultdict(list)
        
        for i, uid in enumerate(user_ids):
            user_preds[uid].append(predictions[i])
            user_targets[uid].append(targets[i])
        
        # Per-user variance ratio
        var_ratios = []
        for uid in user_preds:
            preds = torch.stack(user_preds[uid])
            tgts = torch.stack(user_targets[uid])
            
            if len(preds) < self.min_samples:
                continue
            
            pred_var = preds.var()
            tgt_var = tgts.var()
            
            if tgt_var > 1e-6:
                var_ratios.append(pred_var / (tgt_var + 1e-8))
        
        # Variance preservation loss
        if len(var_ratios) > 0:
            mean_var_ratio = torch.stack(var_ratios).mean()
            # Penalize deviation from 1.0
            var_preservation_loss = (mean_var_ratio - 1.0) ** 2
        else:
            var_preservation_loss = torch.tensor(0.0, device=device)
            mean_var_ratio = torch.tensor(1.0, device=device)
        
        total_loss = mse_loss + self.var_weight * var_preservation_loss
        
        details = {
            'mse_loss': mse_loss.item(),
            'var_preservation_loss': var_preservation_loss.item(),
            'mean_var_ratio': mean_var_ratio.item(),
            'num_users': len(var_ratios),
        }
        
        return total_loss, details