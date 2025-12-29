"""
Correlation metrics for SemEval-2026 Task 2 evaluation.
Properly groups predictions by user_id for r_within computation.
"""

import torch
import numpy as np
from scipy.stats import pearsonr
from collections import defaultdict
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class CorrelationMetrics:
    """
    Computes r_within and r_between for valence and arousal.
    
    CRITICAL: Must group by actual user_id strings, not indices.
    """
    
    def __init__(self, min_texts_per_user: int = 2):
        self.min_texts_per_user = min_texts_per_user
        self.reset()
    
    def reset(self):
        """Clear all accumulated predictions."""
        self.user_preds_v: Dict[str, List[float]] = defaultdict(list)
        self.user_targets_v: Dict[str, List[float]] = defaultdict(list)
        self.user_preds_a: Dict[str, List[float]] = defaultdict(list)
        self.user_targets_a: Dict[str, List[float]] = defaultdict(list)
    
    def update(
        self,
        valence_pred: torch.Tensor,
        arousal_pred: torch.Tensor,
        valence_target: torch.Tensor,
        arousal_target: torch.Tensor,
        user_ids: List[str]
    ):
        """
        Accumulate predictions grouped by user_id.
        
        Args:
            valence_pred: (batch_size,) predicted valence
            arousal_pred: (batch_size,) predicted arousal
            valence_target: (batch_size,) target valence
            arousal_target: (batch_size,) target arousal
            user_ids: List of user_id strings (NOT indices!)
        """
        # Convert tensors to numpy
        v_pred = valence_pred.detach().cpu().numpy()
        a_pred = arousal_pred.detach().cpu().numpy()
        v_target = valence_target.detach().cpu().numpy()
        a_target = arousal_target.detach().cpu().numpy()
        
        # CRITICAL: Group by actual user_id string
        for i, user_id in enumerate(user_ids):
            # Ensure user_id is a string (not tensor or index)
            if isinstance(user_id, torch.Tensor):
                user_id = user_id.item() if user_id.numel() == 1 else str(user_id.tolist())
            user_id = str(user_id)  # Force string conversion
            
            # Skip NaN targets
            if not np.isnan(v_target[i]):
                self.user_preds_v[user_id].append(float(v_pred[i]))
                self.user_targets_v[user_id].append(float(v_target[i]))
            
            if not np.isnan(a_target[i]):
                self.user_preds_a[user_id].append(float(a_pred[i]))
                self.user_targets_a[user_id].append(float(a_target[i]))
    
    def compute(self) -> Dict[str, float]:
        """
        Compute all correlation metrics.
        
        Returns dict with:
            - r_within_v, r_within_a: within-user correlation
            - r_between_v, r_between_a: between-user correlation
            - r_composite_v, r_composite_a: 0.5 * within + 0.5 * between
            - r_composite_avg: average of valence and arousal composite
            - n_valid_users_v, n_valid_users_a: number of users used for r_within
        """
        # DEBUG: Log unique users
        logger.info(f"DEBUG: unique users in val (valence): {len(self.user_preds_v)}")
        logger.info(f"DEBUG: unique users in val (arousal): {len(self.user_preds_a)}")
        
        # Sample of user text counts
        sample_counts_v = [(uid, len(preds)) for uid, preds in list(self.user_preds_v.items())[:10]]
        logger.info(f"DEBUG: sample user text counts (valence): {sample_counts_v}")
        
        # Compute valence metrics
        r_within_v, n_valid_v, excluded_v = self._compute_r_within(
            self.user_preds_v, self.user_targets_v, "valence"
        )
        r_between_v = self._compute_r_between(
            self.user_preds_v, self.user_targets_v, "valence"
        )
        
        # Compute arousal metrics
        r_within_a, n_valid_a, excluded_a = self._compute_r_within(
            self.user_preds_a, self.user_targets_a, "arousal"
        )
        r_between_a = self._compute_r_between(
            self.user_preds_a, self.user_targets_a, "arousal"
        )
        
        # Composite scores
        r_composite_v = 0.5 * r_within_v + 0.5 * r_between_v
        r_composite_a = 0.5 * r_within_a + 0.5 * r_between_a
        r_composite_avg = 0.5 * r_composite_v + 0.5 * r_composite_a
        
        return {
            'r_within_v': r_within_v,
            'r_within_a': r_within_a,
            'r_between_v': r_between_v,
            'r_between_a': r_between_a,
            'r_composite_v': r_composite_v,
            'r_composite_a': r_composite_a,
            'r_composite_avg': r_composite_avg,
            'n_valid_users_v': n_valid_v,
            'n_valid_users_a': n_valid_a,
        }
    
    def _compute_r_within(
        self,
        user_preds: Dict[str, List[float]],
        user_targets: Dict[str, List[float]],
        dimension: str
    ) -> Tuple[float, int, int]:
        """
        Compute within-user correlation (average per-user Pearson r).
        
        Only includes users with:
            - >= min_texts_per_user texts
            - non-zero variance in both predictions and targets
        
        Returns:
            r_within: mean correlation across valid users
            n_valid: number of valid users
            n_excluded: number of excluded users
        """
        user_correlations = []
        excluded_insufficient_texts = 0
        excluded_zero_variance = 0
        
        total_users = len(user_preds)
        
        for user_id in user_preds:
            preds = np.array(user_preds[user_id])
            targets = np.array(user_targets[user_id])
            
            # Check minimum texts
            if len(preds) < self.min_texts_per_user:
                excluded_insufficient_texts += 1
                continue
            
            # Check variance
            pred_var = np.var(preds)
            target_var = np.var(targets)
            
            if pred_var < 1e-8 or target_var < 1e-8:
                excluded_zero_variance += 1
                continue
            
            # Compute correlation
            try:
                r, _ = pearsonr(preds, targets)
                if not np.isnan(r):
                    user_correlations.append(r)
            except Exception as e:
                logger.warning(f"Correlation failed for user {user_id}: {e}")
                continue
        
        n_valid = len(user_correlations)
        n_excluded = excluded_insufficient_texts + excluded_zero_variance
        
        logger.info(f"\n{dimension.upper()} user filtering:")
        logger.info(f"  Total users: {total_users}")
        logger.info(f"  Excluded (insufficient texts < {self.min_texts_per_user}): {excluded_insufficient_texts}")
        logger.info(f"  Excluded (zero variance): {excluded_zero_variance}")
        logger.info(f"  Valid users for r_within: {n_valid}")
        
        if n_valid == 0:
            logger.warning(f"NO VALID USERS for r_within_{dimension}")
            return 0.0, 0, n_excluded
        
        r_within = np.mean(user_correlations)
        logger.info(f"  r_within_{dimension}: {r_within:.4f}")
        
        return r_within, n_valid, n_excluded
    
    def _compute_r_between(
        self,
        user_preds: Dict[str, List[float]],
        user_targets: Dict[str, List[float]],
        dimension: str
    ) -> float:
        """
        Compute between-user correlation (correlation of user means).
        """
        user_pred_means = []
        user_target_means = []
        
        for user_id in user_preds:
            preds = user_preds[user_id]
            targets = user_targets[user_id]
            
            if len(preds) > 0:
                user_pred_means.append(np.mean(preds))
                user_target_means.append(np.mean(targets))
        
        if len(user_pred_means) < 2:
            logger.warning(f"Not enough users for r_between_{dimension}")
            return 0.0
        
        pred_var = np.var(user_pred_means)
        target_var = np.var(user_target_means)
        
        if pred_var < 1e-8 or target_var < 1e-8:
            logger.warning(f"Zero variance in user means for r_between_{dimension}")
            return 0.0
        
        try:
            r, _ = pearsonr(user_pred_means, user_target_means)
            if np.isnan(r):
                return 0.0
            return r
        except Exception as e:
            logger.warning(f"r_between_{dimension} failed: {e}")
            return 0.0