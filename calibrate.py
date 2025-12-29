"""
Post-hoc affine calibration for affect predictions.

Fits a simple linear transform: y_calibrated = a * y_pred + b
Minimizes MSE on validation set while preserving correlation.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import pearsonr
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def fit_affine_calibration(y_pred: np.ndarray, y_true: np.ndarray) -> tuple:
    """
    Fit affine transform: y_calibrated = a * y_pred + b
    
    Uses closed-form solution for least squares.
    
    Returns:
        (a, b): scale and offset parameters
    """
    # Closed-form solution for y = a*x + b minimizing MSE
    # a = cov(x, y) / var(x)
    # b = mean(y) - a * mean(x)
    
    pred_mean = np.mean(y_pred)
    true_mean = np.mean(y_true)
    pred_var = np.var(y_pred)
    
    if pred_var < 1e-8:
        logger.warning("Near-zero variance in predictions, using identity transform")
        return 1.0, 0.0
    
    cov = np.mean((y_pred - pred_mean) * (y_true - true_mean))
    a = cov / pred_var
    b = true_mean - a * pred_mean
    
    return float(a), float(b)


def apply_affine_calibration(y_pred: np.ndarray, a: float, b: float) -> np.ndarray:
    """Apply affine transform: y_calibrated = a * y_pred + b"""
    return a * y_pred + b


def calibrate_predictions(
    val_preds_v: np.ndarray,
    val_preds_a: np.ndarray,
    val_true_v: np.ndarray,
    val_true_a: np.ndarray,
    test_preds_v: np.ndarray,
    test_preds_a: np.ndarray,
) -> dict:
    """
    Fit calibration on validation set, apply to test predictions.
    
    Returns:
        dict with calibrated predictions and fitted parameters
    """
    # Fit on validation
    a_v, b_v = fit_affine_calibration(val_preds_v, val_true_v)
    a_a, b_a = fit_affine_calibration(val_preds_a, val_true_a)
    
    logger.info(f"Valence calibration: y = {a_v:.4f} * x + {b_v:.4f}")
    logger.info(f"Arousal calibration: y = {a_a:.4f} * x + {b_a:.4f}")
    
    # Validate on val set
    val_calibrated_v = apply_affine_calibration(val_preds_v, a_v, b_v)
    val_calibrated_a = apply_affine_calibration(val_preds_a, a_a, b_a)
    
    # Check correlation is preserved (should be identical)
    r_before_v, _ = pearsonr(val_preds_v, val_true_v)
    r_after_v, _ = pearsonr(val_calibrated_v, val_true_v)
    r_before_a, _ = pearsonr(val_preds_a, val_true_a)
    r_after_a, _ = pearsonr(val_calibrated_a, val_true_a)
    
    logger.info(f"Valence r: {r_before_v:.4f} -> {r_after_v:.4f} (should be same)")
    logger.info(f"Arousal r: {r_before_a:.4f} -> {r_after_a:.4f} (should be same)")
    
    # Check MSE improvement
    mse_before_v = np.mean((val_preds_v - val_true_v) ** 2)
    mse_after_v = np.mean((val_calibrated_v - val_true_v) ** 2)
    mse_before_a = np.mean((val_preds_a - val_true_a) ** 2)
    mse_after_a = np.mean((val_calibrated_a - val_true_a) ** 2)
    
    logger.info(f"Valence MSE: {mse_before_v:.4f} -> {mse_after_v:.4f}")
    logger.info(f"Arousal MSE: {mse_before_a:.4f} -> {mse_after_a:.4f}")
    
    # Apply to test
    test_calibrated_v = apply_affine_calibration(test_preds_v, a_v, b_v)
    test_calibrated_a = apply_affine_calibration(test_preds_a, a_a, b_a)
    
    return {
        'test_valence': test_calibrated_v,
        'test_arousal': test_calibrated_a,
        'val_valence': val_calibrated_v,
        'val_arousal': val_calibrated_a,
        'params': {
            'valence': {'a': a_v, 'b': b_v},
            'arousal': {'a': a_a, 'b': b_a}
        }
    }


if __name__ == "__main__":
    # Example usage with dummy data
    np.random.seed(42)
    
    # Simulated validation predictions (your model outputs)
    val_preds_v = np.random.randn(500) * 0.5  # Low variance (like your model)
    val_preds_a = np.random.randn(500) * 0.4
    
    # Simulated ground truth (higher variance)
    val_true_v = val_preds_v * 1.8 + 0.3 + np.random.randn(500) * 0.2
    val_true_a = val_preds_a * 1.6 + 0.1 + np.random.randn(500) * 0.2
    
    # Simulated test predictions
    test_preds_v = np.random.randn(200) * 0.5
    test_preds_a = np.random.randn(200) * 0.4
    
    results = calibrate_predictions(
        val_preds_v, val_preds_a,
        val_true_v, val_true_a,
        test_preds_v, test_preds_a
    )
    
    print(f"\nCalibration parameters:")
    print(f"  Valence: a={results['params']['valence']['a']:.4f}, b={results['params']['valence']['b']:.4f}")
    print(f"  Arousal: a={results['params']['arousal']['a']:.4f}, b={results['params']['arousal']['b']:.4f}")