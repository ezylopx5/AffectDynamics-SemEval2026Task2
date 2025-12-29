import pandas as pd
import numpy as np
from typing import Tuple, Set
import logging

logger = logging.getLogger(__name__)


def create_temporal_user_split(
    df: pd.DataFrame,
    val_ratio: float = 0.25,
    min_texts_for_split: int = 10,
    min_val_texts: int = 2
) -> Tuple[pd.DataFrame, pd.DataFrame, Set[str]]:
    """
    Create a temporal per-user train/val split.
    
    For each user with >= min_texts_for_split texts:
        - Last val_ratio% of their texts (by timestamp) → validation
        - Rest → training
    
    Users with < min_texts_for_split texts stay entirely in training.
    
    Args:
        df: DataFrame with columns ['user_id', 'timestamp', ...]
        val_ratio: Fraction of each user's texts to hold out for validation
        min_texts_for_split: Minimum texts a user needs to be split
        min_val_texts: Minimum validation texts per user (for r_within to be valid)
    
    Returns:
        train_df, val_df, valid_val_users (users with >= min_val_texts in val)
    """
    if 'timestamp' not in df.columns:
        raise ValueError("DataFrame must have 'timestamp' column for temporal split")
    
    # Ensure timestamp is datetime
    df = df.copy()
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    train_rows = []
    val_rows = []
    valid_val_users = set()
    
    user_stats = []
    
    for user_id, user_df in df.groupby('user_id'):
        user_df = user_df.sort_values('timestamp').reset_index(drop=True)
        n_texts = len(user_df)
        
        if n_texts < min_texts_for_split:
            # Keep entirely in training
            train_rows.append(user_df)
            user_stats.append({
                'user_id': user_id,
                'total': n_texts,
                'train': n_texts,
                'val': 0,
                'split': 'train_only'
            })
        else:
            # Temporal split: last val_ratio% → validation
            n_val = max(min_val_texts, int(n_texts * val_ratio))
            n_train = n_texts - n_val
            
            train_df_user = user_df.iloc[:n_train]
            val_df_user = user_df.iloc[n_train:]
            
            train_rows.append(train_df_user)
            val_rows.append(val_df_user)
            
            # Check if this user is valid for r_within computation
            val_valence_var = val_df_user['valence'].var()
            val_arousal_var = val_df_user['arousal'].var()
            
            if len(val_df_user) >= min_val_texts:
                if val_valence_var > 1e-6 or val_arousal_var > 1e-6:
                    valid_val_users.add(user_id)
            
            user_stats.append({
                'user_id': user_id,
                'total': n_texts,
                'train': n_train,
                'val': len(val_df_user),
                'val_var_v': val_valence_var,
                'val_var_a': val_arousal_var,
                'split': 'temporal',
                'valid_for_r_within': user_id in valid_val_users
            })
    
    train_df = pd.concat(train_rows, ignore_index=True) if train_rows else pd.DataFrame()
    val_df = pd.concat(val_rows, ignore_index=True) if val_rows else pd.DataFrame()
    
    # Log split statistics
    stats_df = pd.DataFrame(user_stats)
    n_split_users = len(stats_df[stats_df['split'] == 'temporal'])
    n_train_only = len(stats_df[stats_df['split'] == 'train_only'])
    
    logger.info(f"\n{'='*60}")
    logger.info(f"TEMPORAL PER-USER SPLIT STATISTICS")
    logger.info(f"{'='*60}")
    logger.info(f"Total users: {len(stats_df)}")
    logger.info(f"  - Split (temporal): {n_split_users}")
    logger.info(f"  - Train only (<{min_texts_for_split} texts): {n_train_only}")
    logger.info(f"")
    logger.info(f"Training set: {len(train_df)} texts")
    logger.info(f"Validation set: {len(val_df)} texts from {n_split_users} users")
    logger.info(f"")
    logger.info(f"Valid users for r_within: {len(valid_val_users)}")
    logger.info(f"  (>= {min_val_texts} val texts AND non-zero gold variance)")
    
    if len(valid_val_users) < 20:
        logger.warning(f"⚠️ WARNING: Only {len(valid_val_users)} valid users for r_within!")
        logger.warning(f"   r_within metric will be noisy. Need >= 20 for stability.")
    
    # Show per-user val distribution
    val_counts = stats_df[stats_df['val'] > 0]['val']
    if len(val_counts) > 0:
        logger.info(f"")
        logger.info(f"Val texts per user distribution:")
        logger.info(f"  min: {val_counts.min()}, max: {val_counts.max()}, "
                   f"mean: {val_counts.mean():.1f}, median: {val_counts.median():.1f}")
    
    logger.info(f"{'='*60}\n")
    
    return train_df, val_df, valid_val_users


def validate_split_for_r_within(
    val_df: pd.DataFrame,
    min_texts_per_user: int = 2,
    min_valid_users: int = 20
) -> dict:
    """
    Validate that a validation split can produce meaningful r_within metrics.
    
    Returns a dict with validation results and warnings.
    """
    results = {
        'is_valid': True,
        'warnings': [],
        'user_stats': {}
    }
    
    user_counts = val_df.groupby('user_id').size()
    users_with_enough = (user_counts >= min_texts_per_user).sum()
    
    results['user_stats']['total_users'] = len(user_counts)
    results['user_stats']['users_with_enough_texts'] = users_with_enough
    
    if users_with_enough < min_valid_users:
        results['is_valid'] = False
        results['warnings'].append(
            f"Only {users_with_enough} users have >= {min_texts_per_user} val texts. "
            f"Need >= {min_valid_users} for stable r_within."
        )
    
    # Check variance per user
    valid_for_valence = 0
    valid_for_arousal = 0
    
    for user_id, user_df in val_df.groupby('user_id'):
        if len(user_df) >= min_texts_per_user:
            if user_df['valence'].var() > 1e-6:
                valid_for_valence += 1
            if user_df['arousal'].var() > 1e-6:
                valid_for_arousal += 1
    
    results['user_stats']['valid_for_valence'] = valid_for_valence
    results['user_stats']['valid_for_arousal'] = valid_for_arousal
    
    if valid_for_valence < min_valid_users:
        results['warnings'].append(
            f"Only {valid_for_valence} users have non-zero valence variance in val set."
        )
    
    if valid_for_arousal < min_valid_users:
        results['warnings'].append(
            f"Only {valid_for_arousal} users have non-zero arousal variance in val set."
        )
    
    return results