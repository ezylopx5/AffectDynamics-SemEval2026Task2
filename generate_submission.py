"""
Generate submission files for SemEval-2026 Task 2

Downloads model from HuggingFace: https://huggingface.co/Haxxsh/AffectDynamics-SemEval2026Task2
Uses test data from: /Users/haxx_sh/Desktop/SemEval2026/Test/

Outputs (in correct submission format):
- pred_subtask1.csv: user_id, text_id, pred_valence, pred_arousal
- pred_subtask2a.csv: user_id, pred_state_change_valence, pred_state_change_arousal  
- pred_subtask2b.csv: user_id, pred_dispo_change_valence, pred_dispo_change_arousal
"""

import os
import torch
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader, Dataset
from transformers import RobertaTokenizer
from tqdm import tqdm
import zipfile
import logging
from huggingface_hub import hf_hub_download

# Import from main.py
from main import (
    CorrelationFirstAffectPredictor,
    AffectiveTextDataset,
    UserStatsManager,
    calculate_va_entropy,
    affect_collate_fn,
    create_temporal_user_split
)
from calibrate import fit_affine_calibration, apply_affine_calibration

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Constants
HF_REPO_ID = "Haxxsh/AffectDynamics-SemEval2026Task2"
CHECKPOINT_FILENAME = "best-epoch=14-val_r_composite_avg=0.6990.ckpt"
DATA_DIR = "data"
TEST_DIR = "Test"
OUTPUT_DIR = "submission"
MAX_LEN = 128
BATCH_SIZE = 32


def download_model_from_hf():
    """Download model checkpoint from Hugging Face Hub"""
    logger.info(f"Downloading model from {HF_REPO_ID}...")
    
    # Create checkpoints directory if it doesn't exist
    os.makedirs("checkpoints", exist_ok=True)
    local_path = os.path.join("checkpoints", CHECKPOINT_FILENAME)
    
    if os.path.exists(local_path):
        logger.info(f"✓ Model already exists at {local_path}")
        return local_path
    
    # Download from HuggingFace
    downloaded_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=CHECKPOINT_FILENAME,
        local_dir="checkpoints",
        local_dir_use_symlinks=False
    )
    
    logger.info(f"✓ Downloaded model to {downloaded_path}")
    return downloaded_path


def load_test_data(test_dir: str = TEST_DIR):
    """
    Load test data files.
    
    Expected test files:
    - test_subtask1.csv: text_id, user_id, text, timestamp, collection_phase, is_words
    - subtask2a_forecasting_user_marker.csv: with is_forecasting_user column
    - subtask2b_forecasting_user_marker.csv: with is_forecasting_user column
    """
    # Subtask 1 test data
    test_s1_path = os.path.join(test_dir, "test_subtask1.csv")
    if os.path.exists(test_s1_path):
        df_test_s1 = pd.read_csv(test_s1_path)
        df_test_s1['timestamp'] = pd.to_datetime(df_test_s1['timestamp'])
        logger.info(f"✓ Loaded test_subtask1.csv: {len(df_test_s1)} texts")
    else:
        raise FileNotFoundError(f"Test file not found: {test_s1_path}")
    
    # Load subtask 2a forecasting data
    test_s2a_path = os.path.join(test_dir, "subtask2a_forecasting_user_marker.csv")
    if os.path.exists(test_s2a_path):
        df_test_s2a = pd.read_csv(test_s2a_path)
        df_test_s2a['timestamp'] = pd.to_datetime(df_test_s2a['timestamp'])
        # Get users that need forecasting predictions
        forecasting_users_2a = df_test_s2a[df_test_s2a['is_forecasting_user'] == True]['user_id'].unique().tolist()
        logger.info(f"✓ Loaded subtask2a data: {len(forecasting_users_2a)} forecasting users")
    else:
        df_test_s2a = None
        forecasting_users_2a = df_test_s1['user_id'].unique().tolist()
        logger.warning(f"subtask2a forecasting file not found, using all users")
    
    # Load subtask 2b forecasting data  
    test_s2b_path = os.path.join(test_dir, "subtask2b_forecasting_user_marker.csv")
    if os.path.exists(test_s2b_path):
        df_test_s2b = pd.read_csv(test_s2b_path)
        df_test_s2b['timestamp'] = pd.to_datetime(df_test_s2b['timestamp'])
        # Get users that need forecasting predictions
        forecasting_users_2b = df_test_s2b[df_test_s2b['is_forecasting_user'] == True]['user_id'].unique().tolist()
        logger.info(f"✓ Loaded subtask2b data: {len(forecasting_users_2b)} forecasting users")
    else:
        df_test_s2b = None
        forecasting_users_2b = df_test_s1['user_id'].unique().tolist()
        logger.warning(f"subtask2b forecasting file not found, using all users")
    
    # Get unique users for stats manager
    test_users = df_test_s1['user_id'].unique().tolist()
    logger.info(f"✓ Found {len(test_users)} unique users in test data")
    
    return df_test_s1, df_test_s2a, df_test_s2b, test_users, forecasting_users_2a, forecasting_users_2b


class TestDataset(Dataset):
    """Dataset for test inference (no labels)"""
    
    def __init__(self, dataframe, tokenizer, max_len, user_stats_manager, max_user_idx=None):
        self.dataframe = dataframe
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.user_stats_manager = user_stats_manager
        self.max_user_idx = max_user_idx  # Maximum valid user index from training

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):
        row = self.dataframe.iloc[index]
        text = str(row['text'])
        user_id = row['user_id']

        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            return_token_type_ids=False,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )

        user_idx = self.user_stats_manager.get_user_idx(user_id)
        # Ensure user_idx is within valid range from training
        if user_idx is None or (self.max_user_idx is not None and user_idx > self.max_user_idx):
            user_idx = 0  # Fallback for unseen users

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'user_idx': torch.tensor(user_idx, dtype=torch.long),
            'text_id': row['text_id'],
            'user_id': str(user_id)
        }


def test_collate_fn(batch):
    """Custom collate for test data (no labels)"""
    return {
        'input_ids': torch.stack([item['input_ids'] for item in batch]),
        'attention_mask': torch.stack([item['attention_mask'] for item in batch]),
        'user_idx': torch.stack([item['user_idx'] for item in batch]),
        'text_id': [item['text_id'] for item in batch],
        'user_id': [item['user_id'] for item in batch],
    }


def predict_subtask1(model, dataloader, device):
    """
    Generate predictions for Subtask 1: Longitudinal Affect Assessment
    
    Returns: DataFrame with text_id, user_id, pred_valence, pred_arousal
    """
    model.eval()
    predictions = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Predicting Subtask 1"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            user_idx = batch['user_idx'].to(device)
            
            # Forward pass
            valence_pred, arousal_pred = model.forward_subtask1({
                'input_ids': input_ids,
                'attention_mask': attention_mask,
                'user_idx': user_idx
            })
            
            valence_pred = valence_pred.view(-1)
            arousal_pred = arousal_pred.view(-1)
            
            # Collect predictions
            for i in range(len(batch['text_id'])):
                predictions.append({
                    'user_id': batch['user_id'][i],
                    'text_id': batch['text_id'][i],
                    'pred_valence': valence_pred[i].item(),
                    'pred_arousal': arousal_pred[i].item()
                })
    
    df_pred = pd.DataFrame(predictions)
    return df_pred


def predict_on_validation(model, val_loader, device):
    """Get predictions on validation set for calibration fitting"""
    model.eval()
    all_preds_v = []
    all_preds_a = []
    all_targets_v = []
    all_targets_a = []
    
    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Validation predictions for calibration"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            user_idx = batch['user_idx'].to(device)
            
            valence_pred, arousal_pred = model.forward_subtask1({
                'input_ids': input_ids,
                'attention_mask': attention_mask,
                'user_idx': user_idx
            })
            
            all_preds_v.extend(valence_pred.view(-1).cpu().numpy())
            all_preds_a.extend(arousal_pred.view(-1).cpu().numpy())
            all_targets_v.extend(batch['valence'].numpy())
            all_targets_a.extend(batch['arousal'].numpy())
    
    return (
        np.array(all_preds_v),
        np.array(all_preds_a),
        np.array(all_targets_v),
        np.array(all_targets_a)
    )


def predict_subtask2a(model, df_test, tokenizer, max_len, user_stats_manager, device, calib_params, forecasting_users=None, max_user_idx=None):
    """
    Generate predictions for Subtask 2A: State Change Forecasting
    
    Predicts the state change from the LAST text to the NEXT (unseen) text.
    
    Returns: DataFrame with user_id, pred_state_change_valence, pred_state_change_arousal
    """
    model.eval()
    predictions = []
    
    # Sort by user and timestamp to get the last text per user
    df_sorted = df_test.sort_values(['user_id', 'timestamp']).reset_index(drop=True)
    
    # Use provided forecasting users or all users
    users_to_predict = forecasting_users if forecasting_users else df_sorted['user_id'].unique().tolist()
    
    with torch.no_grad():
        for user_id in tqdm(users_to_predict, desc="Predicting Subtask 2A"):
            user_texts = df_sorted[df_sorted['user_id'] == user_id]
            
            if len(user_texts) < 2:
                # Not enough history - predict zero change
                predictions.append({
                    'user_id': user_id,
                    'pred_state_change_valence': 0.0,
                    'pred_state_change_arousal': 0.0
                })
                continue
            
            # Get last two texts for this user
            last_text = user_texts.iloc[-1]['text']
            prev_text = user_texts.iloc[-2]['text']
            
            # Encode both texts
            prev_enc = tokenizer.encode_plus(
                str(prev_text), add_special_tokens=True, max_length=max_len,
                padding='max_length', truncation=True, return_tensors='pt'
            )
            curr_enc = tokenizer.encode_plus(
                str(last_text), add_special_tokens=True, max_length=max_len,
                padding='max_length', truncation=True, return_tensors='pt'
            )
            
            user_idx = user_stats_manager.get_user_idx(user_id) or 0
            # Clamp user_idx to valid range
            if max_user_idx is not None and user_idx > max_user_idx:
                user_idx = 0
            
            # Get predictions for both texts
            prev_v, prev_a = model.forward_subtask1({
                'input_ids': prev_enc['input_ids'].to(device),
                'attention_mask': prev_enc['attention_mask'].to(device),
                'user_idx': torch.tensor([user_idx], device=device)
            })
            curr_v, curr_a = model.forward_subtask1({
                'input_ids': curr_enc['input_ids'].to(device),
                'attention_mask': curr_enc['attention_mask'].to(device),
                'user_idx': torch.tensor([user_idx], device=device)
            })
            
            # Apply calibration before computing change
            prev_v_cal = apply_affine_calibration(prev_v.item(), **calib_params['valence'])
            curr_v_cal = apply_affine_calibration(curr_v.item(), **calib_params['valence'])
            prev_a_cal = apply_affine_calibration(prev_a.item(), **calib_params['arousal'])
            curr_a_cal = apply_affine_calibration(curr_a.item(), **calib_params['arousal'])
            
            # State change is difference between consecutive predictions
            # For forecasting, we predict the trend will continue
            v_change = curr_v_cal - prev_v_cal
            a_change = curr_a_cal - prev_a_cal
            
            predictions.append({
                'user_id': user_id,
                'pred_state_change_valence': float(v_change),
                'pred_state_change_arousal': float(a_change)
            })
    
    df_pred = pd.DataFrame(predictions)
    return df_pred


def predict_subtask2b(model, df_test, tokenizer, max_len, user_stats_manager, device, calib_params, forecasting_users=None, max_user_idx=None):
    """
    Generate predictions for Subtask 2B: Dispositional Change Forecasting
    
    Predicts the dispositional (long-term) change for each user.
    
    Returns: DataFrame with user_id, pred_dispo_change_valence, pred_dispo_change_arousal
    """
    model.eval()
    predictions = []
    
    df_sorted = df_test.sort_values(['user_id', 'timestamp']).reset_index(drop=True)
    
    # Use provided forecasting users or all users
    users_to_predict = forecasting_users if forecasting_users else df_sorted['user_id'].unique().tolist()
    
    with torch.no_grad():
        for user_id in tqdm(users_to_predict, desc="Predicting Subtask 2B"):
            user_texts = df_sorted[df_sorted['user_id'] == user_id]
            
            if len(user_texts) < 2:
                predictions.append({
                    'user_id': user_id,
                    'pred_dispo_change_valence': 0.0,
                    'pred_dispo_change_arousal': 0.0
                })
                continue
            
            # Get first half and second half means (disposition change)
            mid = len(user_texts) // 2
            
            # Predict for all texts
            all_v = []
            all_a = []
            
            for _, row in user_texts.iterrows():
                enc = tokenizer.encode_plus(
                    str(row['text']), add_special_tokens=True, max_length=max_len,
                    padding='max_length', truncation=True, return_tensors='pt'
                )
                user_idx = user_stats_manager.get_user_idx(user_id) or 0
                # Clamp user_idx to valid range
                if max_user_idx is not None and user_idx > max_user_idx:
                    user_idx = 0
                
                v, a = model.forward_subtask1({
                    'input_ids': enc['input_ids'].to(device),
                    'attention_mask': enc['attention_mask'].to(device),
                    'user_idx': torch.tensor([user_idx], device=device)
                })
                
                # Apply calibration
                v_cal = apply_affine_calibration(v.item(), **calib_params['valence'])
                a_cal = apply_affine_calibration(a.item(), **calib_params['arousal'])
                
                all_v.append(v_cal)
                all_a.append(a_cal)
            
            all_v = np.array(all_v)
            all_a = np.array(all_a)
            
            # Disposition change = second half mean - first half mean
            first_half_v = np.mean(all_v[:mid])
            second_half_v = np.mean(all_v[mid:])
            first_half_a = np.mean(all_a[:mid])
            second_half_a = np.mean(all_a[mid:])
            
            dispo_change_v = second_half_v - first_half_v
            dispo_change_a = second_half_a - first_half_a
            
            predictions.append({
                'user_id': user_id,
                'pred_dispo_change_valence': float(dispo_change_v),
                'pred_dispo_change_arousal': float(dispo_change_a)
            })
    
    df_pred = pd.DataFrame(predictions)
    return df_pred


def create_submission_zip(output_dir: str = OUTPUT_DIR):
    """Package all prediction CSVs into submission.zip"""
    os.makedirs(output_dir, exist_ok=True)
    
    zip_path = os.path.join(output_dir, "submission.zip")
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
        for fname in ["pred_subtask1.csv", "pred_subtask2a.csv", "pred_subtask2b.csv"]:
            fpath = os.path.join(output_dir, fname)
            if os.path.exists(fpath):
                zf.write(fpath, fname)
                logger.info(f"  Added {fname} to submission.zip")
    
    logger.info(f"✓ Created {zip_path}")
    return zip_path


def validate_submission_format(output_dir: str = OUTPUT_DIR):
    """Validate submission files using the official format checker"""
    import sys
    sys.path.insert(0, 'semeval2026-task2-eval')
    
    try:
        from format_checker import run_format_check
        
        tasks = ['subtask1', 'subtask2a', 'subtask2b']
        all_passed = True
        
        for task in tasks:
            submission_path = os.path.join(output_dir, f"pred_{task}.csv")
            if os.path.exists(submission_path):
                rc = run_format_check(task, submission_path, assets_dir='semeval2026-task2-eval/assets')
                if rc == 0:
                    logger.info(f"✓ {task} format check PASSED")
                else:
                    logger.error(f"✗ {task} format check FAILED")
                    all_passed = False
            else:
                logger.warning(f"⚠ {submission_path} not found, skipping format check")
        
        return all_passed
    except ImportError:
        logger.warning("Format checker not available, skipping validation")
        return True


def main():
    # --- Configuration ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    # --- Download model from HuggingFace ---
    checkpoint_path = download_model_from_hf()
    
    # --- Load training data for user stats and calibration ---
    logger.info("Loading training data for user mappings and calibration...")
    train_s1_path = os.path.join(DATA_DIR, "train_subtask1.csv")
    df_train_s1 = pd.read_csv(train_s1_path)
    df_train_s1['timestamp'] = pd.to_datetime(df_train_s1['timestamp'])
    
    # Create temporal split for calibration
    train_df, val_df, _ = create_temporal_user_split(
        df_train_s1,
        val_ratio=0.25,
        min_texts_for_split=10,
        min_val_texts=2
    )
    
    # Build user stats manager
    user_stats_manager = UserStatsManager()
    for user_id in df_train_s1['user_id'].unique():
        user_data = df_train_s1[df_train_s1['user_id'] == user_id]
        num_samples = len(user_data)
        timeline_len = 0.0
        if 'timestamp' in user_data.columns:
            timeline_len = (user_data['timestamp'].max() - user_data['timestamp'].min()).total_seconds() / 3600
        va_entropy = calculate_va_entropy(user_data['valence'], user_data['arousal'])
        user_stats_manager.update_user_stats(user_id, num_samples, timeline_len, va_entropy)
    
    logger.info(f"✓ User stats initialized for {user_stats_manager.get_user_count()} users")
    
    # --- Load test data ---
    df_test_s1, df_test_s2a, df_test_s2b, test_users, forecasting_users_2a, forecasting_users_2b = load_test_data(TEST_DIR)
    
    # Add test users to stats manager (with defaults)
    for user_id in test_users:
        if user_stats_manager.get_user_idx(user_id) is None:
            user_stats_manager.update_user_stats(user_id, 0, 0.0, 0.0)
    
    # --- Load tokenizer ---
    tokenizer = RobertaTokenizer.from_pretrained('roberta-large')
    
    # --- Load trained model ---
    logger.info(f"Loading model from {checkpoint_path}...")
    
    # PyTorch 2.6+ changed default weights_only=True, need to disable for this checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    # Get the original num_users from checkpoint (user_embedding shape)
    original_num_users = checkpoint['state_dict']['user_embedding.weight'].shape[0] - 1
    logger.info(f"  Checkpoint trained with {original_num_users} users")
    
    model = CorrelationFirstAffectPredictor(
        num_users=original_num_users,
        max_len=MAX_LEN
    )
    model.load_state_dict(checkpoint['state_dict'])
    model = model.to(device)
    model.eval()
    logger.info("✓ Model loaded")
    
    # Update user_stats_manager indices to map to valid range
    # Users not in training will map to index 0 (unknown user)
    
    # --- Fit calibration on validation set ---
    logger.info("\n--- Fitting calibration on validation set ---")
    val_dataset = AffectiveTextDataset(val_df, tokenizer, MAX_LEN, user_stats_manager)
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        collate_fn=affect_collate_fn
    )
    
    val_preds_v, val_preds_a, val_targets_v, val_targets_a = predict_on_validation(
        model, val_loader, device
    )
    
    # Fit calibration
    a_v, b_v = fit_affine_calibration(val_preds_v, val_targets_v)
    a_a, b_a = fit_affine_calibration(val_preds_a, val_targets_a)
    
    calib_params = {
        'valence': {'a': a_v, 'b': b_v},
        'arousal': {'a': a_a, 'b': b_a}
    }
    
    logger.info(f"Calibration params:")
    logger.info(f"  Valence: y = {a_v:.4f} * x + {b_v:.4f}")
    logger.info(f"  Arousal: y = {a_a:.4f} * x + {b_a:.4f}")
    
    # --- Create test dataset and dataloader ---
    # Pass max_user_idx so test users not in training map to index 0
    test_dataset = TestDataset(df_test_s1, tokenizer, MAX_LEN, user_stats_manager, max_user_idx=original_num_users)
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        collate_fn=test_collate_fn
    )
    
    # --- Generate predictions ---
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Subtask 1 (with calibration)
    logger.info("\n--- Subtask 1: Longitudinal Affect Assessment ---")
    df_pred_s1 = predict_subtask1(model, test_loader, device)
    
    # Apply calibration
    df_pred_s1['pred_valence'] = apply_affine_calibration(
        df_pred_s1['pred_valence'].values, **calib_params['valence']
    )
    df_pred_s1['pred_arousal'] = apply_affine_calibration(
        df_pred_s1['pred_arousal'].values, **calib_params['arousal']
    )
    
    # Ensure column order matches expected format: user_id, text_id, pred_valence, pred_arousal
    df_pred_s1 = df_pred_s1[['user_id', 'text_id', 'pred_valence', 'pred_arousal']]
    
    df_pred_s1.to_csv(os.path.join(OUTPUT_DIR, "pred_subtask1.csv"), index=False)
    logger.info(f"✓ Saved pred_subtask1.csv ({len(df_pred_s1)} predictions)")
    
    # Subtask 2A - Use forecasting data if available
    logger.info("\n--- Subtask 2A: State Change Forecasting ---")
    # Use the subtask2a data for predictions if available, otherwise use subtask1 test data
    df_for_2a = df_test_s2a if df_test_s2a is not None else df_test_s1
    df_pred_s2a = predict_subtask2a(
        model, df_for_2a, tokenizer, MAX_LEN, user_stats_manager, device, calib_params, forecasting_users_2a, max_user_idx=original_num_users
    )
    df_pred_s2a.to_csv(os.path.join(OUTPUT_DIR, "pred_subtask2a.csv"), index=False)
    logger.info(f"✓ Saved pred_subtask2a.csv ({len(df_pred_s2a)} predictions)")
    
    # Subtask 2B - Use forecasting data if available
    logger.info("\n--- Subtask 2B: Dispositional Change Forecasting ---")
    df_for_2b = df_test_s2b if df_test_s2b is not None else df_test_s1
    df_pred_s2b = predict_subtask2b(
        model, df_for_2b, tokenizer, MAX_LEN, user_stats_manager, device, calib_params, forecasting_users_2b, max_user_idx=original_num_users
    )
    df_pred_s2b.to_csv(os.path.join(OUTPUT_DIR, "pred_subtask2b.csv"), index=False)
    logger.info(f"✓ Saved pred_subtask2b.csv ({len(df_pred_s2b)} predictions)")
    
    # --- Create submission ZIP ---
    logger.info("\n--- Creating submission.zip ---")
    zip_path = create_submission_zip(OUTPUT_DIR)
    
    # --- Validate submission format ---
    logger.info("\n--- Validating submission format ---")
    validate_submission_format(OUTPUT_DIR)
    
    logger.info(f"""
============================================================
SUBMISSION READY!

Model loaded from: {HF_REPO_ID}

Calibration applied:
  Valence: y = {a_v:.4f} * x + {b_v:.4f}
  Arousal: y = {a_a:.4f} * x + {b_a:.4f}

Files created:
  {OUTPUT_DIR}/pred_subtask1.csv  ({len(df_pred_s1)} predictions)
  {OUTPUT_DIR}/pred_subtask2a.csv ({len(df_pred_s2a)} predictions)
  {OUTPUT_DIR}/pred_subtask2b.csv ({len(df_pred_s2b)} predictions)
  {zip_path}

Upload {zip_path} to Codabench.
============================================================
""")


if __name__ == "__main__":
    main()
