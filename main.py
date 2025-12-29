import os

import random
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping, Callback
from transformers import RobertaModel, RobertaTokenizer
import pandas as pd
import numpy as np
from scipy.stats import entropy, pearsonr
import logging
from collections import defaultdict

from src.losses import PerUserCorrelationLoss, VariancePreservingMSEPerUser, check_variance_sanity
from src.data_utils import create_temporal_user_split, validate_split_for_r_within
from src.metrics import CorrelationMetrics

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s:%(name)s:%(message)s')
logger = logging.getLogger(__name__)


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    logger.info(f"Seed set to {seed}")


set_seed(42)

# Performance optimization for A100
torch.set_float32_matmul_precision("high")


def calculate_va_entropy(valence_series, arousal_series):
    """Calculate valence-arousal entropy (measure of emotional variability)"""
    mask = ~(valence_series.isna() | arousal_series.isna())
    valence_clean = valence_series[mask].values
    arousal_clean = arousal_series[mask].values
    
    if len(valence_clean) < 2:
        return 0.0
    
    v_quantized = np.round(np.clip(valence_clean, -2, 2)).astype(int) + 2
    a_quantized = np.round(np.clip(arousal_clean, 0, 2)).astype(int)
    states = v_quantized * 3 + a_quantized
    state_counts = np.bincount(states, minlength=15)
    state_probs = state_counts / state_counts.sum()
    va_entropy = entropy(state_probs, base=2)
    
    return float(va_entropy)


def load_all_training_data(data_dir: str = "data"):
    """
    Load and merge all training CSV files for multi-task training.
    """
    subtask1_path = os.path.join(data_dir, "train_subtask1.csv")
    df_subtask1 = pd.read_csv(subtask1_path)
    df_subtask1['timestamp'] = pd.to_datetime(df_subtask1['timestamp'])
    df_subtask1 = df_subtask1.sort_values(['user_id', 'timestamp']).reset_index(drop=True)
    logger.info(f"✓ Loaded subtask1: {len(df_subtask1)} texts from {df_subtask1['user_id'].nunique()} users")
    
    gold_var_v = df_subtask1['valence'].var()
    gold_var_a = df_subtask1['arousal'].var()
    logger.info(f"  Gold variance - Valence: {gold_var_v:.4f}, Arousal: {gold_var_a:.4f}")
    
    subtask2a_path = os.path.join(data_dir, "train_subtask2a.csv")
    if os.path.exists(subtask2a_path):
        df_subtask2a = pd.read_csv(subtask2a_path)
        logger.info(f"✓ Loaded subtask2a: {len(df_subtask2a)} state change records")
    else:
        logger.info("Computing state changes from subtask1 data...")
        df_subtask2a = compute_state_changes(df_subtask1)
        logger.info(f"✓ Computed subtask2a: {len(df_subtask2a)} state change records")
    
    subtask2b_path = os.path.join(data_dir, "train_subtask2b_user_disposition_change.csv")
    if os.path.exists(subtask2b_path):
        df_subtask2b = pd.read_csv(subtask2b_path)
        logger.info(f"✓ Loaded subtask2b: {len(df_subtask2b)} user disposition records")
    else:
        logger.warning("⚠️ train_subtask2b_user_disposition_change.csv not found!")
        df_subtask2b = None
    
    return df_subtask1, df_subtask2a, df_subtask2b


def compute_state_changes(df_subtask1: pd.DataFrame) -> pd.DataFrame:
    """Compute state changes between consecutive texts for each user."""
    records = []
    
    for user_id, user_df in df_subtask1.groupby('user_id'):
        user_df = user_df.sort_values('timestamp').reset_index(drop=True)
        
        for i in range(1, len(user_df)):
            prev_row = user_df.iloc[i - 1]
            curr_row = user_df.iloc[i]
            
            valence_change = curr_row['valence'] - prev_row['valence']
            arousal_change = curr_row['arousal'] - prev_row['arousal']
            
            records.append({
                'user_id': user_id,
                'text_id_prev': prev_row['text_id'],
                'text_id_curr': curr_row['text_id'],
                'state_change_valence': valence_change,
                'state_change_arousal': arousal_change,
                'time_delta_hours': (curr_row['timestamp'] - prev_row['timestamp']).total_seconds() / 3600
            })
    
    return pd.DataFrame(records)


class AffectiveTextDataset(Dataset):
    """Dataset for Subtask 1: Longitudinal Affect Assessment"""
    
    def __init__(self, dataframe, tokenizer, max_len, user_stats_manager):
        self.dataframe = dataframe
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.user_stats_manager = user_stats_manager

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):
        row = self.dataframe.iloc[index]
        text = str(row['text'])
        valence = row['valence']
        arousal = row['arousal']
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
        if user_idx is None:
            logger.warning(f"user_id {user_id} not found. Using index 0.")
            user_idx = 0

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'user_idx': torch.tensor(user_idx, dtype=torch.long),
            'valence': torch.tensor(valence, dtype=torch.float),
            'arousal': torch.tensor(arousal, dtype=torch.float),
            'text_id': row.get('text_id', f'text_{index}'),
            'user_id': str(user_id)  # CRITICAL: Keep as string, not tensor
        }


def affect_collate_fn(batch):
    """
    Custom collate function that keeps user_id as a list of strings.
    
    Default collate tries to stack everything into tensors, which breaks
    string user_ids. This preserves them as a list.
    """
    return {
        'input_ids': torch.stack([item['input_ids'] for item in batch]),
        'attention_mask': torch.stack([item['attention_mask'] for item in batch]),
        'user_idx': torch.stack([item['user_idx'] for item in batch]),
        'valence': torch.stack([item['valence'] for item in batch]),
        'arousal': torch.stack([item['arousal'] for item in batch]),
        'text_id': [item['text_id'] for item in batch],  # List of strings
        'user_id': [item['user_id'] for item in batch],  # List of strings - CRITICAL
    }


class UserStatsManager:
    def __init__(self):
        self.user_to_idx = {}
        self.idx_to_user = []
        self.user_stats = {}

    def update_user_stats(self, user_id, num_samples, timeline_len, va_entropy):
        if user_id not in self.user_to_idx:
            new_idx = len(self.idx_to_user)
            self.user_to_idx[user_id] = new_idx
            self.idx_to_user.append(user_id)
        
        self.user_stats[user_id] = {
            'num_samples': num_samples,
            'timeline_len': timeline_len,
            'va_entropy': va_entropy
        }

    def get_user_idx(self, user_id):
        return self.user_to_idx.get(user_id)

    def get_user_count(self):
        return len(self.idx_to_user)


class VarianceSanityCallback(Callback):
    """
    Hard abort if variance ratio goes outside safe bounds.
    Only active after warmup_epochs to allow model to learn initially.
    """
    
    def __init__(self, min_ratio: float = 0.1, max_ratio: float = 3.0, warmup_epochs: int = 3):
        super().__init__()
        self.min_ratio = min_ratio
        self.max_ratio = max_ratio
        self.warmup_epochs = warmup_epochs
    
    def on_validation_epoch_end(self, trainer, pl_module):
        # Skip check during warmup period
        if trainer.current_epoch < self.warmup_epochs:
            return
        
        var_ratio_v = trainer.callback_metrics.get('val_var_ratio_v', 1.0)
        var_ratio_a = trainer.callback_metrics.get('val_var_ratio_a', 1.0)
        
        if isinstance(var_ratio_v, torch.Tensor):
            var_ratio_v = var_ratio_v.item()
        if isinstance(var_ratio_a, torch.Tensor):
            var_ratio_a = var_ratio_a.item()
        
        if var_ratio_v < self.min_ratio or var_ratio_v > self.max_ratio:
            logger.error(f"🚨 VARIANCE COLLAPSE ABORT: val_var_ratio_v = {var_ratio_v:.3f} outside [{self.min_ratio}, {self.max_ratio}]")
            trainer.should_stop = True
        
        if var_ratio_a < self.min_ratio or var_ratio_a > self.max_ratio:
            logger.error(f"🚨 VARIANCE COLLAPSE ABORT: val_var_ratio_a = {var_ratio_a:.3f} outside [{self.min_ratio}, {self.max_ratio}]")
            trainer.should_stop = True


class CorrelationFirstAffectPredictor(pl.LightningModule):
    """
    Multi-task model optimized for CORRELATION with per-user loss computation.
    
    FIXES APPLIED:
    1. Temporal per-user validation split
    2. r_within computed only for valid users (>= 2 texts, non-zero variance)
    3. Diagnostic logging for n_valid_users
    4. FIXED: user_id passed as string list, not tensor
    5. Phase-specific loss weights with variance floor
    6. Deferred normalization in correlation loss
    7. NEW: Variance proximity incentive (log-ratio to gold variance)
    """
    
    NUM_UNFROZEN_LAYERS_PHASE1 = 8
    NUM_UNFROZEN_LAYERS_JOINT = 6
    
    ENCODER_LR = 2e-6
    GRU_LR = 5e-5
    HEAD_LR = 1e-4
    
    def __init__(self, num_users: int, max_len: int, 
                 gold_var_valence: float = 1.0, gold_var_arousal: float = 0.5,
                 lr: float = 2e-5):
        super().__init__()
        self.save_hyperparameters()
        
        self.gold_var_valence = gold_var_valence
        self.gold_var_arousal = gold_var_arousal
        
        # Correlation metrics calculator
        self.val_metrics = CorrelationMetrics(min_texts_per_user=2)
        
        # Shared encoder
        self.roberta = RobertaModel.from_pretrained('roberta-large')
        hidden_size = self.roberta.config.hidden_size
        
        # User embedding
        self.user_embedding = nn.Embedding(num_embeddings=num_users + 1, embedding_dim=128)
        
        # Temporal encoder
        self.temporal_gru = nn.GRU(
            input_size=hidden_size + 128,
            hidden_size=256,
            num_layers=2,
            batch_first=True,
            dropout=0.2,
            bidirectional=False
        )
        
        # Shared feature combiner
        combined_dim = hidden_size + 128
        self.shared_encoder = nn.Sequential(
            nn.Linear(combined_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.2)
        )
        
        # Subtask 1 heads
        self.valence_head = nn.Sequential(
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1)
        )
        self.arousal_head = nn.Sequential(
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1)
        )
        
        # Subtask 2A heads
        self.state_change_encoder = nn.Sequential(
            nn.Linear(512 * 2, 256),
            nn.GELU(),
            nn.Dropout(0.2)
        )
        self.state_change_valence_head = nn.Linear(256, 1)
        self.state_change_arousal_head = nn.Linear(256, 1)
        
        # Subtask 2B heads
        self.disposition_encoder = nn.Sequential(
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(0.2)
        )
        self.disposition_valence_head = nn.Linear(256, 1)
        self.disposition_arousal_head = nn.Linear(256, 1)
        
        # Loss functions - now with variance proximity incentive
        self.corr_loss = PerUserCorrelationLoss(
            mse_weight=1.0, 
            var_weight=0.1,
            corr_weight=0.1,
            target_var_ratio=0.3,
        )
        self.var_mse = VariancePreservingMSEPerUser(var_weight=0.1)
        self.mse_loss = nn.MSELoss()
        
        self.current_phase = 1

    def get_phase_for_epoch(self, epoch: int) -> int:
        if epoch < 5:
            return 1
        elif epoch < 8:
            return 2
        elif epoch < 10:
            return 3
        else:
            return 4

    def _freeze_roberta_except_top(self, n_layers: int):
        for param in self.roberta.parameters():
            param.requires_grad = False
        
        num_layers = len(self.roberta.encoder.layer)
        for i in range(num_layers - n_layers, num_layers):
            for param in self.roberta.encoder.layer[i].parameters():
                param.requires_grad = True
        
        if self.roberta.pooler is not None:
            for param in self.roberta.pooler.parameters():
                param.requires_grad = True

    def _freeze_roberta_fully(self):
        for param in self.roberta.parameters():
            param.requires_grad = False

    def set_phase(self, phase: int):
        self.current_phase = phase
        
        for param in self.parameters():
            param.requires_grad = False
        
        if phase == 1:
            self._freeze_roberta_except_top(self.NUM_UNFROZEN_LAYERS_PHASE1)
            
            for module in [self.user_embedding, self.temporal_gru, self.shared_encoder,
                          self.valence_head, self.arousal_head]:
                for param in module.parameters():
                    param.requires_grad = True
                module.train()
            
            self.roberta.train()
            
            for module in [self.state_change_encoder, self.state_change_valence_head,
                          self.state_change_arousal_head, self.disposition_encoder,
                          self.disposition_valence_head, self.disposition_arousal_head]:
                module.eval()
                
        elif phase == 2:
            self._freeze_roberta_fully()
            
            for module in [self.temporal_gru, self.shared_encoder,
                          self.state_change_encoder, self.state_change_valence_head,
                          self.state_change_arousal_head]:
                for param in module.parameters():
                    param.requires_grad = True
                module.train()
            
            self.roberta.eval()
            self.user_embedding.eval()
            self.valence_head.eval()
            self.arousal_head.eval()
            self.disposition_encoder.eval()
            self.disposition_valence_head.eval()
            self.disposition_arousal_head.eval()
                
        elif phase == 3:
            self._freeze_roberta_fully()
            
            for module in [self.temporal_gru, self.shared_encoder,
                          self.disposition_encoder, self.disposition_valence_head,
                          self.disposition_arousal_head]:
                for param in module.parameters():
                    param.requires_grad = True
                module.train()
            
            self.roberta.eval()
            self.user_embedding.eval()
            self.valence_head.eval()
            self.arousal_head.eval()
            self.state_change_encoder.eval()
            self.state_change_valence_head.eval()
            self.state_change_arousal_head.eval()
                
        elif phase == 4:
            self._freeze_roberta_except_top(self.NUM_UNFROZEN_LAYERS_JOINT)
            
            for param in self.parameters():
                if 'roberta' not in str(type(param)):
                    param.requires_grad = True
            
            self.train()
        
        self._log_trainable_params()

    def _log_trainable_params(self):
        roberta_trainable = sum(p.numel() for p in self.roberta.parameters() if p.requires_grad)
        roberta_total = sum(p.numel() for p in self.roberta.parameters())
        gru_trainable = sum(p.numel() for p in self.temporal_gru.parameters() if p.requires_grad)
        other_trainable = sum(p.numel() for n, p in self.named_parameters() 
                             if p.requires_grad and 'roberta' not in n and 'gru' not in n)
        
        total_trainable = roberta_trainable + gru_trainable + other_trainable
        
        logger.info(f"Phase {self.current_phase} trainable params:")
        logger.info(f"  RoBERTa: {roberta_trainable:,} / {roberta_total:,}")
        logger.info(f"  GRU: {gru_trainable:,}")
        logger.info(f"  Other: {other_trainable:,}")
        logger.info(f"  Total: {total_trainable:,}")

    def on_train_epoch_start(self):
        epoch = self.current_epoch
        new_phase = self.get_phase_for_epoch(epoch)
        
        phase_names = {
            1: "Subtask 1 (Per-User Correlation + Variance Proximity)",
            2: "Subtask 2A (State Changes)", 
            3: "Subtask 2B (Disposition)",
            4: "Joint Fine-tune (Full Variance Loss)"
        }
        
        logger.info(f"\n{'='*60}")
        logger.info(f"EPOCH {epoch} | Phase {new_phase}: {phase_names[new_phase]}")
        logger.info(f"{'='*60}")
        self.set_phase(new_phase)

    def on_validation_epoch_start(self):
        # Reset metrics accumulator at start of validation
        self.val_metrics.reset()

    def encode_text(self, input_ids, attention_mask, user_idx):
        roberta_out = self.roberta(input_ids=input_ids, attention_mask=attention_mask).pooler_output
        user_emb = self.user_embedding(user_idx)
        combined = torch.cat([roberta_out, user_emb], dim=-1)
        features = self.shared_encoder(combined)
        return features

    def forward_subtask1(self, batch):
        features = self.encode_text(
            batch['input_ids'], 
            batch['attention_mask'], 
            batch['user_idx']
        )
        valence = self.valence_head(features)
        arousal = self.arousal_head(features)
        return valence, arousal

    def training_step(self, batch, batch_idx, dataloader_idx=0):
        phase = self.current_phase
        
        valence_pred, arousal_pred = self.forward_subtask1(batch)
        valence_pred = valence_pred.view(-1)
        arousal_pred = arousal_pred.view(-1)
        target_valence = batch['valence'].view(-1)
        target_arousal = batch['arousal'].view(-1)
        user_ids = batch['user_id']  # This is now a list of strings
        
        if phase == 1:
            # Phase 1: Correlation-heavy with variance floor + proximity incentive
            loss_v, details_v = self.corr_loss(
                valence_pred, target_valence, user_ids, 
                phase=phase, gold_variance=self.gold_var_valence
            )
            loss_a, details_a = self.corr_loss(
                arousal_pred, target_arousal, user_ids, 
                phase=phase, gold_variance=self.gold_var_arousal
            )
            loss = loss_v + loss_a
            
            self.log('train_corr_proxy_v', details_v['corr_proxy'], prog_bar=False)
            self.log('train_corr_proxy_a', details_a['corr_proxy'], prog_bar=False)
            self.log('train_num_users_corr', details_v['num_users_in_corr'], prog_bar=False)
            self.log('train_var_floor_penalty_v', details_v['var_floor_penalty'], prog_bar=False)
            self.log('train_var_floor_penalty_a', details_a['var_floor_penalty'], prog_bar=False)
            
            # Phase 1 specific metrics with phase prefix
            self.log('train_p1_var_proximity_v', details_v['var_proximity_loss'], prog_bar=True)
            self.log('train_p1_var_proximity_a', details_a['var_proximity_loss'], prog_bar=False)
            self.log('train_p1_pred_var_v', details_v['pred_var'], prog_bar=False)
            
            self.log('train_var_ratio_v', details_v['var_ratio'], prog_bar=True)
            self.log('train_var_ratio_a', details_a['var_ratio'], prog_bar=False)
            
            self.log('train_loss_s1', loss, prog_bar=True)
            
        elif phase == 2:
            # Phase 2: State changes with balanced corr+MSE + reduced proximity
            loss_v, details_v = self.corr_loss(
                valence_pred, target_valence, user_ids, 
                phase=phase, gold_variance=self.gold_var_valence
            )
            loss_a, details_a = self.corr_loss(
                arousal_pred, target_arousal, user_ids, 
                phase=phase, gold_variance=self.gold_var_arousal
            )
            
            # Additional state change loss
            if valence_pred.shape[0] > 1:
                v_changes = valence_pred[1:] - valence_pred[:-1]
                a_changes = arousal_pred[1:] - arousal_pred[:-1]
                target_v_changes = target_valence[1:] - target_valence[:-1]
                target_a_changes = target_arousal[1:] - target_arousal[:-1]
                
                change_loss = self.mse_loss(v_changes, target_v_changes) + \
                              self.mse_loss(a_changes, target_a_changes)
                
                v_sign_acc = ((v_changes > 0) == (target_v_changes > 0)).float().mean()
                a_sign_acc = ((a_changes > 0) == (target_a_changes > 0)).float().mean()
                self.log('train_sign_acc_v', v_sign_acc, prog_bar=True)
                self.log('train_sign_acc_a', a_sign_acc, prog_bar=False)
            else:
                change_loss = torch.tensor(0.0, device=self.device)
            
            loss = loss_v + loss_a + 0.5 * change_loss
            
            self.log('train_var_ratio_v', details_v['var_ratio'], prog_bar=True)
            # Phase 2 specific metrics with phase prefix
            self.log('train_p2_var_proximity_v', details_v['var_proximity_loss'], prog_bar=False)
            self.log('train_loss_s2a', loss, prog_bar=True)
            
        elif phase == 3:
            # Phase 3: Disposition (user means) - no proximity incentive
            loss_v, details_v = self.corr_loss(
                valence_pred, target_valence, user_ids, 
                phase=phase, gold_variance=self.gold_var_valence
            )
            loss_a, details_a = self.corr_loss(
                arousal_pred, target_arousal, user_ids, 
                phase=phase, gold_variance=self.gold_var_arousal
            )
            
            # Disposition loss (user means)
            user_mean_v = valence_pred.mean(dim=0, keepdim=True)
            user_mean_a = arousal_pred.mean(dim=0, keepdim=True)
            target_mean_v = target_valence.mean(dim=0, keepdim=True)
            target_mean_a = target_arousal.mean(dim=0, keepdim=True)
            
            disp_loss = self.mse_loss(user_mean_v, target_mean_v) + \
                        self.mse_loss(user_mean_a, target_mean_a)
            
            loss = loss_v + loss_a + 0.3 * disp_loss
            
            self.log('train_var_ratio_v', details_v['var_ratio'], prog_bar=True)
            self.log('train_loss_s2b', loss, prog_bar=True)
            
        else:  # phase == 4
            # Phase 4: Joint fine-tune with full variance loss (no proximity)
            loss_s1_v, details_v = self.corr_loss(
                valence_pred, target_valence, user_ids, 
                phase=4, gold_variance=self.gold_var_valence
            )
            loss_s1_a, details_a = self.corr_loss(
                arousal_pred, target_arousal, user_ids, 
                phase=4, gold_variance=self.gold_var_arousal
            )
            loss_s1 = loss_s1_v + loss_s1_a
            
            self.log('train_var_loss_v', details_v['var_loss'], prog_bar=False)
            self.log('train_var_loss_a', details_a['var_loss'], prog_bar=False)
            
            if valence_pred.shape[0] > 1:
                v_changes = valence_pred[1:] - valence_pred[:-1]
                a_changes = arousal_pred[1:] - arousal_pred[:-1]
                target_v_changes = target_valence[1:] - target_valence[:-1]
                target_a_changes = target_arousal[1:] - target_arousal[:-1]
                loss_s2a = self.mse_loss(v_changes, target_v_changes) + \
                           self.mse_loss(a_changes, target_a_changes)
            else:
                loss_s2a = torch.tensor(0.0, device=self.device)
            
            loss_s2b = self.mse_loss(valence_pred.mean(), target_valence.mean()) + \
                       self.mse_loss(arousal_pred.mean(), target_arousal.mean())
            
            loss = 1.5 * loss_s1 + 0.8 * loss_s2a + 0.3 * loss_s2b
            
            self.log('train_var_ratio_v', details_v['var_ratio'], prog_bar=True)
        
        self.log('train_loss', loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        valence_pred, arousal_pred = self.forward_subtask1(batch)
        valence_pred = valence_pred.view(-1)
        arousal_pred = arousal_pred.view(-1)
        target_valence = batch['valence'].view(-1)
        target_arousal = batch['arousal'].view(-1)
        
        loss_v = self.mse_loss(valence_pred, target_valence)
        loss_a = self.mse_loss(arousal_pred, target_arousal)
        val_loss = loss_v + loss_a
        self.log('val_loss', val_loss, prog_bar=True)
        
        # CRITICAL: batch['user_id'] is now a list of strings (not tensor)
        # thanks to affect_collate_fn
        self.val_metrics.update(
            valence_pred, arousal_pred,
            target_valence, target_arousal,
            batch['user_id']  # List[str]
        )
        
        return {'val_loss': val_loss}

    def on_validation_epoch_end(self):
        # Compute all metrics with proper filtering
        results = self.val_metrics.compute()
        
        # Log all metrics
        self.log('val_r_within_v', results['r_within_v'], prog_bar=True)
        self.log('val_r_within_a', results['r_within_a'], prog_bar=True)
        self.log('val_r_between_v', results['r_between_v'], prog_bar=True)
        self.log('val_r_between_a', results['r_between_a'], prog_bar=False)
        self.log('val_r_composite_v', results['r_composite_v'], prog_bar=True)
        self.log('val_r_composite_a', results['r_composite_a'], prog_bar=False)
        self.log('val_r_composite_avg', results['r_composite_avg'], prog_bar=True)
        
        # CRITICAL: Log number of valid users for r_within
        self.log('val_n_valid_users_v', results['n_valid_users_v'], prog_bar=True)
        self.log('val_n_valid_users_a', results['n_valid_users_a'], prog_bar=False)
        
        # Variance diagnostics from the accumulated data
        all_preds_v = []
        all_targets_v = []
        for user_id in self.val_metrics.user_preds_v:
            all_preds_v.extend(self.val_metrics.user_preds_v[user_id])
            all_targets_v.extend(self.val_metrics.user_targets_v[user_id])
        
        if len(all_preds_v) > 0:
            pred_var_v = np.var(all_preds_v)
            target_var_v = np.var(all_targets_v)
            var_ratio_v = pred_var_v / (target_var_v + 1e-8)
            self.log('val_var_ratio_v', var_ratio_v, prog_bar=False)
            self.log('val_pred_var_v', pred_var_v, prog_bar=False)
        
        all_preds_a = []
        all_targets_a = []
        for user_id in self.val_metrics.user_preds_a:
            all_preds_a.extend(self.val_metrics.user_preds_a[user_id])
            all_targets_a.extend(self.val_metrics.user_targets_a[user_id])
        
        if len(all_preds_a) > 0:
            pred_var_a = np.var(all_preds_a)
            target_var_a = np.var(all_targets_a)
            var_ratio_a = pred_var_a / (target_var_a + 1e-8)
            self.log('val_var_ratio_a', var_ratio_a, prog_bar=False)

    def configure_optimizers(self):
        roberta_params = []
        gru_params = []
        head_params = []
        
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if 'roberta' in name:
                roberta_params.append(param)
            elif 'gru' in name:
                gru_params.append(param)
            else:
                head_params.append(param)
        
        optimizer = torch.optim.AdamW([
            {'params': roberta_params, 'lr': self.ENCODER_LR, 'weight_decay': 0.01},
            {'params': gru_params, 'lr': self.GRU_LR, 'weight_decay': 0.01},
            {'params': head_params, 'lr': self.HEAD_LR, 'weight_decay': 0.01}
        ])
        
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, 
            T_0=4,
            T_mult=2,
            eta_min=1e-7
        )
        
        return [optimizer], [scheduler]


if __name__ == '__main__':
    DATA_DIR = "data"
    MAX_LEN = 128
    BATCH_SIZE = 16
    NUM_EPOCHS = 16
    
    logger.info("Loading training data from CSV files...")
    df_subtask1, df_subtask2a, df_subtask2b = load_all_training_data(DATA_DIR)
    
    GOLD_VAR_VALENCE = df_subtask1['valence'].var()
    GOLD_VAR_AROUSAL = df_subtask1['arousal'].var()
    
    # =========================================================================
    # FIXED: Use temporal per-user split instead of random user split
    # =========================================================================
    logger.info("\n" + "="*60)
    logger.info("CREATING TEMPORAL PER-USER SPLIT")
    logger.info("="*60)
    
    train_df_s1, val_df_s1, valid_val_users = create_temporal_user_split(
        df_subtask1,
        val_ratio=0.25,           # Last 25% of each user's texts → validation
        min_texts_for_split=10,   # Users with <10 texts stay in train
        min_val_texts=2           # Need >=2 val texts for r_within
    )
    
    # Validate the split
    split_validation = validate_split_for_r_within(val_df_s1, min_texts_per_user=2, min_valid_users=20)
    if not split_validation['is_valid']:
        for warning in split_validation['warnings']:
            logger.warning(f"⚠️ {warning}")
    
    logger.info(f"\nSplit validation:")
    logger.info(f"  Users with >= 2 val texts: {split_validation['user_stats']['users_with_enough_texts']}")
    logger.info(f"  Valid for valence r_within: {split_validation['user_stats']['valid_for_valence']}")
    logger.info(f"  Valid for arousal r_within: {split_validation['user_stats']['valid_for_arousal']}")
    
    # Build user stats manager (includes ALL users from original data)
    user_stats_manager = UserStatsManager()
    
    for user_id in df_subtask1['user_id'].unique():
        user_data = df_subtask1[df_subtask1['user_id'] == user_id]
        num_samples = len(user_data)
        
        if 'timestamp' in user_data.columns:
            timeline_len = (user_data['timestamp'].max() - user_data['timestamp'].min()).total_seconds() / 3600
        else:
            timeline_len = 0.0
        
        va_entropy = calculate_va_entropy(user_data['valence'], user_data['arousal'])
        user_stats_manager.update_user_stats(user_id, num_samples, timeline_len, va_entropy)
    
    logger.info(f"✓ Initialized user stats for {user_stats_manager.get_user_count()} users")
    
    tokenizer = RobertaTokenizer.from_pretrained('roberta-large')
    
    train_dataset_s1 = AffectiveTextDataset(train_df_s1, tokenizer, MAX_LEN, user_stats_manager)
    val_dataset_s1 = AffectiveTextDataset(val_df_s1, tokenizer, MAX_LEN, user_stats_manager)
    
    # CRITICAL: Use custom collate_fn to preserve user_id as strings
    train_loader = DataLoader(
        train_dataset_s1,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        persistent_workers=True,
        collate_fn=affect_collate_fn  # <-- ADDED
    )
    val_loader = DataLoader(
        val_dataset_s1,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        persistent_workers=True,
        collate_fn=affect_collate_fn  # <-- ADDED
    )
    
    num_users = user_stats_manager.get_user_count()
    model = CorrelationFirstAffectPredictor(
        num_users=num_users, 
        max_len=MAX_LEN,
        gold_var_valence=GOLD_VAR_VALENCE,
        gold_var_arousal=GOLD_VAR_AROUSAL
    )
    
    checkpoint_callback = ModelCheckpoint(
        dirpath='./checkpoints',
        filename='best-{epoch:02d}-{val_r_composite_avg:.4f}',
        save_top_k=3,
        monitor='val_r_composite_avg',
        mode='max',
        save_last=True
    )
    
    early_stop_callback = EarlyStopping(
        monitor='val_r_composite_avg',
        patience=8,  # Increased patience to allow more epochs
        mode='max',
        verbose=True
    )
    
    # FIXED: More lenient variance sanity check with warmup
    variance_sanity_callback = VarianceSanityCallback(
        min_ratio=0.1,      # Allow low variance early (was 0.4)
        max_ratio=3.0,      # Allow higher variance (was 2.5)
        warmup_epochs=3     # Don't check first 3 epochs
    )
    
    trainer = pl.Trainer(
        max_epochs=NUM_EPOCHS,
        callbacks=[checkpoint_callback, early_stop_callback, variance_sanity_callback],
        accelerator='auto',
        devices='auto',
        log_every_n_steps=10,
        val_check_interval=0.5,
        num_sanity_val_steps=0,
        gradient_clip_val=1.0
    )
    
    logger.info(f"""
============================================================
CORRELATION-FIRST Training v3 (VARIANCE PROXIMITY INCENTIVE)

NEW FIX IN THIS RUN:
  ✅ Variance proximity incentive: |log(pred_var / gold_var)|
  ✅ Active in Phase 1 (weight=0.03) and Phase 2 (weight=0.02)
  ✅ Symmetric: penalizes both too-low AND too-high variance
  ✅ Small weight so it guides without dominating
  ✅ FIXED: VarianceSanityCallback now has 3-epoch warmup
  ✅ FIXED: Phase-specific metric names to avoid logging conflicts

PHASE WEIGHT SCHEDULE:
  Phase 1: corr=1.0, mse=0.3, var=0.0, var_floor=0.02, var_proximity=0.03
  Phase 2: corr=0.6, mse=0.6, var=0.0, var_floor=0.01, var_proximity=0.02
  Phase 3: corr=0.4, mse=0.6, var=0.0, var_floor=0.01, var_proximity=0.0
  Phase 4: corr=0.5, mse=0.3, var=0.2, var_floor=0.0, var_proximity=0.0

EXPECTED RESULTS (by epoch 2-3):
  - train_var_ratio_v: 0.25-0.40 (up from 0.08)
  - train_p1_var_proximity_v: decreasing toward 0
  - val_r_within_v: 0.55-0.60
  - val_r_between_v: ≥ 0.70
  - val_r_composite_avg: 0.50+

WATCH FOR:
  - train_p1_var_proximity_v should decrease as variance approaches gold
  - train_var_ratio_v should rise toward 0.3-0.5
  - If var_ratio > 1.5, proximity will pull it back down

Gold variance:
  Valence: {GOLD_VAR_VALENCE:.4f}
  Arousal: {GOLD_VAR_AROUSAL:.4f}
  
Valid users for r_within (from split): {len(valid_val_users)}
============================================================
""")
    
    trainer.fit(model, train_loader, val_loader)
    
    logger.info("Training complete!")
    logger.info(f"Best model: {checkpoint_callback.best_model_path}")
    logger.info(f"Best r_composite_avg: {checkpoint_callback.best_model_score:.4f}")