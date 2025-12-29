import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoConfig, RobertaTokenizer
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
import os
from tqdm import tqdm
from collections import defaultdict
import math
from scipy.stats import pearsonr

logger = logging.getLogger(__name__)

# ============================================================================
# Core Model Architecture (RoBERTa-based) - Re-imported to make inference.py self-contained
# ============================================================================

class HierarchicalTemporalEncoder(nn.Module):
    """
    Hierarchical model for temporal affect prediction
    Level 1: Text encoding (essays vs feeling words)
    Level 2: User sequence modeling with GRU
    Level 3: Affect prediction with personalization
    """
    
    def __init__(
        self,
        model_name: str = "roberta-large",
        hidden_size: int = 384,
        num_gru_layers: int = 2,
        dropout: float = 0.1,
        num_users: int = 1000,
        use_user_embeddings: bool = True,
        num_phases: int = 8,
        user_stats_manager=None,
        valence_bins: Optional[torch.Tensor] = None, # Added
        arousal_bins: Optional[torch.Tensor] = None # Added
    ):
        super().__init__()
        
        self.text_encoder = AutoModel.from_pretrained(model_name)
        self.text_encoder_config = AutoConfig.from_pretrained(model_name)
        encoder_dim = self.text_encoder_config.hidden_size
        
        # Freezing will be handled by LightningModule during training. For inference, it's irrelevant.
        
        self.text_type_embedding = nn.Embedding(2, 4)
        self.phase_embedding = nn.Embedding(num_phases, 64)

        self.initial_projection = nn.Linear(
            encoder_dim + 4 + 64,
            hidden_size
        )
        
        self.sequence_encoder = nn.GRU(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_gru_layers,
            dropout=dropout if num_gru_layers > 1 else 0,
            batch_first=False,
            bidirectional=False # Changed to unidirectional as per "boring GRU"
        )
        
        self.use_user_embeddings = use_user_embeddings
        if use_user_embeddings:
            self.user_stats_manager = user_stats_manager
            self.user_specific_embeddings = nn.Embedding(num_users + 1, 24) # Changed from hidden_size to 24
            nn.init.normal_(self.user_specific_embeddings.weight, mean=0, std=0.02)

            self.user_global_embedding = nn.Parameter(torch.randn(24) * 0.02) # Changed from hidden_size to 24

            self.user_gate_nn = nn.Sequential(
                nn.Linear(3, 16),
                nn.ReLU(), # Added ReLU for consistency with temporal_affect_model
                nn.Linear(16, 1), # Hidden: 16
                nn.Sigmoid()
            )

            self.user_projection = nn.Linear(hidden_size + 24, hidden_size) # Adjusted input dim
        else:
            self.user_projection = nn.Linear(hidden_size, hidden_size)
        
        # Prediction heads for Subtask 1 (Ordinal Classification)
        self.valence_bins = valence_bins if valence_bins is not None else torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
        self.arousal_bins = arousal_bins if arousal_bins is not None else torch.tensor([0.0, 1.0, 2.0])

        self.valence_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, len(self.valence_bins) - 1) # Output logits for C-1 thresholds
        )
        
        self.arousal_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, len(self.arousal_bins) - 1) # Output logits for C-1 thresholds
        )
        
        self.dropout = nn.Dropout(dropout)
        self.user_id_to_idx = {}
    
    def update_user_mapping(self, user_ids: list):
        """Update user ID to index mapping"""
        for user_id in user_ids:
            if user_id not in self.user_id_to_idx:
                self.user_id_to_idx[user_id] = len(self.user_id_to_idx)
    
    def get_gated_user_embedding(self, user_ids: list) -> torch.Tensor:
        batch_size = len(user_ids)
        gated_user_embeddings = torch.zeros(batch_size, self.user_specific_embeddings.embedding_dim, device=self.user_specific_embeddings.weight.device)

        for i, user_id in enumerate(user_ids):
            if self.user_stats_manager:
                user_stats_tensor = torch.tensor(
                    self.user_stats_manager.get_user_stats(user_id),
                    dtype=torch.float, device=self.user_specific_embeddings.weight.device
                )
            else:
                user_stats_tensor = torch.zeros(3, dtype=torch.float, device=self.user_specific_embeddings.weight.device)
                
            g_u = self.user_gate_nn(user_stats_tensor.unsqueeze(0)).squeeze(0)

            user_idx = self.user_id_to_idx.get(user_id, len(self.user_id_to_idx))
            e_specific = self.user_specific_embeddings(torch.tensor(user_idx, device=user_stats_tensor.device))
            e_global = self.user_global_embedding

            gated_user_embeddings[i] = g_u * e_specific + (1 - g_u) * e_global
        return gated_user_embeddings

    def encode_texts(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        is_words: torch.Tensor,
        collection_phase: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        batch_size, seq_len, max_word_tokens = input_ids.shape
        
        input_ids_flat = input_ids.view(-1, max_word_tokens)
        attention_mask_flat = attention_mask.view(-1, max_word_tokens)
        
        text_outputs = self.text_encoder(
            input_ids=input_ids_flat,
            attention_mask=attention_mask_flat
        )
        
        text_embeddings = torch.zeros(batch_size * seq_len, self.text_encoder_config.hidden_size, device=input_ids.device)

        essay_indices = (is_words.view(-1) == 0).nonzero(as_tuple=True)[0]
        if len(essay_indices) > 0:
            if hasattr(text_outputs, 'pooler_output') and text_outputs.pooler_output is not None:
                text_embeddings[essay_indices] = text_outputs.pooler_output[essay_indices]
            else:
                hidden_states_essays = text_outputs.last_hidden_state[essay_indices]
                attention_mask_essays = attention_mask_flat[essay_indices]
                sum_embeddings = (hidden_states_essays * attention_mask_essays.unsqueeze(-1)).sum(1)
                num_tokens = attention_mask_essays.sum(-1, keepdim=True).clamp(min=1e-9)
                text_embeddings[essay_indices] = sum_embeddings / num_tokens
        
        word_indices = (is_words.view(-1) == 1).nonzero(as_tuple=True)[0]
        if len(word_indices) > 0:
            hidden_states_words = text_outputs.last_hidden_state[word_indices]
            attention_mask_words = attention_mask_flat[word_indices]
            
            sum_embeddings = (hidden_states_words * attention_mask_words.unsqueeze(-1)).sum(1)
            num_tokens = attention_mask_words.sum(-1, keepdim=True).clamp(min=1e-9)
            text_embeddings[word_indices] = sum_embeddings / num_tokens

        text_embeddings = text_embeddings.view(batch_size, seq_len, -1)
        
        type_embeddings = self.text_type_embedding(is_words.long())
        
        if collection_phase is not None:
            phase_embeddings = self.phase_embedding(collection_phase.long())
        else:
            phase_embeddings = self.phase_embedding(torch.zeros_like(is_words, dtype=torch.long))
        
        combined_embeddings = torch.cat([
            text_embeddings,
            type_embeddings,
            phase_embeddings
        ], dim=-1)
        
        projected = self.initial_projection(combined_embeddings)
        
        return projected
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        is_words: torch.Tensor,
        user_ids: list,
        collection_phase: Optional[torch.Tensor] = None,
        return_sequences: bool = True
    ) -> Dict[str, torch.Tensor]:
        batch_size, seq_len = input_ids.shape[:2]
        
        core_embeddings = self.encode_texts(
            input_ids, attention_mask, is_words, collection_phase
        ) 
        
        lstm_input_embeddings = core_embeddings.transpose(0, 1) # Transpose for GRU
        
        gru_outputs, _ = self.sequence_encoder(lstm_input_embeddings) # GRU has single output
        
        sequence_representation = gru_outputs.transpose(0, 1) # Transpose back to (batch_size, seq_len, hidden_size)

        if self.use_user_embeddings:
            gated_user_embs = self.get_gated_user_embedding(user_ids)
            
            if return_sequences:
                gated_user_embs_expanded = gated_user_embs.unsqueeze(1).expand(-1, seq_len, -1)
                combined = torch.cat([sequence_representation, gated_user_embs_expanded], dim=-1)
            else:
                final_sequence_rep = sequence_representation[:, -1, :]
                combined = torch.cat([final_sequence_rep, gated_user_embs], dim=-1)
        else:
            combined = sequence_representation if return_sequences else sequence_representation[:, -1, :]
        
        projected = self.user_projection(combined)
        projected = self.dropout(projected)
        
        result = {}
        if return_sequences:
            valence_logits = self.valence_head(projected)
            arousal_logits = self.arousal_head(projected)
            result['valence_logits'] = valence_logits
            result['arousal_logits'] = arousal_logits
        
        result['final_sequence_representation'] = projected
        
        return result


class EcologicalAffectPredictor(nn.Module):
    """
    Main model wrapper for all subtasks
    """
    
    def __init__(
        self,
        model_name: str = "roberta-large",
        hidden_size: int = 384,
        num_users: int = 1000,
        user_stats_manager=None,
        valence_bins: Optional[torch.Tensor] = None, # Added
        arousal_bins: Optional[torch.Tensor] = None, # Added
        **kwargs
    ):
        super().__init__()
        
        self.encoder = HierarchicalTemporalEncoder(
            model_name=model_name,
            hidden_size=hidden_size,
            num_users=num_users,
            user_stats_manager=user_stats_manager,
            valence_bins=valence_bins, # Pass to encoder
            arousal_bins=arousal_bins, # Pass to encoder
            **kwargs
        )
        
        self_subtask2a_dropout = kwargs.get('dropout', 0.1)

        # Subtask 2A: State Change Delta Head (zero-inflated)
        self.subtask2a_delta_head = nn.ModuleDict({
            'change_detector': nn.Sequential(
                nn.Linear(hidden_size, hidden_size // 2),
                nn.ReLU(),
                nn.Dropout(self_subtask2a_dropout),
                nn.Linear(hidden_size // 2, 1) # Output logit for binary classification
            ),
            'delta_magnitude': nn.Sequential(
                nn.Linear(hidden_size + 3, hidden_size // 2), # Input: encoder output + [novelty (text, lexical), extremeness]
                nn.ReLU(),
                nn.Dropout(self_subtask2a_dropout),
                nn.Linear(hidden_size // 2, 2) # Signed Delta: valence_delta, arousal_delta
            ),
            'inertia_gate': nn.Sequential(
                nn.Linear(3, 16), # Input: text novelty, lexical novelty, prev emotional extremeness
                nn.ReLU(), # Added ReLU for consistency with temporal_affect_model
                nn.Linear(16, 1), # Hidden: 16
                nn.Sigmoid() # Gate strength for inertia (0=no inertia, 1=full inertia)
            )
        })

        # Subtask 2B: Dispositional Change Head
        self.subtask2b_disposition_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(kwargs.get('dropout', 0.1)),
            nn.Linear(hidden_size // 2, 2) # disposition_change_valence, disposition_change_arousal
        )
        
    def forward_subtask1(self, batch: Dict) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass for Subtask 1: Longitudinal assessment"""
        user_ids_list = batch['user_id'] if isinstance(batch['user_id'], list) else batch['user_id'].tolist()

        final_sequence_representation = self.encoder(
            input_ids=batch['input_ids'],
            attention_mask=batch['attention_mask'],
            is_words=batch['is_words'],
            user_ids=user_ids_list,
            collection_phase=batch.get('collection_phase'),
            return_sequences=True
        )['final_sequence_representation']
        
        valence_logits = self.encoder.valence_head(final_sequence_representation)
        arousal_logits = self.encoder.arousal_head(final_sequence_representation)
        
        return valence_logits, arousal_logits
        
    def forward_subtask2a(self, batch: Dict, timesteps_since_start: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Forward pass for Subtask 2A: State change prediction (predict delta directly)
        Incorporates Zero-Inflated Delta Model with dynamic inertia.
        """
        user_ids_list = batch['user_id'] if isinstance(batch['user_id'], list) else batch['user_id'].tolist()

        outputs_t = self.encoder(
            input_ids=batch['input_ids'],
            attention_mask=batch['attention_mask'],
            is_words=batch['is_words'],
            user_ids=user_ids_list,
            collection_phase=batch.get('collection_phase'),
            return_sequences=False
        )['final_sequence_representation']
        
        p_change_logits = self.subtask2a_delta_head['change_detector'](outputs_t).squeeze(-1)

        # Compute novelty features and extremeness features for the inertia gate
        # These are mock/placeholder values for now, needs real implementation.
        # For actual use, these would be computed based on the batch data (e.g., text content, previous VA states).
        # Assuming batch also contains prev_valence and prev_arousal for computing extremeness.
        # For novelty, we'd need a mechanism to compare current text to recent texts in the timeline.
        
        # Mocking for now based on the spec
        text_novelty = torch.rand(outputs_t.shape[0], 1, device=outputs_t.device) # Placeholder for text novelty
        lexical_novelty = torch.rand(outputs_t.shape[0], 1, device=outputs_t.device) # Placeholder for lexical novelty
        # Placeholder for previous emotional extremeness (e.g., abs(prev_v) + abs(prev_a))
        # Assuming prev_valence and prev_arousal are available in the batch
        # For the mock, we generate random values.
        prev_extremeness = torch.rand(outputs_t.shape[0], 1, device=outputs_t.device) 

        gate_input_features = torch.cat([text_novelty, lexical_novelty, prev_extremeness], dim=-1)

        # Early-Timestep Stability (Novelty Guardrail)
        inertia_strength = self.subtask2a_delta_head['inertia_gate'](gate_input_features)
        if timesteps_since_start is not None:
            early_timesteps_mask = (timesteps_since_start < 3).unsqueeze(-1).to(outputs_t.device) # For first 2 timesteps (0-indexed 0,1,2 for <3)
            # When early_timesteps_mask is True, inertia_strength is forced to 1 (full inertia/no change).
            inertia_strength = torch.where(early_timesteps_mask, torch.ones_like(inertia_strength), inertia_strength)
        
        magnitude_input_features = torch.cat([outputs_t, text_novelty, lexical_novelty, prev_extremeness], dim=-1)
        delta_magnitude = self.subtask2a_delta_head['delta_magnitude'](magnitude_input_features)
        
        # Apply inertia: Δ̂_final = (1 - inertia_strength) * Δ̂_magnitude
        final_delta_valence = delta_magnitude[:, 0] * (1 - inertia_strength.squeeze(-1))
        final_delta_arousal = delta_magnitude[:, 1] * (1 - inertia_strength.squeeze(-1))

        return {
            'valence_change': final_delta_valence,
            'arousal_change': final_delta_arousal,
            'p_change_logits': p_change_logits
        }
    
    def forward_subtask2b(self, batch: Dict) -> Dict[str, torch.Tensor]:
        user_ids_list = batch['user_id'] if isinstance(batch['user_id'], list) else batch['user_id'].tolist()

        outputs_seq_rep = self.encoder(
            input_ids=batch['input_ids'],
            attention_mask=batch['attention_mask'],
            is_words=batch['is_words'],
            user_ids=user_ids_list,
            collection_phase=batch.get('collection_phase'),
            return_sequences=False
        )['final_sequence_representation']
        
        disposition_change_preds = self.subtask2b_disposition_head(outputs_seq_rep)
        
        return {
            'disposition_change_valence': disposition_change_preds[:, 0],
            'disposition_change_arousal': disposition_change_preds[:, 1]
        }


class EcologicalAffectPredictorInference(EcologicalAffectPredictor):
    """
    Wrapper for EcologicalAffectPredictor to handle inference-specific logic.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Ensure valence_bins and arousal_bins are accessible from the encoder
        self.valence_bins = self.encoder.valence_bins
        self.arousal_bins = self.encoder.arousal_bins
        
    def _convert_ordinal_logits_to_score(self, logits: torch.Tensor, ordinal_bins: torch.Tensor) -> torch.Tensor:
        """Converts ordinal logits to expected numerical score."""
        probabilities = torch.sigmoid(logits) # Probabilities P(target > bin_threshold)
        
        # Add 0.0 and 1.0 to probabilities to represent P(target > -inf) = 1 and P(target > +inf) = 0
        expanded_probabilities = torch.cat([torch.ones_like(probabilities[..., :1]), probabilities, torch.zeros_like(probabilities[..., :1])], dim=-1)
        
        # P(target = bin_i)
        class_probabilities = expanded_probabilities[..., :-1] - expanded_probabilities[..., 1:]
        
        # Expected value
        # Ensure ordinal_bins is on the correct device
        ordinal_bins = ordinal_bins.to(logits.device)
        predicted_scores = (class_probabilities * ordinal_bins).sum(dim=-1)
        return predicted_scores

    def predict_subtask1(self, batch: Dict) -> Tuple[torch.Tensor, torch.Tensor]:
        valence_logits, arousal_logits = self.forward_subtask1(batch)
        valence_pred = self._convert_ordinal_logits_to_score(valence_logits, self.valence_bins)
        arousal_pred = self._convert_ordinal_logits_to_score(arousal_logits, self.arousal_bins)
        return valence_pred, arousal_pred
    
    def predict_subtask2a(self, batch: Dict, timesteps_since_start: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        return self.forward_subtask2a(batch, timesteps_since_start=timesteps_since_start)

    def predict_subtask2b(self, batch: Dict) -> Dict[str, torch.Tensor]:
        return self.forward_subtask2b(batch)


class EcologicalDataProcessor:
    """
    A minimal data processor that mirrors the tokenization and sequence creation
    of the training data pipeline, without augmentation or scaling.
    This is used for inference to ensure consistency.
    """
    def __init__(self, model_name: str = "roberta-large", max_length: int = 512):
        self.tokenizer = RobertaTokenizer.from_pretrained(model_name)
        self.max_length = max_length

    def encode_text(self, texts: List[str], is_words_flags: List[bool]) -> Dict[str, torch.Tensor]:
        encoded_texts = []
        attention_masks = []
        
        for text, is_words in zip(texts, is_words_flags):
            if is_words:
                processed_text = f"[FEELINGS] {text}"
            else:
                processed_text = f"[ESSAY] {text}"
            
            encoding = self.tokenizer(
                processed_text,
                max_length=self.max_length,
                padding='max_length',
                truncation=True,
                return_tensors='pt'
            )
            encoded_texts.append(encoding['input_ids'].squeeze())
            attention_masks.append(encoding['attention_mask'].squeeze())
        
        return {
            'input_ids': torch.stack(encoded_texts),
            'attention_mask': torch.stack(attention_masks),
        }

    def create_user_sequences(self, df: pd.DataFrame) -> Dict:
        """
        Create user-based sequences for temporal modeling for inference.
        Assumes df is already sorted by user_id and timestamp.
        """
        sequences = {}
        for user_id in df['user_id'].unique():
            user_data = df[df['user_id'] == user_id].copy()
            
            text_encoding = self.encode_text(
                user_data['text'].tolist(),
                user_data['is_words'].tolist()
            )
            
            # Ensure is_words is float for model input
            is_words_tensor = torch.tensor(user_data['is_words'].tolist(), dtype=torch.float32)

            # Convert timestamp to a numerical format if needed by the model
            timestamps = torch.tensor(user_data['timestamp'].astype(np.int64) // 10**9, dtype=torch.long)
            
            sequence_data = {
                'user_id': user_id,
                'text_ids': user_data['text_id'].tolist(),
                'input_ids': text_encoding['input_ids'],
                'attention_mask': text_encoding['attention_mask'],
                'is_words': is_words_tensor,
                'timestamps': timestamps,
                'sequence_length': len(user_data),
                'collection_phase': torch.tensor(user_data['collection_phase'].values, dtype=torch.long),
                'sequence_position': torch.tensor(user_data['sequence_position'].values, dtype=torch.long)
            }
            sequences[user_id] = sequence_data
        return sequences

class UserStatsManager:
    """Mock UserStatsManager for inference, returns default zeros."""
    # In a real scenario, this should load saved user stats from training if available.
    def get_user_stats(self, user_id):
        # Default stats for inference if not loaded from training
        return [0.0, 0.0, 0.0]


class InferenceDataset(torch.utils.data.Dataset):
    """Dataset for inference"""
    def __init__(self, sequences: Dict):
        self.sequences = sequences
        self.user_ids = list(sequences.keys())

    def __len__(self):
        return len(self.user_ids)

    def __getitem__(self, idx):
        user_id = self.user_ids[idx]
        return self.sequences[user_id]

def inference_collate_fn(batch_list: List[Dict]) -> Dict:
    """Collate function for inference batches."""
    max_seq_len = max([item['input_ids'].size(0) for item in batch_list])
    max_word_tokens = batch_list[0]['input_ids'].size(1)

    input_ids = torch.zeros(len(batch_list), max_seq_len, max_word_tokens, dtype=torch.long)
    attention_mask = torch.zeros(len(batch_list), max_seq_len, max_word_tokens, dtype=torch.long)
    is_words = torch.zeros(len(batch_list), max_seq_len, dtype=torch.float32)
    collection_phase = torch.zeros(len(batch_list), max_seq_len, dtype=torch.long)
    sequence_position = torch.zeros(len(batch_list), max_seq_len, dtype=torch.long)

    user_ids = []
    text_ids_list = []
    seq_lengths = []

    for i, item in enumerate(batch_list):
        seq_len = item['sequence_length']
        input_ids[i, :seq_len] = item['input_ids']
        attention_mask[i, :seq_len] = item['attention_mask']
        is_words[i, :seq_len] = item['is_words']
        collection_phase[i, :seq_len] = item['collection_phase']
        sequence_position[i, :seq_len] = item['sequence_position']

        user_ids.append(item['user_id'])
        text_ids_list.append(item['text_ids'])
        seq_lengths.append(seq_len)

    return {
        'input_ids': input_ids,
        'attention_mask': attention_mask,
        'is_words': is_words,
        'collection_phase': collection_phase,
        'user_id': user_ids,
        'text_ids': text_ids_list,
        'sequence_lengths': torch.tensor(seq_lengths),
        'sequence_position': sequence_position # Added sequence_position
    }


class EcologicalAffectPredictorCLI:
    def __init__(self, model_path: str, model_name: str = "roberta-large", hidden_size: int = 384):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Using device: {self.device}")

        # Initialize model architecture matching training
        # For inference, UserStatsManager can be a mock object if not loaded from checkpoint state
        user_stats_manager = UserStatsManager() 
        # Dummy bins for initialization; real bins will be loaded with state_dict
        dummy_valence_bins = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
        dummy_arousal_bins = torch.tensor([0.0, 1.0, 2.0])

        self.model = EcologicalAffectPredictorInference(
            model_name=model_name, 
            hidden_size=hidden_size, 
            num_users=200, # A safe estimate or load from checkpoint.
            user_stats_manager=user_stats_manager,
            valence_bins=dummy_valence_bins, # Pass dummy bins
            arousal_bins=dummy_arousal_bins # Pass dummy bins
        ).to(self.device)

        # Load weights from checkpoint
        # Assuming the model_path is a .ckpt from Lightning, which contains state_dict under 'state_dict'
        checkpoint = torch.load(model_path, map_location=self.device)
        # Handle Lightning's 'state_dict' prefix if model was wrapped
        model_state_dict = {k.replace('model.', ''): v for k, v in checkpoint['state_dict'].items()}
        self.model.load_state_dict(model_state_dict, strict=True)
        self.model.eval()

        self.data_processor = EcologicalDataProcessor(model_name=model_name)

    def predict(self, test_df: pd.DataFrame, batch_size: int = 4) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        test_df['timestamp'] = pd.to_datetime(test_df['timestamp'])
        test_df = test_df.sort_values(['user_id', 'timestamp']).reset_index(drop=True)
        test_df['sequence_position'] = test_df.groupby('user_id').cumcount()

        # Add dummy collection_phase if missing from test data
        if 'collection_phase' not in test_df.columns:
            test_df['collection_phase'] = 1 # Default to phase 1

        sequences = self.data_processor.create_user_sequences(test_df)
        dataloader = DataLoader(
            InferenceDataset(sequences),
            batch_size=batch_size,
            shuffle=False,
            collate_fn=inference_collate_fn,
            num_workers=os.cpu_count() // 2 or 1
        )

        all_s1_preds = []
        all_s1_text_ids = []
        all_s2a_preds = []
        all_s2a_user_ids = []
        all_s2b_preds = []
        all_s2b_user_ids = []

        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Generating predictions"):
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                         for k, v in batch.items() if k not in ['user_id', 'text_ids']} # Keep original user_id and text_ids

                # Subtask 1 Predictions
                valence_pred_s1, arousal_pred_s1 = self.model.predict_subtask1(batch)
                
                for i in range(len(batch['user_id'])):
                    seq_len = batch['sequence_lengths'][i].item()
                    user_text_ids = dataloader.dataset.sequences[batch['user_id'][i]]['text_ids']

                    for j in range(seq_len):
                        all_s1_preds.append({
                            'text_id': user_text_ids[j],
                            'pred_valence': valence_pred_s1[i, j].item(),
                            'pred_arousal': arousal_pred_s1[i, j].item()
                        })

                # Subtask 2A Predictions (only predict for the last item in sequence)
                timesteps_since_start = batch['sequence_position'][:, -1] # Last sequence position
                outputs_s2a = self.model.predict_subtask2a(batch, timesteps_since_start=timesteps_since_start)
                
                for i in range(len(batch['user_id'])):
                    user_id = batch['user_id'][i]
                    all_s2a_preds.append({
                        'user_id': user_id,
                        'pred_state_change_valence': outputs_s2a['valence_change'][i].item(),
                        'pred_state_change_arousal': outputs_s2a['arousal_change'][i].item()
                    })

                # Subtask 2B Predictions
                outputs_s2b = self.model.predict_subtask2b(batch)

                for i in range(len(batch['user_id'])):
                    user_id = batch['user_id'][i]
                    all_s2b_preds.append({
                        'user_id': user_id,
                        'disposition_change_valence': outputs_s2b['disposition_change_valence'][i].item(),
                        'disposition_change_arousal': outputs_s2b['disposition_change_arousal'][i].item()
                    })


        pred_subtask1_df = pd.DataFrame(all_s1_preds)
        pred_subtask2a_df = pd.DataFrame(all_s2a_preds)
        pred_subtask2b_df = pd.DataFrame(all_s2b_preds)

        # Ensure unique user_id for subtask2a_df and subtask2b_df
        pred_subtask2a_df = pred_subtask2a_df.drop_duplicates(subset=['user_id'], keep='last')
        pred_subtask2b_df = pred_subtask2b_df.drop_duplicates(subset=['user_id'], keep='last')

        return pred_subtask1_df, pred_subtask2a_df, pred_subtask2b_df

    def generate_submission_files(self, test_df: pd.DataFrame, output_dir: str = "inference_submissions") -> Dict[str, str]:
        os.makedirs(output_dir, exist_ok=True)

        pred_subtask1, pred_subtask2a, pred_subtask2b = self.predict(test_df)

        subtask1_path = os.path.join(output_dir, "pred_subtask1.csv")
        subtask2a_path = os.path.join(output_dir, "pred_subtask2a.csv")
        subtask2b_path = os.path.join(output_dir, "pred_subtask2b.csv")

        pred_subtask1.to_csv(subtask1_path, index=False)
        pred_subtask2a.to_csv(subtask2a_path, index=False)
        pred_subtask2b.to_csv(subtask2b_path, index=False)

        # Create a zip file for submission
        zip_filename = os.path.join(output_dir, f"submission_{datetime.now().strftime('%Y%m%d_%H%M%S')}.zip")
        with zipfile.ZipFile(zip_filename, 'w') as zf:
            zf.write(subtask1_path, os.path.basename(subtask1_path))
            zf.write(subtask2a_path, os.path.basename(subtask2a_path))
            zf.write(subtask2b_path, os.path.basename(subtask2b_path))

        logger.info(f"Submission files generated: {subtask1_path}, {subtask2a_path}, {subtask2b_path}")
        logger.info(f"Submission zip created: {zip_filename}")
        
        return {
            'subtask1': subtask1_path,
            'subtask2a': subtask2a_path,
            'subtask2b': subtask2b_path,
            'zip_file': zip_filename
        }

def validate_submission_format(pred_subtask1: pd.DataFrame, pred_subtask2a: pd.DataFrame, pred_subtask2b: pd.DataFrame) -> bool:
    """
    Validates the format of the submission DataFrames.
    """
    is_valid = True

    # Validate Subtask 1
    if not all(col in pred_subtask1.columns for col in ['text_id', 'pred_valence', 'pred_arousal']):
        logger.error("Subtask 1 submission missing required columns.")
        is_valid = False
    if pred_subtask1['text_id'].duplicated().any():
        logger.error("Subtask 1 submission contains duplicate text_ids.")
        is_valid = False
    
    # Validate Subtask 2A
    if not all(col in pred_subtask2a.columns for col in ['user_id', 'pred_state_change_valence', 'pred_state_change_arousal']):
        logger.error("Subtask 2A submission missing required columns.")
        is_valid = False
    if pred_subtask2a['user_id'].duplicated().any():
        logger.error("Subtask 2A submission contains duplicate user_ids.")
        is_valid = False

    # Validate Subtask 2B
    if not all(col in pred_subtask2b.columns for col in ['user_id', 'disposition_change_valence', 'disposition_change_arousal']):
        logger.error("Subtask 2B submission missing required columns.")
        is_valid = False
    if pred_subtask2b['user_id'].duplicated().any():
        logger.error("Subtask 2B submission contains duplicate user_ids.")
        is_valid = False
    
    # Check prediction ranges (example: based on typical valence/arousal scales)
    for df, cols in [(pred_subtask1, ['pred_valence', 'pred_arousal']),
                     (pred_subtask2a, ['pred_state_change_valence', 'pred_state_change_arousal']),
                     (pred_subtask2b, ['disposition_change_valence', 'disposition_change_arousal'])]:
        for col in cols:
            if df[col].isnull().any():
                logger.error(f"Column '{col}' in {df.name} contains NaN values.")
                is_valid = False
            if df[col].isin([np.inf, -np.inf]).any().any():
                 logger.error(f"Column '{col}' in {df.name} contains Inf values.")
                 is_valid = False

    logger.info(f"Submission format validation: {'Passed' if is_valid else 'Failed'}")
    return is_valid


if __name__ == "__main__":
    # Example usage (assuming a trained model checkpoint exists)
    MODEL_CHECKPOINT_PATH = "models/best_model_semeval2026.ckpt" # Update with your checkpoint path
    TEST_DATA_PATH = "data/train_subtask1.csv" # Use train data for testing inference pipeline; replace with actual test data
    
    if not os.path.exists(MODEL_CHECKPOINT_PATH):
        logger.error(f"Model checkpoint not found at {MODEL_CHECKPOINT_PATH}. Please train the model first.")
    else:
        logger.info(f"Loading model from {MODEL_CHECKPOINT_PATH}")
        predictor = EcologicalAffectPredictorCLI(model_path=MODEL_CHECKPOINT_PATH)

        # Load test data (ensure it has the same preprocessing steps as training)
        test_df = pd.read_csv(TEST_DATA_PATH)
        test_df['text_length'] = test_df['text'].str.len()
        test_df['timestamp'] = pd.to_datetime(test_df['timestamp'])
        test_df = test_df.sort_values(['user_id', 'timestamp']).reset_index(drop=True)
        test_df['sequence_position'] = test_df.groupby('user_id').cumcount()
        if 'collection_phase' not in test_df.columns:
            test_df['collection_phase'] = 1 # Default to phase 1
        
        submission_paths = predictor.generate_submission_files(test_df)
        
        # Optional: Validate generated submission files
        # pred_s1 = pd.read_csv(submission_paths['subtask1'])
        # pred_s2a = pd.read_csv(submission_paths['subtask2a'])
        # pred_s2b = pd.read_csv(submission_paths['subtask2b'])
        # validate_submission_format(pred_s1, pred_s2a, pred_s2b)