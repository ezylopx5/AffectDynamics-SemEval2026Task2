import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import pandas as pd
import numpy as np
from transformers import RobertaTokenizer, AutoModel, AutoConfig
from tqdm import tqdm
import zipfile
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import logging
from collections import defaultdict
import math
from scipy.stats import pearsonr
import lightning as L


logger = logging.getLogger(__name__)

# ============================================================================
# Core Model Architecture (RoBERTa-based)
# Taken from src/temporal_affect_model.py
# ============================================================================

class PositionalEncoding(nn.Module):
    """Positional encoding for temporal sequences"""
    
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: (seq_len, batch_size, d_model)
        return x + self.pe[:x.size(0), :].unsqueeze(1)

class TemporalAttention(nn.Module):
    """Temporal attention mechanism to weight recent texts more heavily"""
    def __init__(self, hidden_dim: int, num_heads: int = 8):
        super().__init__()
        # MultiheadAttention expects (seq_len, batch_size, embed_dim)
        self.attention = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads, batch_first=False)
        self.linear_out = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # query, key, value: (seq_len, batch_size, hidden_dim)
        attn_output, _ = self.attention(query, key, value, key_padding_mask=key_padding_mask)
        attn_output = self.norm(attn_output + query) # Add and norm (residual connection)
        return self.linear_out(attn_output)


class HierarchicalTemporalEncoder(nn.Module):
    """
    Hierarchical model for temporal affect prediction
    Level 1: Text encoding (essays vs feeling words)
    Level 2: User sequence modeling with LSTM/GRU
    Level 3: Affect prediction with personalization
    """
    
    def __init__(
        self,
        model_name: str = "roberta-large",
        hidden_size: int = 384, # UPDATED: From 256 to 384
        num_lstm_layers: int = 2,
        dropout: float = 0.1,
        num_users: int = 1000,  # Will be updated based on data
        use_user_embeddings: bool = True,
        num_attention_heads: int = 8,
        num_phases: int = 8, # Added for collection phase
        user_stats_manager=None # For gated user conditioning
    ):
        super().__init__()
        
        # Text encoder
        self.text_encoder = AutoModel.from_pretrained(model_name)
        self.text_encoder_config = AutoConfig.from_pretrained(model_name)
        encoder_dim = self.text_encoder_config.hidden_size
        
        # Freeze early layers to prevent overfitting on small dataset
        for param in list(self.text_encoder.parameters())[:int(len(list(self.text_encoder.parameters())) * 0.7)]:
            param.requires_grad = False
        
        # Text type embeddings (essays vs feeling words)
        self.text_type_embedding = nn.Embedding(2, 128) # Updated dim from 64 to 128
        
        # Collection phase embeddings
        self.phase_embedding = nn.Embedding(num_phases, 64) # Added num_phases

        # Projection layer - this will be the input dimension after combining text, type, and phase embeddings
        self.initial_projection = nn.Linear(
            encoder_dim + 128 + 64, # text + type + phase embeddings (updated type dim)
            hidden_size
        )
        
        # Temporal positional encoding
        self.pos_encoding = PositionalEncoding(hidden_size)
        
        # Sequence encoder (for dynamic user state)
        self.sequence_encoder = nn.LSTM(
            input_size=hidden_size, # Input to LSTM is the output of initial_projection
            hidden_size=hidden_size,
            num_layers=num_lstm_layers, # Corrected num_lstm_layers to num_layers
            dropout=dropout if num_lstm_layers > 1 else 0,
            batch_first=False, # MultiheadAttention and PositionalEncoding work with (seq_len, batch_size, ...)
            bidirectional=True
        )
        
        # Temporal Attention after LSTM outputs
        self.temporal_attention = TemporalAttention(hidden_dim=hidden_size * 2, num_heads=num_attention_heads)
        
        # User embeddings for personalization (Global user embedding)
        self.use_user_embeddings = use_user_embeddings
        if use_user_embeddings:
            # Gated user conditioning
            self.user_stats_manager = user_stats_manager # To get user-specific stats
            # e_specific = learned user embedding
            self.user_specific_embeddings = nn.Embedding(num_users + 1, hidden_size) # +1 for unknown users
            # e_global = shared fallback embedding
            self.user_global_embedding = nn.Parameter(torch.randn(hidden_size)) # Learned global embedding

            # Gate for user conditioning: g(u)
            # Input to gate: #samples, timeline length, entropy of past VA
            self.user_gate_nn = nn.Sequential(
                nn.Linear(3, 32), # Assuming 3 user stats: num_samples, timeline_len, va_entropy
                nn.ReLU(),
                nn.Linear(32, 1),
                nn.Sigmoid() # Gate should be between 0 and 1
            )

            # Input to user_projection: LSTM output (bidirectional) + (gated user embedding)
            self.user_projection = nn.Linear(hidden_size * 2 + hidden_size, hidden_size) # hidden_size for gated user emb
        else:
            self.user_projection = nn.Linear(hidden_size * 2, hidden_size)
        
        # Output heads (these are for the base model, before dual heads/enhancements)
        self.valence_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1)
        )
        
        self.arousal_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1)
        )
        
        # For change prediction (Subtask 2)
        self.change_predictor = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 2)  # valence_change, arousal_change
        )
        
        self.dropout = nn.Dropout(dropout)
        self.user_id_to_idx = {}  # Will be populated during training
        # Store user statistics to be accessed by user_gate_nn
        self.registered_user_stats = {} # {user_id: [num_samples, timeline_len, va_entropy]}
    
    def update_user_mapping(self, user_ids: list):
        """Update user ID to index mapping"""
        for user_id in user_ids:
            if user_id not in self.user_id_to_idx:
                self.user_id_to_idx[user_id] = len(self.user_id_to_idx)
    
    def get_gated_user_embedding(self, user_ids: list) -> torch.Tensor:
        batch_size = len(user_ids)
        gated_user_embeddings = torch.zeros(batch_size, self.user_specific_embeddings.embedding_dim, device=self.user_specific_embeddings.weight.device)

        for i, user_id in enumerate(user_ids):
            # Retrieve user statistics
            # For new users, or in validation, user_stats_manager might not have the user.
            # Provide default values (e.g., 0 for stats, leading to e_global)
            user_stats_tensor = torch.tensor(
                self.user_stats_manager.get_user_stats(user_id) if self.user_stats_manager else [0.0, 0.0, 0.0],
                dtype=torch.float, device=self.user_specific_embeddings.weight.device
            )
            g_u = self.user_gate_nn(user_stats_tensor.unsqueeze(0)).squeeze(0)

            user_idx = self.user_id_to_idx.get(user_id, len(self.user_id_to_idx)) # Use last embedding for unknown
            e_specific = self.user_specific_embeddings(torch.tensor(user_idx, device=user_stats_tensor.device))
            e_global = self.user_global_embedding

            gated_user_embeddings[i] = g_u * e_specific + (1 - g_u) * e_global
        return gated_user_embeddings


    def encode_texts(
        self,
        input_ids: torch.Tensor, # (batch_size, seq_len, max_word_tokens)
        attention_mask: torch.Tensor, # (batch_size, seq_len, max_word_tokens)
        is_words: torch.Tensor, # (batch_size, seq_len)
        collection_phase: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Encode individual texts with special handling for essays vs feeling words
        """
        batch_size, seq_len, max_word_tokens = input_ids.shape
        
        # Reshape for batch processing by text_encoder
        input_ids_flat = input_ids.view(-1, max_word_tokens) # (batch_size * seq_len, max_word_tokens)
        attention_mask_flat = attention_mask.view(-1, max_word_tokens) # (batch_size * seq_len, max_word_tokens)
        
        text_outputs = self.text_encoder(
            input_ids=input_ids_flat,
            attention_mask=attention_mask_flat
        )
        
        # Use pooled output or mean of last hidden states
        # Dynamic strategy for essays vs. feeling words
        text_embeddings = torch.zeros(batch_size * seq_len, self.text_encoder_config.hidden_size, device=input_ids.device)

        # Process essays (is_words == 0) - use [CLS] token output or mean pooling over sequence
        # Note: is_words is 0 for essays, 1 for words (float in dataset, long in embedding layer)
        essay_indices = (is_words.view(-1) == 0).nonzero(as_tuple=True)[0]
        if len(essay_indices) > 0:
            if hasattr(text_outputs, 'pooler_output') and text_outputs.pooler_output is not None:
                text_embeddings[essay_indices] = text_outputs.pooler_output[essay_indices]
            else:
                # Mean pooling over non-padded tokens for essays
                hidden_states_essays = text_outputs.last_hidden_state[essay_indices]
                attention_mask_essays = attention_mask_flat[essay_indices]
                sum_embeddings = (hidden_states_essays * attention_mask_essays.unsqueeze(-1)).sum(1)
                num_tokens = attention_mask_essays.sum(-1, keepdim=True).clamp(min=1e-9) # Avoid division by zero
                text_embeddings[essay_indices] = sum_embeddings / num_tokens
        
        # Process feeling words (is_words == 1) - use mean pooling over word embeddings
        # Since feeling words might not have a strong [CLS] concept, mean pooling is often better
        word_indices = (is_words.view(-1) == 1).nonzero(as_tuple=True)[0]
        if len(word_indices) > 0:
            hidden_states_words = text_outputs.last_hidden_state[word_indices]
            attention_mask_words = attention_mask_flat[word_indices]
            
            # Mean pooling over non-padded tokens for feeling words
            sum_embeddings = (hidden_states_words * attention_mask_words.unsqueeze(-1)).sum(1)
            num_tokens = attention_mask_words.sum(-1, keepdim=True).clamp(min=1e-9) # Avoid division by zero
            text_embeddings[word_indices] = sum_embeddings / num_tokens

        # Reshape back to (batch_size, seq_len, encoder_dim)
        text_embeddings = text_embeddings.view(batch_size, seq_len, -1)
        
        # Add text type embeddings
        # Ensure is_words is converted to long for embedding lookup if it's float
        type_embeddings = self.text_type_embedding(is_words.long())
        
        # Add collection phase embeddings
        if collection_phase is not None:
            # Ensure collection_phase is converted to long for embedding lookup
            phase_embeddings = self.phase_embedding(collection_phase.long())
        else:
            phase_embeddings = self.phase_embedding(torch.zeros_like(is_words, dtype=torch.long))
        
        # Concatenate all embeddings
        combined_embeddings = torch.cat([
            text_embeddings,
            type_embeddings,
            phase_embeddings
        ], dim=-1)
        
        # Project to hidden size
        projected = self.initial_projection(combined_embeddings)
        
        return projected
    
    def forward(
        self,
        input_ids: torch.Tensor, # (batch_size, seq_len, max_word_tokens)
        attention_mask: torch.Tensor, # (batch_size, seq_len, max_word_tokens)
        is_words: torch.Tensor, # (batch_size, seq_len)
        user_ids: list, # list of user_ids for the batch
        collection_phase: Optional[torch.Tensor] = None,
        return_sequences: bool = True,
        text_lengths: Optional[torch.Tensor] = None, # Added text_lengths
        timestamps: Optional[torch.Tensor] = None, # Added timestamps
        adaptive_length_encoder: Optional[nn.Module] = None, # Added
        temporal_context_encoder: Optional[nn.Module] = None # Added
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass for temporal affect prediction
        """
        batch_size, seq_len = input_ids.shape[:2]
        
        # Encode texts, text_type, and collection_phase
        # Output is (batch_size, seq_len, hidden_size)
        core_embeddings = self.encode_texts(
            input_ids, attention_mask, is_words, collection_phase
        ) 
        
        all_features = [core_embeddings]

        # Add text length embeddings if provided
        if text_lengths is not None and adaptive_length_encoder is not None:
            length_embeddings = adaptive_length_encoder(text_lengths) # (batch_size, seq_len, length_emb_dim)
            all_features.append(length_embeddings)

        # Add temporal context embeddings if provided
        if timestamps is not None and temporal_context_encoder is not None and collection_phase is not None:
            temporal_features = temporal_context_encoder(timestamps, collection_phase) # (batch_size, seq_len, temporal_emb_dim)
            all_features.append(temporal_features)

        # Concatenate all features to form the final input to the LSTM if extensions are used
        # Otherwise, just use core_embeddings
        if len(all_features) > 1:
            # Summing or concatenating these before LSTM depends on design.
            # The current setup implies core_embeddings goes into LSTM.
            # Let's create a combined feature vector that *could* go into the LSTM, if we adapted it.
            # But the request implies the additional features condition the final projection.
            # For now, let `core_embeddings` be the input to LSTM as per original.
            # The additional features are to be concatenated with the LSTM output later.
            pass # Keep core_embeddings as is for LSTM input here.

        # Transpose for PositionalEncoding and LSTM: (seq_len, batch_size, hidden_size)
        lstm_input_embeddings = core_embeddings.transpose(0, 1)
        
        # Add positional encoding
        lstm_input_embeddings = self.pos_encoding(lstm_input_embeddings)
        
        # LSTM encoding (outputs: (seq_len, batch_size, hidden_size * 2 for bidirectional))
        lstm_outputs, (hidden, cell) = self.sequence_encoder(lstm_input_embeddings)
        
        # Apply Temporal Attention (outputs: (seq_len, batch_size, hidden_size * 2))
        attn_output = self.temporal_attention(lstm_outputs, lstm_outputs, lstm_outputs)
        
        # Transpose back to (batch_size, seq_len, hidden_size * 2)
        sequence_representation = attn_output.transpose(0, 1)

        # Add global user embeddings (captures stable personality traits)
        if self.use_user_embeddings:
            gated_user_embs = self.get_gated_user_embedding(user_ids) # (batch_size, hidden_size)
            
            if return_sequences:
                # Expand gated user embedding to match sequence length
                gated_user_embs_expanded = gated_user_embs.unsqueeze(1).expand(-1, seq_len, -1)
                combined = torch.cat([sequence_representation, gated_user_embs_expanded], dim=-1)
            else:
                final_sequence_rep = sequence_representation[:, -1, :] # (batch_size, hidden_size * 2)
                combined = torch.cat([final_sequence_rep, gated_user_embs], dim=-1)
        else:
            combined = sequence_representation if return_sequences else sequence_representation[:, -1, :]
        
        # Project combined features
        projected = self.user_projection(combined)
        projected = self.dropout(projected) # (batch_size, seq_len, hidden_size) or (batch_size, hidden_size)
        
        result = {}
        if return_sequences:
            valence_pred = self.valence_head(projected).squeeze(-1)
            arousal_pred = self.arousal_head(projected).squeeze(-1)
            result['valence'] = valence_pred
            result['arousal'] = arousal_pred
        else:
            # For forecasting tasks, the change_predictor uses the final projected state
            changes = self.change_predictor(projected)
            result['valence_change'] = changes[:, 0]
            result['arousal_change'] = changes[:, 1]
        
        result['final_sequence_representation'] = projected # Can be used for further enhancements
        
        return result

class EcologicalAffectPredictor(nn.Module):
    """
    Main model wrapper for all subtasks
    """
    
    def __init__(
        self,
        model_name: str = "roberta-large",
        hidden_size: int = 384, # UPDATED: to 384
        num_users: int = 1000,
        user_stats_manager=None, # For gated user conditioning
        **kwargs
    ):
        super().__init__()
        
        self.encoder = HierarchicalTemporalEncoder(
            model_name=model_name,
            hidden_size=hidden_size,
            num_users=num_users,
            user_stats_manager=user_stats_manager, # Pass manager to encoder
            **kwargs
        )
        
        # Subtask 2A: State Change Delta Head
        # Includes a learned inertia gate for dynamic inertia strength
        self.subtask2a_delta_head = nn.ModuleDict({
            'change_detector': nn.Sequential(
                nn.Linear(hidden_size, hidden_size // 2),
                nn.ReLU(),
                nn.Dropout(kwargs.get('dropout', 0.1)),
                nn.Linear(hidden_size // 2, 1), # Binary output: change vs no-change
                nn.Sigmoid() # Probability of change
            ),
            'delta_magnitude': nn.Sequential(
                nn.Linear(hidden_size + 3, hidden_size // 2), # Add 3 for novelty/extremeness features
                nn.ReLU(),
                nn.Dropout(kwargs.get('dropout', 0.1)),
                nn.Linear(hidden_size // 2, 2) # Signed Delta: valence_delta, arousal_delta
            ),
            'inertia_gate': nn.Sequential(
                nn.Linear(3, 32), # Input: text novelty, lexical novelty, prev emotional extremeness
                nn.ReLU(),
                nn.Linear(32, 1),
                nn.Sigmoid() # Gate strength for inertia (0=no inertia, 1=full inertia)
            )
        })

        # For Subtask 2B, we predict dispositional change using features from first half
        self.subtask2b_disposition_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(kwargs.get('dropout', 0.1)),
            nn.Linear(hidden_size // 2, 2) # disposition_change_valence, disposition_change_arousal
        )
        
    def forward_subtask1(self, batch: Dict, text_lengths: Optional[torch.Tensor] = None, timestamps: Optional[torch.Tensor] = None, adaptive_length_encoder: Optional[nn.Module] = None, temporal_context_encoder: Optional[nn.Module] = None) -> Dict[str, torch.Tensor]:
        """Forward pass for Subtask 1: Longitudinal assessment"""
        # User_id from batch has to be a list for the encoder
        user_ids_list = batch['user_id'] if isinstance(batch['user_id'], list) else batch['user_id'].tolist()

        return self.encoder(
            input_ids=batch['input_ids'],
            attention_mask=batch['attention_mask'],
            is_words=batch['is_words'],
            user_ids=user_ids_list,
            collection_phase=batch.get('collection_phase'),
            return_sequences=True, # Always True for subtask1
            text_lengths=text_lengths, 
            timestamps=timestamps, 
            adaptive_length_encoder=adaptive_length_encoder,
            temporal_context_encoder=temporal_context_encoder 
        )['final_sequence_representation'] # This is 'projected' from base_encoder.forward
        
    def forward_subtask2a(self, batch: Dict, text_lengths: Optional[torch.Tensor] = None, timestamps: Optional[torch.Tensor] = None, adaptive_length_encoder: Optional[nn.Module] = None, temporal_context_encoder: Optional[nn.Module] = None, novelty_features: Optional[torch.Tensor] = None, extremeness_features: Optional[torch.Tensor] = None, timesteps_since_start: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]: # Added novelty_features, extremeness_features, timesteps_since_start
        """
        Forward pass for Subtask 2A: State change prediction (predict delta directly)
        Incorporates Zero-Inflated Delta Model with dynamic inertia.
        """
        # User_id from batch has to be a list for the encoder
        user_ids_list = batch['user_id'] if isinstance(batch['user_id'], list) else batch['user_id'].tolist()

        # The output from the encoder when return_sequences=False is `final_sequence_representation` (batch_size, hidden_size)
        outputs_t = self.encoder(
            input_ids=batch['input_ids'],
            attention_mask=batch['attention_mask'],
            is_words=batch['is_words'],
            user_ids=user_ids_list,
            collection_phase=batch.get('collection_phase'),
            return_sequences=False, # Get a single representation for the last valid token
            text_lengths=text_lengths, 
            timestamps=timestamps, 
            adaptive_length_encoder=adaptive_length_encoder,
            temporal_context_encoder=temporal_context_encoder
        )['final_sequence_representation']
        
        # Head A: Change Detector (P(change))
        p_change = self.subtask2a_delta_head['change_detector'](outputs_t).squeeze(-1) # (batch_size,)

        # Prepare features for Delta Magnitude Head and Inertia Gate
        # For novelty features, extremeness features, we need to ensure they are available and correctly shaped.
        # Assuming novelty_features (text_novelty, lexical_novelty) and extremeness_features (prev_va_extremeness)
        # are computed and passed.
        
        # If novelty and extremeness features are not explicitly passed, compute a placeholder for them.
        if novelty_features is None:
            # Placeholder for text novelty and lexical novelty (e.g., zeros)
            text_novelty = torch.zeros(outputs_t.shape[0], 1, device=outputs_t.device)
            lexical_novelty = torch.zeros(outputs_t.shape[0], 1, device=outputs_t.device)
            novelty_features = torch.cat([text_novelty, lexical_novelty], dim=-1)
        if extremeness_features is None:
            # Placeholder for previous emotional extremeness (e.g., zero)
            extremeness_features = torch.zeros(outputs_t.shape[0], 1, device=outputs_t.device)
        
        # Combine novelty and extremeness features for the gate and magnitude head
        # Ensure all are 2D tensors (batch_size, feature_dim)
        if novelty_features.dim() == 1: novelty_features = novelty_features.unsqueeze(1)
        if extremeness_features.dim() == 1: extremeness_features = extremeness_features.unsqueeze(1)

        # Features for Inertia Gate: text novelty (1D), lexical novelty (1D), previous emotional extremeness (1D)
        # Mocking novelty_features and extremeness_features for inertia gate
        mock_novelty_1 = torch.rand(outputs_t.shape[0], 1, device=outputs_t.device) # e.g. embedding distance
        mock_novelty_2 = torch.rand(outputs_t.shape[0], 1, device=outputs_t.device) # e.g. OOV rate
        mock_extremeness = torch.rand(outputs_t.shape[0], 1, device=outputs_t.device) # e.g. abs(prev_v) + abs(prev_a)

        gate_input_features = torch.cat([mock_novelty_1, mock_novelty_2, mock_extremeness], dim=-1)

        # Apply Early-Timestep Stability (Novelty Guardrail)
        if timesteps_since_start is not None:
            early_timesteps_mask = (timesteps_since_start < 3).unsqueeze(-1) # For first 2 timesteps (0-indexed 0,1,2 for <3)
            inertia_strength = self.subtask2a_delta_head['inertia_gate'](gate_input_features)
            inertia_strength = torch.where(early_timesteps_mask, torch.ones_like(inertia_strength), inertia_strength)
        else:
            inertia_strength = self.subtask2a_delta_head['inertia_gate'](gate_input_features)
        
        # Head B: Delta Magnitude
        # Needs `novelty_features` and `extremeness_features` to be combined with `base_encoder_final_rep`
        # Using the mock features here again for consistency
        magnitude_input_features = torch.cat([outputs_t, mock_novelty_1, mock_novelty_2, mock_extremeness], dim=-1)
        delta_magnitude = self.subtask2a_delta_head['delta_magnitude'](magnitude_input_features) # (batch_size, 2)
        
        # Final Delta: Δ̂ = P(change) * Δ̂_magnitude
        # Apply inertia: Δ̂_final = (1 - inertia_strength) * Δ̂_magnitude
        final_delta_valence = p_change * delta_magnitude[:, 0] * (1 - inertia_strength.squeeze(-1))
        final_delta_arousal = p_change * delta_magnitude[:, 1] * (1 - inertia_strength.squeeze(-1))

        return {
            'valence_change': final_delta_valence,
            'arousal_change': final_delta_arousal,
            'p_change': p_change #There was an error while generating response. Please try again later.