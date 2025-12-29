import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoConfig
from typing import Dict, Optional, Tuple
import math
import numpy as np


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
        
        # Text encoder
        self.text_encoder = AutoModel.from_pretrained(model_name)
        self.text_encoder_config = AutoConfig.from_pretrained(model_name)
        encoder_dim = self.text_encoder_config.hidden_size
        
        # Freeze early layers to prevent overfitting on small dataset
        # This will be overridden by LightningModule's _apply_freezing
        for param in list(self.text_encoder.parameters())[:int(len(list(self.text_encoder.parameters())) * 0.7)]:
            param.requires_grad = False
        
        # Text type embeddings (essays vs feeling words)
        self.text_type_embedding = nn.Embedding(2, 4)
        
        # Collection phase embeddings (kept, as it's part of core text context)
        self.phase_embedding = nn.Embedding(num_phases, 64)

        # Projection layer - this will be the input dimension after combining text, type, and phase embeddings
        self.initial_projection = nn.Linear(
            encoder_dim + 4 + 64, # text + type + phase embeddings
            hidden_size
        )
        
        # Sequence encoder (for dynamic user state)
        self.sequence_encoder = nn.GRU(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_gru_layers,
            dropout=dropout if num_gru_layers > 1 else 0,
            batch_first=False,
            bidirectional=False # Changed to unidirectional as per "boring GRU"
        )
        
        # User embeddings for personalization (Global user embedding)
        self.use_user_embeddings = use_user_embeddings
        if use_user_embeddings:
            self.user_stats_manager = user_stats_manager
            # User embedding dimension 24
            self.user_specific_embeddings = nn.Embedding(num_users + 1, 24)
            nn.init.normal_(self.user_specific_embeddings.weight, mean=0, std=0.02) # std=0.02
            
            self.user_global_embedding = nn.Parameter(torch.randn(24) * 0.02) # std=0.02

            # Gate for user conditioning: g(u)
            self.user_gate_nn = nn.Sequential(
                nn.Linear(3, 16), # Input: 3 stats, Hidden: 16
                nn.ReLU(), # Added ReLU as per standard practice, though not explicitly in original.
                nn.Linear(16, 1), # Output: 1 for sigmoid
                nn.Sigmoid()
            )

            # Input to user_projection: GRU output (unidirectional) + (gated user embedding)
            self.user_projection = nn.Linear(hidden_size + 24, hidden_size) # Adjusted input dim
        else:
            self.user_projection = nn.Linear(hidden_size, hidden_size) # GRU output is hidden_size * 1
        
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
            # Ensure user_stats_manager exists and can provide stats
            if self.user_stats_manager:
                user_stats_tensor = torch.tensor(
                    self.user_stats_manager.get_user_stats(user_id),
                    dtype=torch.float, device=self.user_specific_embeddings.weight.device
                )
            else:
                user_stats_tensor = torch.zeros(3, dtype=torch.float, device=self.user_specific_embeddings.weight.device) # Fallback if manager not provided
                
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
        """
        Encode individual texts with special handling for essays vs feeling words
        and apply augmentation if configured.
        """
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
        """
        Forward pass for temporal affect prediction
        """
        batch_size, seq_len = input_ids.shape[:2]
        
        core_embeddings = self.encode_texts(
            input_ids, attention_mask, is_words, collection_phase
        ) 
        
        lstm_input_embeddings = core_embeddings.transpose(0, 1) # Transpose for GRU

        # GRU encoding
        gru_outputs, _ = self.sequence_encoder(lstm_input_embeddings) # GRU has single output
        
        # Use final GRU output for sequence representation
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
                nn.ReLU(),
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