import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.preprocessing import StandardScaler
import torch
from transformers import AutoTokenizer
from typing import Dict, List, Tuple, Optional
import logging
import random
from collections import Counter # Import Counter for entropy calculation


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class LitGPTAugmenter:
    """Use LitGPT to generate paraphrases and synthetic feeling words"""
    
    def __init__(self, model_name="microsoft/phi-2"):
        try:
            from litai import LLM
            self.llm = LLM(model=model_name)
            self.available = True
            logger.info(f"LitGPT (via LitAI) available for augmentation with model: {model_name}")
        except Exception as e:
            logger.warning(f"LitGPT (via LitAI) not available, skipping augmentation. Error: {e}")
            self.available = False
    
    def augment_essay(self, text: str) -> str:
        """Generate paraphrase of essay while preserving emotional tone"""
        if not self.available:
            return text
            
        prompt = f"""Rewrite this text preserving its emotional tone exactly:

Original: {text}

Rewritten:"""
        
        try:
            # Use llm.chat for generation
            response = self.llm.chat(prompt, max_new_tokens=200, temperature=0.7)
            # Basic validation to ensure response is not empty or too short
            if response and len(response.strip()) > len(text.strip()) * 0.5:
                return response
            else:
                return text # Fallback to original if augmentation is poor
        except Exception as e:
            logger.error(f"LitGPT augmentation failed for essay: {e}")
            return text
    
    def expand_feeling_words(self, words: str) -> str:
        """Generate similar emotional words"""
        if not self.available:
            return words
            
        prompt = f"""Given these feeling words: {words}

List 5 similar emotional words with the same valence and arousal:"""
        
        try:
            response = self.llm.chat(prompt, max_new_tokens=50, temperature=0.7)
            if response and len(response.strip()) > len(words.strip()) * 0.5:
                return response
            else:
                return words # Fallback to original if augmentation is poor
        except Exception as e:
            logger.error(f"LitGPT augmentation failed for feeling words: {e}")
            return words

class UserStatsManager:
    """Manages user-specific statistics for gated user conditioning."""
    def __init__(self):
        self.user_data = {} # {user_id: {'num_samples': int, 'timeline_len': float, 'va_entropy': float}}

    def update_user_stats(self, user_id, num_samples, timeline_len, va_entropy):
        self.user_data[user_id] = {
            'num_samples': num_samples,
            'timeline_len': timeline_len,
            'va_entropy': va_entropy
        }

    def get_user_stats(self, user_id):
        # Default stats for new/unseen users
        default_stats = [0.0, 0.0, 0.0]
        stats = self.user_data.get(user_id, {})
        
        num_samples = stats.get('num_samples', default_stats[0])
        timeline_len = stats.get('timeline_len', default_stats[1])
        va_entropy = stats.get('va_entropy', default_stats[2])

        # Normalize or scale stats if necessary for the gate's input
        # For num_samples: log scale, clamp (e.g., max 100 samples ~ log(100))
        # Clamp to a reasonable max value to avoid extreme outliers in scaling.
        num_samples_scaled = np.log1p(num_samples) / np.log1p(100) # Max 100 samples for scaling reference
        num_samples_scaled = np.clip(num_samples_scaled, 0.0, 1.0) # Ensure between 0 and 1
        
        # For timeline_len: log scale, clamp (e.g., max 365 days = 8760 hours)
        timeline_len_scaled = np.log1p(timeline_len) / np.log1p(8760) # Max 8760 hours (1 year)
        timeline_len_scaled = np.clip(timeline_len_scaled, 0.0, 1.0) # Ensure between 0 and 1

        # For va_entropy: already scaled (0 to ~2 for discrete VA)
        # Max theoretical entropy for 5-state valence and 3-state arousal is log2(5*3) = log2(15) ~ 3.9
        va_entropy_scaled = va_entropy / 3.9 # Scale relative to theoretical maximum
        va_entropy_scaled = np.clip(va_entropy_scaled, 0.0, 1.0) # Ensure between 0 and 1

        return [float(num_samples_scaled), float(timeline_len_scaled), float(va_entropy_scaled)]

class EcologicalDataProcessor:
    """
    Preprocessor for SemEval-2026 Task 2: Ecological Essays dataset
    Handles essays vs feeling words, temporal ordering, and user sequences
    """
    
    def __init__(self, model_name: str = "roberta-large", max_length: int = 512, augment_strategy: Optional[str] = None, current_phase: str = 'phase1_subtask1_only'): # Added current_phase
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.max_length = max_length
        self.valence_scaler = StandardScaler()
        self.arousal_scaler = StandardScaler()
        self.user_stats_manager = UserStatsManager()
        self.augment_strategy = augment_strategy
        self.augmenter = LitGPTAugmenter() if augment_strategy else None # Init only if strategy is set
        self.current_phase = current_phase # Store current phase

    def update_current_phase(self, phase: str):
        self.current_phase = phase

    def load_and_validate_data(self, filepath: str) -> pd.DataFrame:
        """Load data with validation for required columns"""
        df = pd.read_csv(filepath)
        
        required_cols = ['user_id', 'text_id', 'text', 'timestamp', 'is_words']
        if 'valence' in df.columns:
            required_cols.extend(['valence', 'arousal'])
            
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
            
        logger.info(f"Loaded {len(df)} samples from {len(df['user_id'].unique())} users")
        return df
    
    def preprocess_temporal_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Sort by timestamp and create temporal features"""
        try:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
        except:
            logger.warning("Timestamp parsing failed, attempting alternative format")
            df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
        
        df = df.sort_values(['user_id', 'timestamp']).reset_index(drop=True)
        
        df['time_since_start'] = df.groupby('user_id')['timestamp'].transform(
            lambda x: (x - x.min()).dt.total_seconds() / 3600
        )
        df['sequence_position'] = df.groupby('user_id').cumcount()
        
        return df
    
    def encode_text(self, texts: List[str], is_words_flags: List[bool]) -> Dict[str, torch.Tensor]:
        """
        Encode texts with special handling for essays vs feeling words
        and apply augmentation if configured.
        """
        encoded_texts = []
        attention_masks = []
        type_flags = []
        
        for text, is_words in zip(texts, is_words_flags):
            # Augmentation strictly controlled
            if self.augmenter and self.augmenter.available and self.current_phase == 'phase1_subtask1_only':
                if not is_words and random.random() < 0.1: # Only for essays, 10% chance
                    text = self.augmenter.augment_essay(text)
                # No augmentation for feeling words or other phases
            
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
            type_flags.append(1.0 if is_words else 0.0)
        
        return {
            'input_ids': torch.stack(encoded_texts),
            'attention_mask': torch.stack(attention_masks),
            'is_words': torch.tensor(type_flags, dtype=torch.float32)
        }
    
    def calculate_va_entropy(self, valence_series: pd.Series, arousal_series: pd.Series) -> float:
        """Calculate entropy of Valence-Arousal pairs."""
        if len(valence_series) == 0 or len(arousal_series) == 0:
            return 0.0
        
        # Combine valence and arousal into pairs, ensuring they are floats
        va_pairs = list(zip(valence_series.astype(float), arousal_series.astype(float)))
        
        # Calculate frequencies of unique (valence, arousal) pairs
        counts = Counter(va_pairs)
        total = sum(counts.values())
        
        # Calculate probabilities and then entropy
        probabilities = [count / total for count in counts.values()]
        entropy = -sum(p * np.log2(p) for p in probabilities if p > 0) # Exclude p=0 to avoid log(0)
        
        return entropy

    def create_user_sequences(self, df: pd.DataFrame, target_cols: Optional[List[str]] = None) -> Dict:
        """
        Create user-based sequences for temporal modeling
        """
        sequences = {}
        
        for user_id in df['user_id'].unique():
            user_data = df[df['user_id'] == user_id].copy()
            
            text_encoding = self.encode_text(
                user_data['text'].tolist(),
                user_data['is_words'].tolist()
            )
            
            sequence_data = {
                'user_id': user_id,
                'text_ids': user_data['text_id'].tolist(),
                'input_ids': text_encoding['input_ids'],
                'attention_mask': text_encoding['attention_mask'],
                'is_words': text_encoding['is_words'],
                'timestamps': user_data['timestamp'].tolist(),
                'time_since_start': torch.tensor(user_data['time_since_start'].values, dtype=torch.float32),
                'sequence_length': len(user_data),
                'sequence_position': torch.tensor(user_data['sequence_position'].values, dtype=torch.long)
            }
            
            if target_cols and all(col in user_data.columns for col in target_cols):
                sequence_data['valence'] = torch.tensor(user_data['valence'].values, dtype=torch.float32)
                sequence_data['arousal'] = torch.tensor(user_data['arousal'].values, dtype=torch.float32)

                num_samples = len(user_data)
                # Ensure timeline_len is float for calculation
                timeline_len = float(user_data['time_since_start'].max()) if num_samples > 1 else 0.0
                va_entropy = self.calculate_va_entropy(user_data['valence'], user_data['arousal'])
                self.user_stats_manager.update_user_stats(user_id, num_samples, timeline_len, va_entropy)
            
            if 'collection_phase' in user_data.columns:
                sequence_data['collection_phase'] = torch.tensor(user_data['collection_phase'].values, dtype=torch.long)
            
            sequences[user_id] = sequence_data
            
        logger.info(f"Created sequences for {len(sequences)} users")
        return sequences
    
    def fit_scalers(self, df: pd.DataFrame):
        """Fit scalers on training data"""
        if 'valence' in df.columns and 'arousal' in df.columns:
            # Note: Scalers are not directly used in the new ordinal prediction model
            # but may still be useful for data insights or other purposes.
            # Keeping for consistency but they won't scale model targets directly anymore.
            self.valence_scaler.fit(df[['valence']])
            self.arousal_scaler.fit(df[['arousal']])
            
            user_stats = df.groupby('user_id').agg({
                'valence': ['mean', 'std'],
                'arousal': ['mean', 'std']
            }).round(4)
            
            self.user_stats = user_stats.to_dict()
            logger.info("Fitted scalers and computed user statistics")

    def prepare_subtask2_data(self, sequences: Dict) -> Dict:
        """
        Prepare data for forecasting tasks (Subtask 2A and 2B)
        """
        subtask2a_data = {}
        subtask2b_data = {}
        
        for user_id in sequences.keys(): # Iterate over keys to ensure no modification while iterating
            seq_data = sequences[user_id]
            if 'valence' not in seq_data or seq_data['sequence_length'] < 2:
                continue
                
            valence = seq_data['valence']
            arousal = seq_data['arousal']
            
            # Subtask 2A: State changes (t+1 - t)
            state_changes_v = valence[1:] - valence[:-1]
            state_changes_a = arousal[1:] - arousal[:-1]
            
            subtask2a_input_seq = {}
            for k, v in seq_data.items():
                if k in ['input_ids', 'attention_mask', 'is_words', 'collection_phase', 'sequence_position']:
                    subtask2a_input_seq[k] = v[-1] # Take last item for predicting next delta
                elif k in ['user_id', 'text_ids', 'timestamps', 'time_since_start']:
                    subtask2a_input_seq[k] = v # Keep as is
            subtask2a_input_seq['prev_valence'] = valence[-1] # Add previous state for context
            subtask2a_input_seq['prev_arousal'] = arousal[-1]
            subtask2a_input_seq['target_delta_valence'] = state_changes_v[-1] if state_changes_v.numel() > 0 else torch.tensor(float('nan'))
            subtask2a_input_seq['target_delta_arousal'] = state_changes_a[-1] if state_changes_a.numel() > 0 else torch.tensor(float('nan'))
            
            subtask2a_data[user_id] = subtask2a_input_seq
            
            # Subtask 2B: Dispositional changes (already precomputed and merged into full_df)
            # The current setup handles this by merging it directly into the full_df and passing through EcologicalEssayDataset
            # No specific separate processing needed here if it's already in the main dataframe
            # But ensure the values are accessible and used correctly in the LightningModule
            
        return subtask2a_data, subtask2b_data