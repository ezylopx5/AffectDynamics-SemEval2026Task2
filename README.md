# SemEval-2026 Task 2: Predicting Variation in Emotional Valence and Arousal

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![Lightning](https://img.shields.io/badge/Lightning-2.0+-purple.svg)](https://lightning.ai/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

This project tackles **SemEval-2026 Task 2**, predicting emotional **valence** and **arousal** from ecological essays and feeling words over time. Our solution uses a hierarchical temporal model combining **RoBERTa-Large**, a **unidirectional GRU**, and **correlation-optimized regression** with a phased multi-task training curriculum to model longitudinal affect without future leakage.

## Task Overview

**Three interconnected subtasks:**
- **Subtask 1**: Longitudinal Affect Assessment - Predict valence/arousal for each text in a user's timeline
- **Subtask 2A**: State Change Detection - Predict short-term emotional shifts between consecutive texts  
- **Subtask 2B**: Dispositional Change - Predict long-term changes in baseline emotional state

## Key Features

### Model Architecture

- **Shared Text Encoder**: RoBERTa-Large (355M params)
  - Essays: pooler output
  - Feeling words: mean-pooled token embeddings
- **Type Conditioning**: Learned embedding for essay vs. feeling-words distinction
- **Temporal Encoder**: 2-layer **unidirectional GRU** (hidden=384)
  - No bidirectionality (prevents future leakage)
  - Processes user timeline strictly left-to-right
- **User Personalization**:
  - 24-dim gated user embedding
  - Gate conditioned on:
    - Number of samples (log-scaled)
    - Timeline length in hours
    - Valence–arousal entropy
  - Smooth interpolation between user-specific and global embeddings

### Task-Specific Heads

- **Subtask 1 (Longitudinal Assessment)**:
  - **Correlation-optimized continuous regression**
  - Per-user Pearson correlation as primary loss component
  - Explicit variance preservation and proximity terms
  - Auxiliary MSE for scale stabilization
  - Post-hoc affine calibration for inference

- **Subtask 2A (State Change Detection)**:
  - Zero-inflated delta model conditioned on current emotional state
  - Exploits regression-to-mean patterns in emotional dynamics
  - Components:
    - Change detector (focal BCE)
    - Delta magnitude (SmoothL1)
    - Inertia gate with early-timestep guardrail

- **Subtask 2B (Dispositional Change)**:
  - Simple regression head
  - Mean-squared error loss

### Training Pipeline
- **Correlation-First Phased Training (15 epochs)** - Metric-aligned optimization
- **PyTorch Lightning** - Automatic mixed precision, distributed training, checkpointing
- **Gradual Encoder Unfreezing** - Balances adaptation with stability
- **GPU-Optimized** - Tested on A100, RTX 3090, requires 16GB+ VRAM

---

##  Table of Contents

- [Setup](#setup)
- [Data](#data)
- [Training](#training)
- [Inference](#inference)
- [Model Architecture](#model-architecture)
- [Performance Benchmarks](#performance-benchmarks)
- [Troubleshooting](#troubleshooting)

---

## Setup

### Prerequisites
- Python 3.10+
- CUDA-compatible GPU (**16GB+ VRAM recommended**, 24GB preferred)
- 32GB+ system RAM for data processing

### Installation

git clone https://github.com/ezylopx5/AffectDynamics-SemEval2026Task2

1. **Clone the repository**
```bash
git clone https://github.com/ezylopx5/AffectDynamics-SemEval2026Task2.git
cd AffectDynamics-SemEval2026Task2
```

2. **Create virtual environment**
```bash
# Using conda (recommended)
conda create -n semeval python=3.10
conda activate semeval

# OR using venv
python -m venv semeval_env
source semeval_env/bin/activate  # Windows: semeval_env\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

**requirements.txt**:
```txt
torch>=2.0.0
transformers>=4.30.0
lightning>=2.0.0
pandas>=2.0.0
numpy>=1.24.0
scipy>=1.10.0
scikit-learn>=1.3.0
tqdm>=4.65.0
tensorboard>=2.13.0
matplotlib>=3.7.0
seaborn>=0.12.0
```

4. **Verify installation**
```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
python -c "import lightning; print(f'Lightning: {lightning.__version__}')"
```

---

## 📊 Data

### Dataset Structure

**Training data: 2,764 texts from 137 unique users** (both essays and feeling word lists)

**Validation split: 591 texts from 88 users**

**Valid r_within users: 76 (valence), 78 (arousal)**

### Training Data

- `train_subtask1.csv`: Base temporal dataset (used for all subtasks)
- `train_subtask2b_user_disposition_change.csv`: Per-user disposition targets (merged by user_id)
- `train_subtask2b_detailed.csv`: **Analysis only** (not used for training)

**Test files** (provided during evaluation phase):
- `data/test_subtask1.csv` - Test data for all three subtasks

### Schema: train_subtask1.csv

| Column | Type | Description | Example |
|--------|------|-------------|---------|
| `user_id` | string | Anonymous user ID | "user_001" |
| `text_id` | string | Unique text ID | "text_1234" |
| `text` | string | Essay or feeling words | "I feel happy and energetic" |
| `timestamp` | datetime | When written | "2023-05-15 14:30:00" |
| `collection_phase` | int | Phase (1-7) | 3 |
| `is_words` | bool | True=words, False=essay | False |
| `valence` | int | Emotion (-2 to +2) | 1 |
| `arousal` | int | Intensity (0 to 2) | 1 |

### Key Data Characteristics

**Valence Distribution:**
- Neutral (0): 32.3% - Most common
- Highly Positive (+2): 21.3%
- Negative (-1): 13.6%
- Positive (+1): 14.0%
- Highly Negative (-2): 8.8% - Rarest

**Arousal Distribution:**
- Low (0): 44.0% - Dominant  
- Moderate (1): 37.0%
- High (2): 19.1% - Underrepresented

**Text Types:**
- Essays: 50.3%
- Feeling Words: 49.7%

**User Activity:**
- 137 users, average 20.18 entries per user
- Data collection spans 2021-2024
- Non-uniform temporal distribution (burstiness in activity)

---

##  Data Characteristics & Modeling Implications

Understanding these patterns is critical for architecture design and loss function selection.

### Emotional Dynamics Patterns

**Regression-to-Mean Effect (Critical for Subtask 2A)**:
- Users at extreme valence (-2 or +2) tend to move toward neutral in subsequent texts
- Users at high arousal (2) tend to decrease; low arousal (0) tends to increase
- **Architectural implication**: Subtask 2A must explicitly condition predictions on current emotional state, not just temporal history
- This pattern explains why state-conditioned models outperform history-only models

**Variance Characteristics (Critical for All Subtasks)**:
- **Valence changes**: Larger magnitude and wider spread (range: -4.0 to +4.0)
- **Arousal changes**: Smaller magnitude, tighter distribution (range: -2.0 to +2.0)
- **Dispositional changes**: Much tighter around zero than state changes, especially arousal
- **Model implication**: Arousal prediction is harder due to lower signal variance, not just class imbalance
- Correlation-optimized losses address this by preserving prediction variance

**Valence-Arousal Clustering**:
- Dense clusters at specific combinations:
  - (0.0, 0.0): Neutral valence, low arousal (calm/neutral state)
  - (2.0, 1.0): Highly positive valence, moderate arousal (contentment/joy)
  - (-2.0, 0.0): Highly negative valence, low arousal (sadness/resignation)
- Emotions occupy **specific regions** of the valence-arousal space
- Not uniformly distributed across all possible combinations

**Key Insight**: Neutral and positive emotions correlate with lower arousal; highly negative emotions can have low arousal (resignation) or moderate arousal (frustration).

### Text Type Distinction

**50/50 Split**:
- Essays (is_words=False): 50.3% - Complete sentences/paragraphs
- Feeling Words (is_words=True): 49.7% - Word lists only

**Architectural requirement**: 
- Essays → RoBERTa pooler output (sentence-level representation)
- Feeling words → Mean-pooled token embeddings (word-level aggregation)
- Type embedding concatenated to handle semantic differences

### Temporal Structure

**Timeline Characteristics**:
- Average 20.18 entries per user (range varies significantly)
- Collection phases 3, 5, and 7 most common
- Temporal burstiness: periods of high/low activity

**Model implication**: 
- User-specific modeling essential for longitudinal prediction
- Unidirectional GRU captures causal emotional history
- Gated user embeddings balance personalization with generalization

---

##  Training

### Correlation-First Phased Training (15 Epochs)

| Phase | Epochs | Active Task | Encoder | GRU | Loss Components |
|-------|--------|-------------|---------|-----|-----------------|
| **Phase 1-3** | 1-8 | Subtask 1 only | Partially unfrozen (≤2e-5 LR) | Trainable | Correlation-dominant + variance floor |
| **Phase 4+** | 9-15 | Joint training | Partially unfrozen | Trainable | Variance proximity + stabilization |

**Total: 15 epochs** (~3-4 hours on A100)

### Correlation-Optimized Regression

Subtask 1 is trained using a **per-user, correlation-first objective** that directly optimizes the leaderboard metric.

The loss combines:
- **Per-user Pearson correlation** (primary component)
- **Auxiliary MSE** for scale stabilization
- **Explicit variance preservation** terms to prevent prediction collapse
- **Variance proximity constraints** to match gold variance distribution

This approach differs from standard regression by optimizing the actual evaluation metric (within-user correlation) rather than point-wise error. It also addresses the arousal variance challenge by explicitly preserving prediction spread.

**Phase 4+ Joint Loss:**
```python
total_loss = correlation_loss(subtask1) +    # Correlation + variance terms
              1.5 × subtask2a_loss +          # Zero-Inflated Delta
              0.4 × subtask2b_loss            # MSE
```

**Key Design Decisions:**
- **Unidirectional GRU**: Prevents future leakage (cannot see text_{t+1} when predicting text_t)
- **GRU remains trainable**: Preserves temporal signal representation throughout training
- **Gradual encoder unfreezing**: Balances adaptation with pre-trained knowledge
- **Variance monitoring**: Active constraints prevent degenerate solutions
- **State conditioning (2A)**: Exploits regression-to-mean dynamics

### Metric Integrity

All reported correlations exactly match the SemEval leaderboard implementation:
- **r_within** is computed per user after centering and normalization
- Users with <2 samples or zero variance are excluded
- **r_between** is computed on user-level means
- **Composite score** is the geometric mean across valence and arousal

During training, prediction variance ratios are actively monitored to prevent degenerate solutions that artificially inflate or suppress correlation.

### Quick Start

```bash
python main.py
```

This will:
1. Load `data/train_subtask1.csv` and `data/train_subtask2b_user_disposition_change.csv`
2. Create 80/20 temporal validation split (per user)
3. Initialize `EnhancedEcologicalAffectPredictor`
4. **Train all 3 subtasks** using correlation-optimized curriculum
5. Save best checkpoint to `models/best_model_semeval2026.ckpt`

### Configuration

Key settings in `main.py`:

```python
# Core architecture
ROBERTA_MODEL = 'roberta-large'  # or 'roberta-base' for faster training
TEMPORAL_ENCODER = "GRU"         # Unidirectional
GRU_HIDDEN_SIZE = 384
GRU_LAYERS = 2
USER_EMBEDDING_DIM = 24          # Small, gated embedding

# Training
BATCH_SIZE = 4              # Reduce to 2 if OOM
TOTAL_EPOCHS = 15           # Correlation-optimized phased training
LEARNING_RATE = 2e-5
MAX_SEQ_LENGTH = 512
```

### Monitoring Training

**TensorBoard:**
```bash
tensorboard --logdir=lightning_logs
```

**Expected output:**
```
Epoch 12/15 - Phase: JOINT (4+)
────────────────────────────────────────
Train Loss: 0.2847
  ├─ Subtask 1: 0.2615 (correlation-optimized)
  ├─ Subtask 2A: 0.2987 (weight: 1.5)
  └─ Subtask 2B: 0.1876 (weight: 0.4)

Val Loss: 0.3124

Subtask 1 Metrics:
  Valence Within-User r: 0.6234 ✓
  Valence Between-User r: 0.7812 ✓
  Arousal Within-User r: 0.5687 ✓
  Arousal Between-User r: 0.7156 ✓
  Variance Ratio (V): 0.97 ✓
  Variance Ratio (A): 0.94 ✓

Subtask 2A Metrics:
  State Change r: 0.4512 ✓
  Direction Accuracy: 68.34% ✓
  Inertia Gate Activation: 24.1%
  Regression-to-Mean Capture: Active ✓

Subtask 2B Metrics:
  Dispositional r: 0.6289 ✓

Composite Score: 0.6852 ✓
Best model saved!
```

**Key indicators:**
- ✓ Subtask 1 within-user r > 0.60
- ✓ Variance ratios between 0.90-1.10 (prevents collapse)
- ✓ Subtask 2A direction accuracy > 65% with regression-to-mean capture
- ✓ Subtask 2B correlation > 0.60
- ⚠️ Arousal correlation naturally 5-10% lower due to smaller signal variance (not just class imbalance)

### GPU Acceleration

| Setup | Time | VRAM | Batch Size |
|-------|------|------|------------|
| A100 (40GB) | 3-4h | ~22GB | 8 |
| RTX 3090 (24GB) | 4-5h | ~18GB | 4 |
| RTX 4080 (16GB) | 5-6h | ~14GB | 2 |

**Note**: 358M parameter model with correlation losses requires more memory than standard regression.

---

##  Inference

### Inference-Time Calibration

Predictions are emitted as **raw continuous values**.

For seen-user evaluation, we apply an **affine transformation** to match gold variance:

```python
y_scaled = α · (y − μ_pred) + μ_gold
```

This operation **preserves Pearson correlation** (correlation-invariant) and substantially improves leaderboard performance by aligning prediction scale with gold distribution.

### Generate Predictions (Reproducible)

- Recommended (reproducible submission): run the repository script that downloads the published checkpoint, fits calibration, and writes leaderboard-ready CSVs and `submission.zip`:

```bash
python generate_submission.py
```

- Notes:
  - `generate_submission.py` will download the checkpoint from the Hugging Face repo if a local checkpoint is not present in `checkpoints/`.
  - It fits an affine calibration on the validation split and writes the required files to the `submission/` directory:
    - `pred_subtask1.csv` (user_id, text_id, pred_valence, pred_arousal)
    - `pred_subtask2a.csv` (user_id, pred_state_change_valence, pred_state_change_arousal)
    - `pred_subtask2b.csv` (user_id, pred_dispo_change_valence, pred_dispo_change_arousal)
  - A format check is run (when the evaluation utilities are available) and a `submission.zip` archive is created.

- Alternative (local inference): if you already have a trained checkpoint locally and prefer a lightweight run, use `predict.py` which performs similar inference flows but is oriented to local checkpoints and custom test splits:

```bash
python predict.py
```

Both scripts rely on the model definitions and forward logic in `main.py` / `inference.py` and expect the data layout described in the Data section above.

Outputs:
1. Loads `models/best_model_semeval2026.ckpt`
2. Processes `data/test_subtask1.csv`
3. Applies post-hoc calibration (affine scaling)
4. Generates predictions for all 3 subtasks
5. Creates submission ZIP in `inference_submissions/`

### Submission Files

```
inference_submissions/
├── pred_subtask1.csv           # Longitudinal predictions (calibrated)
├── pred_subtask2a.csv          # State changes (regression-to-mean aware)
├── pred_subtask2b.csv          # Dispositional changes
└── submission_[timestamp].zip  # Ready for CodaBench
```

### File Formats

**pred_subtask1.csv:**
```csv
text_id,pred_valence,pred_arousal
text_001,0.234567,1.123456
text_002,1.456789,0.987654
```

**pred_subtask2a.csv:**
```csv
user_id,pred_state_change_valence,pred_state_change_arousal
user_001,0.123456,-0.098765
user_002,-0.234567,0.345678
```

**pred_subtask2b.csv:**
```csv
user_id,disposition_change_valence,disposition_change_arousal
user_001,0.456789,0.234567
user_002,-0.345678,-0.123456
```

### Custom Inference

```python
from src.inference import EcologicalAffectPredictor
import pandas as pd

# Load model
predictor = EcologicalAffectPredictor(
    checkpoint_path='models/best_model_semeval2026.ckpt',
    device='cuda'
)

# Load test data
test_df = pd.read_csv('data/test_subtask1.csv')
test_df['timestamp'] = pd.to_datetime(test_df['timestamp'])
test_df = test_df.sort_values(['user_id', 'timestamp'])

# Generate predictions (with automatic calibration)
file_paths = predictor.generate_submission_files(
    test_df,
    output_dir='inference_submissions'
)

print("Generated:", file_paths)
```

---

##  Model Architecture

### Overview

```
User Timeline (sequence of texts, time-ordered)
          ↓
┌─────────────────────┐
│  RoBERTa-Large      │  - 355M parameters
│  Text Encoder       │  - 512 token context
│  (Shared)           │  - Essays: pooler output
│                     │  - Words: mean-pooled tokens
└──────────┬──────────┘
           ↓
┌─────────────────────┐
│  Type Embedding     │  - Distinguishes essays vs. words
│  (Conditioning)     │  - Concatenated to text representation
└──────────┬──────────┘
           ↓
┌─────────────────────┐
│  Unidirectional GRU │  - Hidden: 384
│  Temporal Encoder   │  - Layers: 2
│  (Left-to-Right)    │  - NO bidirectionality
│                     │  - Remains trainable throughout
└──────────┬──────────┘
           ↓
┌─────────────────────┐
│  Gated User Embed   │  - 24-dim personalization
│  (Conditioned)      │  - Gate = f(n_samples, timeline, entropy)
│                     │  - Interpolates user ↔ global
└──────────┬──────────┘
           ↓
     ┌─────┴─────┐
     ↓           ↓
┌──────────┐ ┌──────────┐
│ Subtask  │ │ Subtask  │  - Correlation-optimized regression
│ 1 Heads  │ │ 2A/2B    │  - State-conditioned delta (2A)
│ (V, A)   │ │ Heads    │  - MSE regression (2B)
└──────────┘ └──────────┘
```

### Key Components

1. **Text Encoder (RoBERTa-Large)**
   - Pre-trained: 355M params
   - Context: 512 tokens
   - Differential handling:
     - Essays → pooler output (sentence-level)
     - Feeling words → mean pooling (word-level)

2. **Temporal Encoder (Unidirectional GRU)**
   - Hidden: 384
   - Layers: 2
   - **Critical**: Left-to-right only (no future leakage)
   - **Remains trainable**: Preserves temporal signal representation
   - Captures causal emotional history

3. **User Embedding (Gated, 24-dim)**
   - Small dimension to prevent overfitting (137 users)
   - Gate conditioned on:
     - `log(n_samples + 1)` - more data = more personalization
     - `timeline_hours` - longer history = more confidence
     - `valence_arousal_entropy` - stable users = higher weight
   - Smooth blend: `gate * user_emb + (1-gate) * global_emb`

4. **Task-Specific Heads**

   **Subtask 1 (Correlation-Optimized)**:
   ```python
   # Continuous regression with variance preservation
   valence_pred = correlation_optimized_head(temporal_hidden + user_emb)
   arousal_pred = correlation_optimized_head(temporal_hidden + user_emb)
   
   loss = per_user_correlation_loss(pred, gold) + 
          variance_preservation_loss(pred, gold) +
          mse_auxiliary(pred, gold)
   ```

   **Subtask 2A (State-Conditioned Delta)**:
   ```python
   # Explicitly conditions on current emotional state
   state_features = concat([
       temporal_hidden, 
       current_valence,  # Captures regression-to-mean
       current_arousal
   ])
   
   change_probability = change_detector(state_features)
   delta_magnitude = delta_regressor(state_features)
   inertia = inertia_gate(timestep_features)
   
   final_delta = change_probability * delta_magnitude * (1 - inertia)
   ```
   
   **Why state conditioning matters**: Users at extreme valence/arousal naturally regress toward neutral. Without current state features, the model cannot capture this fundamental dynamic.

   **Subtask 2B (Dispositional Regression)**:
   ```python
   # Simple MSE on long-term changes
   disposition_change = disposition_head(user_aggregate_hidden)
   loss = mse(disposition_change, gold_disposition_change)
   ```

### Design Philosophy: Early Experimentation

Earlier experiments explored ordinal regression with quantile bins and cumulative link models. However, the final system uses **continuous regression with correlation-optimized losses**, as ordinal objectives were found to suppress prediction variance and degrade within-user correlation performance.

The shift to correlation-first optimization was motivated by:
1. Direct alignment with evaluation metric
2. Explicit handling of variance collapse
3. Better capture of arousal's smaller signal variance

---

## 📈 Performance Benchmarks

### Expected Validation Scores (Composite: 0.699)

| Metric | Good | Excellent | Notes |
|--------|------|-----------|-------|
| **Subtask 1: Valence** |
| Within-User r | 0.60-0.65 | 0.65+ | Correlation-first optimization |
| Between-User r | 0.75-0.80 | 0.80+ | Easier to rank users |
| **Subtask 1: Arousal** |
| Within-User r | 0.55-0.60 | 0.60+ | Lower due to smaller signal variance |
| Between-User r | 0.70-0.75 | 0.75+ | |
| **Subtask 2A** |
| Pearson r | 0.45-0.50 | 0.50+ | Benefits from state conditioning |
| Direction Accuracy | 65-70% | 70%+ | Captures regression-to-mean |
| **Subtask 2B** |
| Pearson r | 0.60-0.70 | 0.70+ | Smoother long-term signal |
| **Variance Monitoring** |
| Variance Ratio | 0.90-1.10 | 0.95-1.05 | Prevents collapse |

**Understanding Arousal Performance**: 
Arousal consistently scores 5-10% lower than valence, primarily due to:
- Smaller magnitude changes in the data (narrower distribution)
- Less spread in prediction targets (variance challenge)
- Not solely due to class imbalance (44% at 0)

Correlation-optimized losses with variance preservation help, but the fundamental signal-to-noise challenge remains.

### Computational Requirements

- **A100 (40GB)**: 3-4h, batch=8, ~22GB VRAM
- **RTX 3090 (24GB)**: 4-5h, batch=4, ~18GB VRAM  
- **RTX 4080 (16GB)**: 5-6h, batch=2, ~14GB VRAM

**Note**: Correlation-optimized training with 358M parameters requires more memory than standard regression approaches.

---

## 🔧 Troubleshooting

### 1. GPU Out of Memory

```
RuntimeError: CUDA out of memory
```

**Solutions:**
```python
# In main.py:
BATCH_SIZE = 2  # Or even 1
MAX_SEQ_LENGTH = 256
ROBERTA_MODEL = 'roberta-base'  # Use smaller model

# Enable gradient checkpointing:
model.roberta.gradient_checkpointing_enable()
```

### 2. Flat Predictions / Variance Collapse

```
Within-User r: 0.15 ❌
Prediction variance: 0.03
Variance ratio: 0.21
```

**Diagnosis:** Model predictions have collapsed to near-constant values.

**Solution:** This should be prevented by the correlation-optimized loss with variance constraints. If observed:
- Verify variance floor is active in early phases (check logs)
- Check variance proximity terms are enabled in later phases
- Ensure per-user correlation loss is properly computed (not batch-average)
- Monitor variance ratio during training (should stay 0.90-1.10)
- Increase variance preservation loss weight if needed

### 3. Poor Arousal Performance

```
Valence r: 0.63 ✓
Arousal r: 0.42 ❌
Variance ratio (arousal): 0.88
```

**Diagnosis:** Arousal predictions underperform despite good variance ratio.

**Root cause**: Arousal has inherently smaller signal variance in the data (changes range -2 to +2 vs. valence -4 to +4), making it harder to predict accurately.

**Solutions:**
```python
# 1. Monitor arousal-specific variance (should match data characteristics)
# 2. Apply arousal-specific loss weighting in correlation computation
arousal_loss_weight = 1.2  # Slightly emphasize arousal

# 3. Verify post-hoc calibration uses arousal-specific parameters
arousal_calibration = fit_affine_transform(
    arousal_pred, arousal_gold, per_user=True
)

# 4. Check that arousal predictions aren't being over-regularized
# The model should preserve the naturally tighter arousal distribution
```

### 4. Poor Subtask 2A Performance

```
State Change r: 0.28 ❌
Direction Accuracy: 52% (near random)
```

**Diagnosis:** Model not capturing state change dynamics.

**Critical check**: Verify Subtask 2A head conditions on current emotional state:
```python
# REQUIRED: Current state must be input feature
state_features = torch.cat([
    temporal_hidden,
    current_valence,  # Must include
    current_arousal   # Must include
], dim=-1)
```

**Why this matters**: The data shows strong regression-to-mean patterns. Without current state features, the model cannot predict directional changes effectively.

### 5. Training Too Slow

**Solutions:**
```python
# Increase workers
DataLoader(..., num_workers=4, persistent_workers=True)

# Cache tokenization
python preprocess_and_cache.py

# Enable mixed precision (automatic in Lightning)
trainer = L.Trainer(precision='16-mixed')
```

### 6. Format Errors

```
❌ Missing text_ids
❌ Duplicate user_ids
```

**Solution:**
```python
from src.inference import validate_submission_format

is_valid = validate_submission_format(
    pred_subtask1, pred_subtask2a, pred_subtask2b
)
```

---

## File Structure

```
AffectDynamics-SemEval2026Task2/
├── data/
│   ├── train_subtask1.csv
│   ├── train_subtask2b_user_disposition_change.csv  # Used for training
│   ├── train_subtask2b_detailed.csv                 # Analysis only
│   └── test_subtask1.csv
├── models/
│   └── best_model_semeval2026.ckpt
├── src/
│   ├── data_preprocessing.py
│   ├── temporal_affect_model.py    # GRU-based architecture
│   ├── lightning_module.py         # Correlation-optimized training
│   ├── inference.py                # With affine calibration
│   └── trainer.py
├── inference_submissions/
│   ├── pred_subtask1.csv
│   ├── pred_subtask2a.csv
│   ├── pred_subtask2b.csv
│   └── submission_[timestamp].zip
├── lightning_logs/
├── main.py                 # Entry point
├── run_inference.py
├── explore_data.py         # Data visualization and analysis
└── requirements.txt
```

---

## Resources

- **Competition**: [SemEval-2026 Task 2](https://semeval.github.io/SemEval2026/)
- **Leaderboard**: [CodaBench](https://www.codabench.org/)
- **Docs**: [PyTorch Lightning](https://lightning.ai/docs/pytorch/stable/)

---

## Pre-Submission Checklist

- [ ] Model trained for 15 epochs (correlation-optimized phased training)
- [ ] Within-user r > 0.60 on validation
- [ ] Variance ratios monitored (0.90-1.10 range)
- [ ] Subtask 2A includes current state conditioning
- [ ] All 3 CSV files generated with calibration
- [ ] Format validation passed
- [ ] No NaN/inf values
- [ ] Predictions in range (V: [-2.5,2.5], A: [-0.5,2.5])
- [ ] ZIP file < 100MB
- [ ] Tested on validation set

---

```
## Citation

```bibtex
@inproceedings{rathva-2026-agi,
  author = {Harsh Rathva},
  title = {{AGI} Team at {S}em{E}val-2026 Task 2: Predicting Variation in Emotional Valence and Arousal over Time from Ecological Essays},
  booktitle = {Proceedings of the 20th International Workshop on Semantic Evaluation (SemEval-2026)},
  publisher = {Association for Computational Linguistics},
  address = {San Diego, California, USA},
  year = {2026},
  month = jul,
  pages = {140--145},
  doi = {10.18653/v1/2026.semeval-1.21},
  url = {https://aclanthology.org/2026.semeval-1.21/}
}
```

