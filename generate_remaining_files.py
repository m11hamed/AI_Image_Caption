"""
Script to generate all remaining project files.
Run this after the directory structure is created.

Usage: python generate_remaining_files.py
"""

import os

# Dictionary of all files to create
FILES = {}

# ============================================================================
# TRAINING FILES (Owner: Mahmoud Hamed)
# ============================================================================

FILES["src/train/configs/base.yaml"] = """# Baseline Configuration for Image Caption Generator
# Owner: Mahmoud Hamed
# This file contains all hyperparameters and settings for training

# Dataset settings
data:
  root_dir: "data/flickr8k"          # Path to Flickr8k dataset
  train_split: "train"                # Use training split
  val_split: "val"                    # Use validation split (maps to "dev" in Flickr8k)
  test_split: "test"                  # Use test split
  num_workers: 4                      # Number of workers for data loading (set to 0 if errors)

# Tokenizer settings
tokenizer:
  min_freq: 2                         # Minimum word frequency to include in vocabulary
  max_len: 30                         # Maximum caption length (including <bos> and <eos>)

# Model architecture
model:
  encoder:
    name: "vit_b_16"                  # ViT model name (do not change)
    pretrained: true                  # Use pretrained weights (must be true)
    frozen: true                      # Freeze encoder weights (must be true for baseline)

  decoder:
    embed_dim: 256                    # Word embedding dimension
    hidden_dim: 512                   # LSTM hidden dimension
    num_layers: 1                     # Number of LSTM layers (1 for baseline)
    dropout: 0.5                      # Dropout probability

# Training hyperparameters
training:
  device: "cuda"                      # Device: "cuda" or "cpu"
  amp_enabled: true                   # Use Automatic Mixed Precision (faster training)
  batch_size: 64                      # Batch size (reduce to 32 if out of memory)
  epochs: 20                          # Number of training epochs
  seed: 42                            # Random seed for reproducibility

  optimizer:
    name: "AdamW"                     # Optimizer (AdamW is default)
    lr: 1.0e-3                        # Learning rate
    weight_decay: 1.0e-2              # Weight decay (L2 regularization)

  checkpoint:
    save_dir: "checkpoints"           # Directory to save checkpoints
    save_every: 1                     # Save checkpoint every N epochs
    keep_last: 5                      # Keep only last N checkpoints (save disk space)

# Logging
logging:
  log_every: 100                      # Print loss every N batches
  generate_samples: 8                 # Number of sample captions to generate during validation
"""

FILES["data/README.md"] = """# Dataset Setup Instructions

**Owner: Omar Abdelhamid**

## Flickr8k Dataset Download

### Step 1: Download the Dataset

You can download Flickr8k from multiple sources:

**Option A: Kaggle (Recommended)**
1. Go to: https://www.kaggle.com/datasets/adityajn105/flickr8k
2. Click "Download" (requires Kaggle account)
3. Extract the zip file

**Option B: GitHub Release**
1. Go to: https://github.com/jbrownlee/Datasets/releases
2. Download `Flickr8k_Dataset.zip` (images)
3. Download `Flickr8k_text.zip` (captions and splits)

### Step 2: Extract Files

Extract all files to `data/flickr8k/`:

```bash
# If you have the zip files
unzip Flickr8k_Dataset.zip -d data/flickr8k/
unzip Flickr8k_text.zip -d data/flickr8k/
```

### Step 3: Verify Structure

After extraction, your `data/flickr8k/` folder should contain:

```
data/flickr8k/
├── Flicker8k_Dataset/              # Folder with 8091 .jpg files
├── Flickr8k.token.txt              # All captions (40,455 captions, 5 per image)
├── Flickr_8k.trainImages.txt       # Training split (6000 images)
├── Flickr_8k.devImages.txt         # Validation split (1000 images)
└── Flickr_8k.testImages.txt        # Test split (1000 images)
```

### Step 4: Verify Dataset

Run the verification script (after implementing dataset.py):

```bash
python -m src.data.dataset
```

This should print:
- Number of training samples: ~30,000 (6000 images × 5 captions)
- Number of validation samples: ~5,000
- Number of test samples: ~5,000

## Dataset Statistics

- **Total Images:** 8,091
- **Captions per Image:** 5
- **Total Captions:** 40,455
- **Train Split:** 6,000 images (30,000 captions)
- **Val Split:** 1,000 images (5,000 captions)
- **Test Split:** 1,000 images (5,000 captions)
- **Average Caption Length:** ~10-12 words
- **Vocabulary Size:** ~8,000 unique words (before filtering)

## Troubleshooting

**Problem:** "File not found" errors
- **Solution:** Make sure you extracted files to `data/flickr8k/` exactly
- Check that folder names match (note: `Flicker8k_Dataset` has one 'k')

**Problem:** Different file names
- **Solution:** Some downloads have slightly different names. Rename to match expected structure.

**Problem:** Images don't load
- **Solution:** Make sure images are in `Flicker8k_Dataset/` subfolder, not directly in `flickr8k/`
"""

FILES["reports/README.md"] = """# Results and Evaluation

**Owner: Vinah Bahat**

This folder contains evaluation results, metrics, and qualitative examples.

## Expected Files (After Implementation)

- `results.md`: Main results table with BLEU scores
- `preds_test.json`: Generated captions for test set
- `preds_val.json`: Generated captions for validation set
- `examples_good.txt`: 4 good qualitative examples
- `examples_bad.txt`: 4 bad qualitative examples

## Results Template

Create `results.md` with your findings after training:

### Baseline Model (ViT-B/16 + LSTM)

| Metric | Value |
|--------|-------|
| BLEU-1 | TBD |
| Avg Caption Length | TBD |
| Vocabulary Size | TBD |
| Training Time | TBD |

### Qualitative Examples

**Good Examples:**
(Add 4 examples where the model generated good captions)

**Bad Examples:**
(Add 4 examples where the model failed)

### Common Failure Modes

(Document what kinds of mistakes the model makes)
- Example: "Model often confuses similar objects (cat vs dog)"
- Example: "Model struggles with counting (one vs multiple)"
"""

FILES["requirements.txt"] = """# Core Deep Learning
torch>=2.0.0
torchvision>=0.15.0

# Data Processing
numpy>=1.24.0
pandas>=2.0.0
Pillow>=9.0.0

# NLP and Evaluation
nltk>=3.8

# Configuration
PyYAML>=6.0

# Progress bars and logging
tqdm>=4.65.0

# Development and Testing
pytest>=7.3.0
black>=23.0.0
flake8>=6.0.0

# Optional: Logging to WandB (uncomment if using)
# wandb>=0.15.0
"""

FILES[".gitignore"] = """# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
build/
develop-eggs/
dist/
downloads/
eggs/
.eggs/
lib/
lib64/
parts/
sdist/
var/
wheels/
*.egg-info/
.installed.cfg
*.egg
MANIFEST

# Virtual Environment
venv/
ENV/
env/
.venv

# IDE
.vscode/
.idea/
*.swp
*.swo
*~
.DS_Store

# Jupyter Notebook
.ipynb_checkpoints
*.ipynb

# Dataset (don't commit large files)
data/flickr8k/Flicker8k_Dataset/
data/flickr8k/*.txt
data/flickr8k/*.zip
!data/flickr8k/.gitkeep

# Model checkpoints
checkpoints/*.pt
checkpoints/*.pth
checkpoints/*.ckpt
!checkpoints/.gitkeep

# Logs
*.log
logs/
runs/
wandb/

# Generated files
reports/preds_*.json
reports/generated_*.txt
reports/examples/
*.png
*.jpg
*.jpeg

# OS
Thumbs.db
.DS_Store

# Temporary files
*.tmp
*.bak
.claude/
"""

# Create comprehensive README
FILES["README.md"] = """# Multimodal Image Caption Generator (ViT + LSTM)

**Team:** Mahmoud Hamed, Omar Abdelhamid, Begench Batyrov, Martin Abaskharoun, Vinah Bahat
**Course:** Introduction to AI Lab, University of Klagenfurt

## Project Overview

This project implements an image captioning system using:
- **Vision Transformer (ViT-B/16)**: Frozen, pretrained encoder for image feature extraction
- **LSTM Decoder**: Generates natural language captions word-by-word
- **Dataset**: Flickr8k (8,000 images with 5 captions each)

## Quick Start

### 1. Setup Environment

```bash
# Create virtual environment
python -m venv venv

# Activate (Windows)
venv\\Scripts\\activate

# Activate (Linux/Mac)
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Download Dataset

Follow instructions in [data/README.md](data/README.md) to download and setup Flickr8k.

### 3. Train Model

```bash
python -m src.train.train --config src/train/configs/base.yaml
```

### 4. Generate Captions

```bash
python -m src.eval.generate --checkpoint checkpoints/best_model.pt --split test
```

### 5. Evaluate

```bash
python -m src.eval.metrics --pred reports/preds_test.json --ref data/flickr8k_refs.json
```

## Project Structure

```
AI_Image_Caption/
├── data/                      # Dataset (Omar Abdelhamid)
│   ├── flickr8k/             # Flickr8k dataset files
│   └── README.md             # Dataset setup instructions
├── src/
│   ├── data/                 # Data loading (Omar)
│   │   ├── dataset.py        # Flickr8k dataset loader
│   │   ├── tokenizer.py      # Word-level tokenizer
│   │   └── collate.py        # Batch collation
│   ├── models/               # Neural networks
│   │   ├── vit_encoder.py    # ViT encoder (Begench Batyrov)
│   │   └── lstm_decoder.py   # LSTM decoder (Martin Abaskharoun)
│   ├── train/                # Training pipeline (Mahmoud Hamed)
│   │   ├── train.py          # Training script
│   │   ├── validate.py       # Validation script
│   │   └── configs/          # Configuration files
│   └── eval/                 # Evaluation (Vinah Bahat)
│       ├── generate.py       # Caption generation
│       └── metrics.py        # BLEU and other metrics
├── reports/                  # Results and examples
├── checkpoints/              # Saved models
├── requirements.txt          # Dependencies
├── .gitignore               # Git ignore rules
└── README.md                # This file
```

## Implementation Guide

### For Team Members

Each team member has specific files to implement. **Read the comments in your files carefully** - they explain:
- What the function should do
- How to implement it step-by-step
- What shapes/formats to expect
- What dependencies you have

#### Omar (Data Module)
**Files:** `src/data/dataset.py`, `src/data/tokenizer.py`, `src/data/collate.py`

**Start here:** `tokenizer.py` (no dependencies)
**Then:** `dataset.py` (depends on tokenizer)
**Finally:** `collate.py` (depends on dataset)

**Test:** `python -m src.data.tokenizer`

#### Begench (ViT Encoder)
**Files:** `src/models/vit_encoder.py`

**Dependencies:** None (uses torchvision)
**Test:** `python -m src.models.vit_encoder`

#### Martin (LSTM Decoder)
**Files:** `src/models/lstm_decoder.py`

**Dependencies:** None (pure PyTorch)
**Test:** `python -m src.models.lstm_decoder`

#### Mahmoud (Training & Integration)
**Files:** `src/train/train.py`, `src/train/validate.py`

**Dependencies:** All other modules must be complete first
**Role:** Integrate everything and make training work

#### Vinah (Evaluation)
**Files:** `src/eval/generate.py`, `src/eval/metrics.py`

**Dependencies:** All modules (need trained model)
**Role:** Generate captions and compute metrics

## Interface Contract (Frozen Day 4)

These tensor shapes and dictionary keys **must not change** after Day 4:

### DataLoader Output
```python
batch = {
    "images": torch.FloatTensor([B, 3, 224, 224]),
    "caption_ids": torch.LongTensor([B, T]),
    "lengths": torch.LongTensor([B])
}
```

### Model Outputs
```python
# ViT Encoder
features = encoder(images)  # [B, 768]

# LSTM Decoder (training)
logits = decoder(features, captions)  # [B, T-1, V]

# LSTM Decoder (inference)
generated = decoder.generate(features)  # List of token ID lists
```

## Development Workflow

1. **Branch naming:** `feat/<feature-name>` (e.g., `feat/tokenizer`)
2. **Daily merges:** Merge to main at least once per day
3. **Small PRs:** Keep pull requests focused and small
4. **Testing:** Test your code before committing
5. **Communication:** If you change an interface, notify the team

## Milestones

| Day | Milestone | Owner | Status |
|-----|-----------|-------|--------|
| 1 | Repo skeleton | Mahmoud | ✓ |
| 3 | Data module complete | Omar | ⏳ |
| 4 | Models complete | Begench, Martin | ⏳ |
| 7 | Training loop works | Mahmoud | ⏳ |
| 9 | Checkpointing + inference | Mahmoud | ⏳ |
| 11 | Evaluation complete | Vinah | ⏳ |
| 14 | Final submission | All | ⏳ |

## Troubleshooting

**Problem:** Out of memory during training
**Solution:** Reduce batch_size in `src/train/configs/base.yaml` to 32 or 16

**Problem:** CUDA out of memory
**Solution:** Set `device: "cpu"` in config (slower but works)

**Problem:** Data loading is slow
**Solution:** Reduce `num_workers` in config to 0 or 2

**Problem:** Import errors
**Solution:** Make sure you run scripts as modules: `python -m src.data.dataset`

## License

Academic project for educational purposes.
"""

# ============================================================================
# Generate all files
# ============================================================================

def create_files():
    """Create all project files"""
    print("="*80)
    print("GENERATING REMAINING PROJECT FILES")
    print("="*80)

    success_count = 0
    fail_count = 0

    for filepath, content in FILES.items():
        try:
            # Create directory if needed
            dir_path = os.path.dirname(filepath)
            if dir_path and not os.path.exists(dir_path):
                os.makedirs(dir_path, exist_ok=True)

            # Write file
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(content)

            print(f"✓ Created: {filepath}")
            success_count += 1
        except Exception as e:
            print(f"✗ Failed: {filepath} - {e}")
            fail_count += 1

    print("\n" + "="*80)
    print(f"✓ Successfully created {success_count} files")
    if fail_count > 0:
        print(f"✗ Failed to create {fail_count} files")
    print("="*80)

    print("\nNEXT STEPS:")
    print("1. Create virtual environment: python -m venv venv")
    print("2. Activate it: venv\\Scripts\\activate (Windows)")
    print("3. Install dependencies: pip install -r requirements.txt")
    print("4. Download Flickr8k dataset (see data/README.md)")
    print("5. Each team member implements their assigned files")
    print("6. Test each module independently before integration")
    print("7. Initialize git: git init && git add . && git commit -m 'Initial commit'")

if __name__ == "__main__":
    create_files()
