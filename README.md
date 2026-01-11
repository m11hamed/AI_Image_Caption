# Multimodal Image Caption Generator (ViT + LSTM)

**Team:** Mahmoud Hamed, Omar Abdelhamid, Begench Batyrov, Martin Abaskharoun, Vinah Bahat

## Quick Start

```bash
# 1. Setup environment
python -m venv venv
venv\Scripts\activate  # Windows
pip install -r requirements.txt

# 2. Download Flickr8k (see data/README.md)

# 3. Train model
python -m src.train.train --config src/train/configs/base.yaml

# 4. Generate captions
python -m src.eval.generate --checkpoint checkpoints/best.pt --split test

# 5. Evaluate
python -m src.eval.metrics --pred reports/preds_test.json
```

## Project Structure

```
src/
├── data/        # Omar: Dataset, tokenizer, collate
├── models/      # Begench: ViT encoder | Martin: LSTM decoder
├── train/       # Mahmoud: Training pipeline
└── eval/        # Vinah: Evaluation metrics
```

## Team Responsibilities

### Omar Abdelhamid - Data Module
**Files:** [src/data/dataset.py](src/data/dataset.py), [src/data/tokenizer.py](src/data/tokenizer.py), [src/data/collate.py](src/data/collate.py)

**Tasks:**
1. Implement Flickr8k dataset loader
2. Word-level tokenizer (min_freq=2, max_len=30)
3. Batch collation with padding

**Contract:** Return batches as `{"images": [B,3,224,224], "caption_ids": [B,T], "lengths": [B]}`

### Begench Batyrov - ViT Encoder
**Files:** [src/models/vit_encoder.py](src/models/vit_encoder.py)

**Tasks:**
1. Wrap torchvision ViT-B/16 (pretrained)
2. Freeze all parameters
3. Provide preprocessing transforms

**Contract:** Input `[B,3,224,224]` -> Output `[B,768]`

### Martin Abaskharoun - LSTM Decoder
**Files:** [src/models/lstm_decoder.py](src/models/lstm_decoder.py)

**Tasks:**
1. LSTM decoder with conditioning (image features -> h0, c0)
2. Forward pass with teacher forcing
3. Greedy generation for inference

**Contract:** Training: `[B,768], [B,T]` -> `[B,T-1,V]` | Inference: `[B,768]` -> List[List[int]]

### Mahmoud Hamed - Training & Integration
**Files:** [src/train/train.py](src/train/train.py), [src/train/validate.py](src/train/validate.py)

**Tasks:**
1. Training loop with AMP
2. Checkpointing (save/load)
3. Integration of all modules
4. Final project packaging

### Vinah Bahat - Evaluation
**Files:** [src/eval/generate.py](src/eval/generate.py), [src/eval/metrics.py](src/eval/metrics.py)

**Tasks:**
1. Caption generation from checkpoints
2. BLEU-1 computation
3. Qualitative examples (4 good, 4 bad)
4. Results tables

## Interface Contract (Frozen Day 4)

**DataLoader batch:**
```python
{
    "images": torch.FloatTensor([B, 3, 224, 224]),
    "caption_ids": torch.LongTensor([B, T]),
    "lengths": torch.LongTensor([B])
}
```

**Special tokens:** `<pad>=0, <unk>=1, <bos>=2, <eos>=3`

**ViT output:** `[B, 768]`
**LSTM training output:** `[B, T-1, V]`
**LSTM inference output:** `List[List[int]]` (token IDs)

## Implementation Order

1. **Omar:** tokenizer.py -> dataset.py -> collate.py
2. **Begench:** vit_encoder.py (independent)
3. **Martin:** lstm_decoder.py (independent)
4. **Mahmoud:** Integrate all -> train.py
5. **Vinah:** generate.py -> metrics.py (needs trained model)

## Testing Individual Modules

```bash
# Test tokenizer
python -m src.data.tokenizer

# Test dataset
python -m src.data.dataset

# Test ViT encoder
python -m src.models.vit_encoder

# Test LSTM decoder
python -m src.models.lstm_decoder
```

## Milestones

| Day | Deliverable | Owner | Done |
|-----|-------------|-------|------|
| 1 | Repo skeleton | Mahmoud | [ ] |
| 3 | Data module | Omar | [ ] |
| 4 | Models | Begench, Martin | [ ] |
| 7 | Training works | Mahmoud | [ ] |
| 9 | Inference works | Mahmoud | [ ] |
| 11 | Evaluation done | Vinah | [ ] |
| 14 | Final submission | All | [ ] |

## Configuration (base.yaml)

- Batch size: 64 (reduce if OOM)
- Epochs: 20
- Optimizer: AdamW (lr=1e-3, wd=1e-2)
- Device: CUDA (set to CPU if no GPU)
- AMP: Enabled (faster training)

## Troubleshooting

**Out of memory:** Reduce batch_size to 32 or 16 in config
**CUDA unavailable:** Set `device: cpu` in config
**Slow data loading:** Set `num_workers: 0` in config
**Import errors:** Run as module: `python -m src.module.file`

## Git Workflow

```bash
# Initialize repo
git init
git add .
git commit -m "Initial commit"

# Create feature branch
git checkout -b feat/your-feature

# Commit and push
git add .
git commit -m "Description"
git push origin feat/your-feature
```

## Academic Integrity

This is an academic project for Introduction to AI Lab, University of Klagenfurt.
