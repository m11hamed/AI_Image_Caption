# Team Implementation Guide
**Multimodal Image Caption Generator - 2 Week Sprint**

## Overview

This document explains exactly what each team member needs to do, in what order, and how to test their work.

---

## Omar Abdelhamid - Data Module

### Your Files
1. [src/data/tokenizer.py](src/data/tokenizer.py) - **START HERE** (no dependencies)
2. [src/data/dataset.py](src/data/dataset.py) - (depends on tokenizer)
3. [src/data/collate.py](src/data/collate.py) - (depends on dataset)

### Implementation Order
**Day 1-3:** Complete all three files in order

#### Step 1: Tokenizer (Day 1)
- Open [src/data/tokenizer.py](src/data/tokenizer.py)
- Read ALL comments carefully - they explain every concept
- Complete TODOs 1-13 following the step-by-step instructions
- Test: `python -m src.data.tokenizer`
- Expected: Vocabulary built, encode/decode works

#### Step 2: Dataset (Day 2)
- **First:** Download Flickr8k following [data/README.md](data/README.md)
- Open [src/data/dataset.py](src/data/dataset.py)
- Complete TODOs 1-15
- Test: `python -m src.data.dataset`
- Expected: Dataset loads, prints sample shapes

#### Step 3: Collate (Day 3)
- Open [src/data/collate.py](src/data/collate.py)
- Complete TODOs 1-6
- Test: `python -m src.data.collate`
- Expected: Padding works correctly

### Critical Notes
- **Special token IDs are FIXED:** `<pad>=0, <unk>=1, <bos>=2, <eos>=3`
- **DO NOT CHANGE** these IDs - other modules depend on them
- Your DataLoader must return: `{"images": [B,3,224,224], "caption_ids": [B,T], "lengths": [B]}`
- Test each file independently before moving to the next

### What to Watch For
1. Tokenizer: Make sure `min_freq=2` filters rare words
2. Dataset: Note that validation split is called "dev" in Flickr8k files
3. Collate: Padding must use ID 0 (<pad>), not any other number

---

## Begench Batyrov - ViT Encoder

### Your Files
1. [src/models/vit_encoder.py](src/models/vit_encoder.py)

### Implementation Order
**Day 2-4:** Complete the encoder

#### Implementation Steps
- Open [src/models/vit_encoder.py](src/models/vit_encoder.py)
- Read comments explaining ViT architecture and freezing
- Complete TODOs 1-5
- Test: `python -m src.models.vit_encoder`
- Expected: Encoder loads, outputs [B, 768], all params frozen

### Critical Notes
- **Must use:** `vit_b_16` from torchvision with `ViT_B_16_Weights.IMAGENET1K_V1`
- **Must freeze:** Set `requires_grad=False` for ALL parameters
- **Output shape:** MUST be `[B, 768]` exactly (768 = ViT-B/16 feature dimension)
- **Transforms:** Must use ImageNet normalization (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

### What to Watch For
1. Don't forget to call `.eval()` on the model
2. Make sure `pretrained=True` and `frozen=True` in baseline
3. The [CLS] token (index 0) contains the image summary
4. Verify NO parameters have `requires_grad=True`

---

## Martin Abaskharoun - LSTM Decoder

### Your Files
1. [src/models/lstm_decoder.py](src/models/lstm_decoder.py)

### Implementation Order
**Day 2-4:** Complete the decoder

#### Implementation Steps
- Open [src/models/lstm_decoder.py](src/models/lstm_decoder.py)
- Read comments explaining LSTM, teacher forcing, and conditioning
- Complete TODOs 1-17
- Test: `python -m src.models.lstm_decoder`
- Expected: Forward pass works, generation produces token IDs

### Critical Notes
- **Conditioning:** Image features [B, 768] → Linear layers → h0, c0 for LSTM
- **Teacher forcing:** During training, use CORRECT previous words as input
- **Forward output:** `[B, T-1, V]` (predict next token at each step)
- **Generation:** Greedy decoding (pick argmax at each step)
- **Stop conditions:** Stop when `<eos>` (ID=3) is generated OR max_len reached

### What to Watch For
1. Initialize h0 and c0 from image features (conditioning)
2. In forward(): Remove LAST token from captions (teacher forcing)
3. In generate(): Start with `<bos>` (ID=2), stop at `<eos>` (ID=3)
4. LSTM expects `batch_first=True`
5. Shape: `[num_layers, B, hidden_dim]` for h0 and c0

---

## Mahmoud Hamed - Training & Integration

### Your Files
1. [src/train/train.py](src/train/train.py) - TO BE IMPLEMENTED
2. [src/train/validate.py](src/train/validate.py) - TO BE IMPLEMENTED
3. [src/train/configs/base.yaml](src/train/configs/base.yaml) - ✓ DONE

### Dependencies
**WAIT FOR:** Omar, Begench, and Martin to complete their modules first

### Implementation Order
**Day 5-9:** Integration and training

#### What You Need to Implement
Since training files don't have TODOs yet, here's your guide:

#### train.py Structure
```python
1. Load config from YAML
2. Set random seed (config.training.seed)
3. Create tokenizer and build vocabulary
4. Create datasets and dataloaders (use Omar's code)
5. Create encoder and decoder (use Begench & Martin's code)
6. Create optimizer (AdamW with config params)
7. Create loss function (CrossEntropyLoss, ignore_index=0 for <pad>)
8. Create GradScaler for AMP
9. Training loop:
   - For each epoch:
     - Train one epoch
     - Validate
     - Save checkpoint if best
     - Generate sample captions
10. Save final model
```

#### Key Integration Points
1. **Data:** `train_loader = DataLoader(dataset, collate_fn=collate_fn)`
2. **Models:** `features = encoder(batch["images"])` → `logits = decoder(features, batch["caption_ids"])`
3. **Loss:** Ignore padding tokens: `nn.CrossEntropyLoss(ignore_index=0)`
4. **AMP:** Use `torch.cuda.amp.autocast()` and `GradScaler`

### Critical Notes
- **Reproducibility:** Set seed at start: `torch.manual_seed(config.training.seed)`
- **Checkpoint:** Save encoder, decoder, optimizer state, epoch, loss
- **Loss calculation:** Flatten logits to `[B*(T-1), V]` and targets to `[B*(T-1)]`
- **Validation:** Use `@torch.no_grad()` and `model.eval()`

### What to Watch For
1. Make sure data module works before starting integration
2. Test with small batch first (batch_size=2, epochs=1)
3. Loss should decrease - if it doesn't, check your loss calculation
4. Print sample generated captions to verify they make sense

---

## Vinah Bahat - Evaluation

### Your Files
1. [src/eval/generate.py](src/eval/generate.py) - TO BE IMPLEMENTED
2. [src/eval/metrics.py](src/eval/metrics.py) - TO BE IMPLEMENTED

### Dependencies
**WAIT FOR:** Mahmoud to have a trained model checkpoint

### Implementation Order
**Day 10-14:** Evaluation and results

#### generate.py Structure
```python
1. Load checkpoint (encoder + decoder weights)
2. Load test/val dataset
3. For each image:
   - Extract features with encoder
   - Generate caption with decoder.generate()
   - Decode token IDs to text using tokenizer
4. Save predictions to JSON: [{"image_id": str, "caption": str}, ...]
```

#### metrics.py Structure
```python
1. Load predictions JSON and references JSON
2. Compute BLEU-1 score
   - Use nltk.translate.bleu_score
   - Compare generated caption to 5 reference captions
3. Compute average caption length
4. Select examples:
   - Sort by BLEU score
   - Pick top 4 (good) and bottom 4 (bad)
   - Save with image IDs and captions
5. Create results table (markdown)
```

### Critical Notes
- **BLEU-1:** Unigram precision (how many generated words match references)
- **Multiple references:** Each image has 5 captions, use all for BLEU
- **Qualitative examples:** Include image ID, generated caption, and best reference
- **Failure analysis:** Note common mistakes (wrong objects, counting errors, etc.)

### What to Watch For
1. Decode token IDs with `skip_special_tokens=True`
2. BLEU-1 baseline should be around 0.4-0.6 (40-60%)
3. Document if model confuses similar objects (dog/cat)
4. Note if model struggles with numbers (one dog vs two dogs)

---

## Testing Checklist

### Individual Module Tests
- [ ] `python -m src.data.tokenizer` - Vocabulary builds
- [ ] `python -m src.data.dataset` - Dataset loads
- [ ] `python -m src.data.collate` - Padding works
- [ ] `python -m src.models.vit_encoder` - Shape [B, 768]
- [ ] `python -m src.models.lstm_decoder` - Forward and generate work

### Integration Tests
- [ ] DataLoader produces correct batches
- [ ] Encoder + Decoder forward pass works
- [ ] Loss decreases during training
- [ ] Checkpoints save/load correctly
- [ ] Generated captions are reasonable
- [ ] BLEU score is computed

---

## Common Issues and Solutions

### "Module not found" error
**Solution:** Run as module: `python -m src.data.tokenizer` (not `python src/data/tokenizer.py`)

### "Out of memory" error
**Solution:** Reduce `batch_size` in config to 32 or 16

### "CUDA not available" error
**Solution:** Set `device: "cpu"` in config (will be slower)

### Data loading is slow
**Solution:** Set `num_workers: 0` in config

### Loss is NaN or doesn't decrease
**Solution:** Check that:
1. You're ignoring padding tokens in loss (`ignore_index=0`)
2. Target shape matches output shape after removing <bos>
3. Learning rate isn't too high (use 1e-3)

### Generated captions are all the same
**Solution:** Model needs more training or vocabulary is too small

---

## Git Workflow

### Creating a Feature Branch
```bash
git checkout -b feat/tokenizer  # Omar
git checkout -b feat/vit-encoder  # Begench
git checkout -b feat/lstm-decoder  # Martin
git checkout -b feat/training  # Mahmoud
git checkout -b feat/evaluation  # Vinah
```

### Committing Work
```bash
git add src/data/tokenizer.py
git commit -m "Implement tokenizer with min_freq=2"
git push origin feat/tokenizer
```

### Merging to Main
1. Create pull request on GitHub/GitLab
2. Have Mahmoud review (as integration lead)
3. Merge after tests pass

---

## Contact and Questions

**Integration Lead:** Mahmoud Hamed - responsible for making everything work together

**Module Owners:**
- Data issues → Omar
- ViT issues → Begench
- LSTM issues → Martin
- Training issues → Mahmoud
- Evaluation issues → Vinah

**Remember:** Read the comments in your files CAREFULLY. They explain everything step-by-step!
