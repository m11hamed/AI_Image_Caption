"""
Model Architectures Module
===========================

This module contains the neural network models:
- vit_encoder.py: Vision Transformer encoder (Owner: Begench Batyrov)
- lstm_decoder.py: LSTM decoder (Owner: Martin Abaskharoun)

IMPORTANT CONTRACT (DO NOT CHANGE after Day 4):
-----------------------------------------------
ViT Encoder:
- Input: images [B, 3, 224, 224]
- Output: features [B, 768]

LSTM Decoder:
- Training Input: features [B, 768], caption_ids [B, T]
- Training Output: logits [B, T-1, V]
- Inference Input: features [B, 768]
- Inference Output: List of generated caption token IDs

Where:
- B = batch size
- T = caption sequence length
- V = vocabulary size
- 768 = ViT-B/16 feature dimension (fixed)
"""

from .vit_encoder import ViTEncoder
from .lstm_decoder import LSTMDecoder

__all__ = ['ViTEncoder', 'LSTMDecoder']
