"""
Data Processing Module
======================
Owner: Omar Abdelhamid

This module contains everything needed to load and process the Flickr8k dataset.

What's in this module:
- dataset.py: Loads images and captions from Flickr8k
- tokenizer.py: Converts text captions to numbers (token IDs)
- collate.py: Batches multiple samples together for training

IMPORTANT CONTRACT (DO NOT CHANGE after Day 4):
-----------------------------------------------
All code in this module must return data in this exact format:

DataLoader batch output:
{
    "images": torch.FloatTensor of shape [B, 3, 224, 224],
    "caption_ids": torch.LongTensor of shape [B, T],
    "lengths": torch.LongTensor of shape [B]
}

Where:
- B = batch size (e.g., 64)
- T = maximum caption length in the batch (padded with zeros)
- 3 = RGB channels
- 224x224 = image size (required by ViT)
"""

from .dataset import Flickr8kDataset
from .tokenizer import Tokenizer
from .collate import collate_fn

__all__ = ['Flickr8kDataset', 'Tokenizer', 'collate_fn']
