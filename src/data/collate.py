"""
================================================================================
COLLATE FUNCTION FOR BATCHING
================================================================================
Owner: Omar Abdelhamid
Dependencies: This depends on dataset.py and tokenizer.py

WHAT THIS FILE DOES:
-------------------
When training, we process multiple images at once (a "batch"). But captions have
different lengths! This file pads all captions to the same length so we can stack them.

EXAMPLE PROBLEM:
---------------
Sample 1: image1, caption_ids = [2, 5, 8, 12, 3]          (length 5)
Sample 2: image2, caption_ids = [2, 7, 9, 3]              (length 4)
Sample 3: image3, caption_ids = [2, 11, 15, 6, 22, 18, 3] (length 7)

We CAN'T stack these directly because lengths are different!

SOLUTION - PAD WITH ZEROS:
--------------------------
After padding to max length (7):
Sample 1: [2, 5, 8, 12, 3, 0, 0]
Sample 2: [2, 7, 9, 3, 0, 0, 0]
Sample 3: [2, 11, 15, 6, 22, 18, 3]

Now we can stack them into a [3, 7] tensor!

YOUR TASK:
---------
Implement the collate_fn function below.

CRITICAL CONTRACT (frozen on Day 4):
------------------------------------
Input: List of dictionaries, each with keys "images" and "caption_ids"
Output: Single dictionary with keys:
{
    "images": torch.FloatTensor of shape [B, 3, 224, 224],
    "caption_ids": torch.LongTensor of shape [B, max_T],  # padded with 0s
    "lengths": torch.LongTensor of shape [B]              # original lengths
}

Where:
- B = batch size (number of samples)
- max_T = length of longest caption in this batch
- lengths = original caption lengths (before padding) - useful for training
"""

import torch
from typing import List, Dict


def collate_fn(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """
    Collate function for DataLoader.

    This function is called by PyTorch's DataLoader to combine multiple samples
    into a single batch.

    Args:
        batch: List of dictionaries from dataset
               Each dict: {"images": [3,224,224], "caption_ids": [T]}

    Returns:
        Batched dictionary with keys: "images", "caption_ids", "lengths"

    IMPLEMENTATION STEPS:
    --------------------
    1. Separate images and captions from the batch
    2. Stack images (they're already same size)
    3. Find max caption length in this batch
    4. Pad all captions to max length
    5. Create lengths tensor
    6. Return batched dictionary
    """

    # TODO 1: Extract all images and caption_ids from the batch
    # STEPS:
    # images_list = [sample["images"] for sample in batch]
    # captions_list = [sample["caption_ids"] for sample in batch]
    #
    # At this point:
    # - images_list is a list of [3, 224, 224] tensors
    # - captions_list is a list of [T] tensors with different lengths

    # TODO 2: Stack all images into a single tensor
    # STEPS:
    # images = torch.stack(images_list, dim=0)
    #
    # Result: images shape = [B, 3, 224, 224] where B = batch size
    # This works because all images are same size (224x224)

    # TODO 3: Get original caption lengths (before padding)
    # STEPS:
    # lengths = [len(caption) for caption in captions_list]
    # lengths = torch.tensor(lengths, dtype=torch.long)
    #
    # Result: lengths shape = [B], contains original length of each caption
    # Example: if captions_list has lengths [5, 4, 7], then lengths = tensor([5, 4, 7])

    # TODO 4: Find the maximum caption length in this batch
    # STEPS:
    # max_len = max(len(caption) for caption in captions_list)
    #
    # Result: max_len is an integer (the longest caption length in this batch)
    # Example: if lengths are [5, 4, 7], max_len = 7

    # TODO 5: Pad all captions to max_len
    # STEPS:
    # We need to pad each caption with 0s (PAD token ID = 0) to reach max_len
    #
    # padded_captions = []
    # for caption in captions_list:
    #     # Calculate how much padding needed
    #     padding_size = max_len - len(caption)
    #
    #     # Pad with zeros
    #     # torch.nn.functional.pad(tensor, (left_pad, right_pad), value=0)
    #     padded = torch.nn.functional.pad(caption, (0, padding_size), value=0)
    #     padded_captions.append(padded)
    #
    # # Stack padded captions
    # caption_ids = torch.stack(padded_captions, dim=0)
    #
    # Result: caption_ids shape = [B, max_len]
    # Example: [[2,5,8,3,0,0], [2,7,9,12,3,0], [2,11,15,3,0,0]]

    # TODO 6: Return the batched dictionary with exact keys
    # CRITICAL: Key names must match exactly! Other modules depend on this.
    #
    # return {
    #     "images": images,           # [B, 3, 224, 224]
    #     "caption_ids": caption_ids, # [B, max_len]
    #     "lengths": lengths          # [B]
    # }

    pass  # REMOVE THIS LINE and implement above


# ============================================================================
# TESTING CODE - Run this file directly to test your implementation
# ============================================================================
if __name__ == "__main__":
    """
    Test your collate function implementation.

    HOW TO TEST:
    -----------
    1. Complete the TODO above
    2. Run: python -m src.data.collate
    3. Check that output shapes and padding are correct
    """
    print("="*80)
    print("TESTING COLLATE FUNCTION")
    print("="*80)

    # Create fake batch (simulating output from dataset)
    print("\n1. Creating fake batch with 3 samples...")
    fake_batch = [
        {
            "images": torch.rand(3, 224, 224),  # Random image tensor
            "caption_ids": torch.tensor([2, 5, 8, 12, 3])  # Length 5
        },
        {
            "images": torch.rand(3, 224, 224),
            "caption_ids": torch.tensor([2, 7, 9, 3])  # Length 4
        },
        {
            "images": torch.rand(3, 224, 224),
            "caption_ids": torch.tensor([2, 11, 15, 6, 22, 18, 3])  # Length 7
        }
    ]

    print("   Sample 1 caption length:", len(fake_batch[0]["caption_ids"]))
    print("   Sample 2 caption length:", len(fake_batch[1]["caption_ids"]))
    print("   Sample 3 caption length:", len(fake_batch[2]["caption_ids"]))

    # Apply collate function
    print("\n2. Applying collate_fn...")
    batched = collate_fn(fake_batch)

    # Check outputs
    print("\n3. Checking outputs...")
    print(f"   Images shape: {batched['images'].shape}")
    print(f"   Expected: torch.Size([3, 3, 224, 224])")

    print(f"\n   Caption IDs shape: {batched['caption_ids'].shape}")
    print(f"   Expected: torch.Size([3, 7])  (7 = max caption length)")

    print(f"\n   Lengths shape: {batched['lengths'].shape}")
    print(f"   Expected: torch.Size([3])")
    print(f"   Lengths values: {batched['lengths']}")
    print(f"   Expected: tensor([5, 4, 7])")

    print("\n4. Checking padding...")
    print(f"   Caption IDs (padded):")
    for i, caption_ids in enumerate(batched['caption_ids']):
        print(f"      Sample {i+1}: {caption_ids.tolist()}")

    print("\n   ✓ Notice: Shorter captions are padded with 0s on the right")

    print("\n" + "="*80)
    print("✓ Test complete!")
    print("="*80)
    print("\nIf shapes match and padding looks correct, your implementation works!")
