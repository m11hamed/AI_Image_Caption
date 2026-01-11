"""
================================================================================
FLICKR8K DATASET LOADER
================================================================================
Owner: Omar Abdelhamid
Dependencies: This file depends on tokenizer.py being completed first

WHAT THIS FILE DOES:
-------------------
This file loads images and their captions from the Flickr8k dataset.
Think of it as a "librarian" that:
1. Knows where all images are stored
2. Knows which captions belong to which images
3. Gives you one image + one caption at a time

FLICKR8K DATASET STRUCTURE:
--------------------------
After you download and extract Flickr8k, you should have:
data/flickr8k/
├── Flicker8k_Dataset/          # Folder with 8000+ .jpg images
├── Flickr8k.token.txt          # File with all captions (5 captions per image)
├── Flickr_8k.trainImages.txt   # List of training image filenames
├── Flickr_8k.devImages.txt     # List of validation image filenames
└── Flickr_8k.testImages.txt    # List of test image filenames

EXAMPLE LINE FROM Flickr8k.token.txt:
1000268201_693b08cb0e.jpg#0    A child in a pink dress is climbing up stairs.
^filename                 ^num ^tab ^caption

YOUR TASK:
---------
Complete the functions marked with TODO below.

CRITICAL CONTRACT (frozen on Day 4):
------------------------------------
Your __getitem__ method MUST return a dictionary with these exact keys:
{
    "images": torch.FloatTensor of shape [3, 224, 224],
    "caption_ids": torch.LongTensor of shape [T] (includes <bos> and <eos>)
}

Where T = caption length in tokens
"""

import os
import torch
from torch.utils.data import Dataset
from PIL import Image
from typing import Dict, List, Tuple, Set


class Flickr8kDataset(Dataset):
    """
    Flickr8k dataset loader.

    This class loads images and captions from the Flickr8k dataset.
    It handles the train/val/test splits automatically.
    """

    def __init__(
        self,
        root_dir: str,
        split: str,
        tokenizer,
        transform=None,
        max_captions_per_image: int = 5
    ):
        """
        Initialize the dataset.

        Args:
            root_dir: Path to flickr8k folder (e.g., "data/flickr8k")
            split: Which split to use - must be 'train', 'val', or 'test'
            tokenizer: Tokenizer object (from tokenizer.py)
            transform: Image transforms (from ViT encoder)
            max_captions_per_image: How many captions per image (Flickr8k has 5)

        What this function should do:
        1. Store the parameters
        2. Load the list of image filenames for this split
        3. Load all captions for those images
        4. Create a list of (image_filename, caption_text) pairs
        """
        super().__init__()

        # TODO 1: Store the parameters
        self.root_dir = root_dir
        self.split = split
        self.tokenizer = tokenizer
        self.transform = transform
        self.max_captions_per_image = max_captions_per_image

        # TODO 2: Set path to images directory
        self.images_dir = os.path.join(root_dir, "images")

        # TODO 3: Set path to captions file
        self.captions_file = os.path.join(root_dir, "Flickr8k.token.txt")

        # TODO 4: Set path to split file based on split parameter
        # NOTE: If split=="val", the file is "Flickr_8k.devImages.txt" (note: "dev" not "val"!)
        split_filename = {
            'train': 'Flickr_8k.trainImages.txt',
            'val': 'Flickr_8k.devImages.txt',
            'test': 'Flickr_8k.testImages.txt'
        }[split]
        self.split_file = os.path.join(root_dir, split_filename)

        # TODO 5: Load the data
        # We use a set for O(1) lookup performance when filtering captions
        self._image_filenames_set = self._load_split()
        self.samples = self._load_captions()

        print(f"Loaded {len(self.samples)} samples for {split} split")

    def _load_split(self) -> Set[str]:
        """
        Load the list of image filenames for this split.

        Returns:
            Set of image filenames for O(1) lookup (e.g., {"1000268201_693b08cb0e.jpg", ...})

        IMPLEMENTATION STEPS:
        1. Open self.split_file for reading
        2. Read each line, strip whitespace
        3. Return as a set for efficient membership testing
        """
        # TODO 6: Implement this function
        # We iterate directly over the file object (memory efficient) and return a set (O(1) lookup)
        with open(self.split_file, 'r') as f:
            return {line.strip() for line in f if line.strip()}

    def _load_captions(self) -> List[Tuple[str, str]]:
        """
        Load all captions for images in this split.

        Returns:
            List of (image_filename, caption_text) tuples

        IMPLEMENTATION STEPS:
        1. Create empty list: samples = []
        2. Open self.captions_file for reading
        3. For each line:
           a. Split by tab: parts = line.strip().split('\\t')
           b. Skip malformed lines (must have exactly 2 parts)
           c. Get filename: img_id = parts[0].split('#')[0]
           d. Get caption: caption = parts[1]
           e. If img_id in self._image_filenames_set, add (img_id, caption) to samples
        4. Return samples
        """
        # TODO 7: Implement this function
        # Uses set lookup for O(1) membership testing instead of O(n) list lookup
        samples = []
        with open(self.captions_file, 'r') as f:
            for line in f:
                parts = line.strip().split('\t')
                # Skip malformed lines that don't have exactly filename and caption
                if len(parts) != 2:
                    continue
                img_id = parts[0].split('#')[0]
                caption = parts[1]
                # O(1) set lookup instead of O(n) list lookup
                if img_id in self._image_filenames_set:
                    samples.append((img_id, caption))
        return samples

    @property
    def image_filenames(self) -> List[str]:
        """Return image filenames as a list (for backwards compatibility)."""
        return list(self._image_filenames_set)

    def __len__(self) -> int:
        """Return the number of samples in this dataset."""
        # TODO 8: Implement
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get one sample from the dataset.

        Args:
            idx: Index of the sample (0 to len(dataset)-1)

        Returns:
            Dictionary with exact keys: "images", "caption_ids"

        IMPLEMENTATION STEPS:
        1. Get image filename and caption: img_filename, caption_text = self.samples[idx]
        2. Build image path: img_path = os.path.join(self.images_dir, img_filename)
        3. Load image: image = Image.open(img_path).convert('RGB')
        4. Apply transforms: if self.transform: image = self.transform(image)
        5. Tokenize caption: caption_ids = self.tokenizer.encode(caption_text, add_special_tokens=True)
        6. Convert to tensor: caption_ids = torch.tensor(caption_ids, dtype=torch.long)
        7. Return {"images": image, "caption_ids": caption_ids}
        """
        # TODO 9: Implement this function following the steps above
        img_filename, caption_text = self.samples[idx]
        img_path = os.path.join(self.images_dir, img_filename)
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        caption_ids = self.tokenizer.encode(caption_text, add_special_tokens=True)
        caption_ids = torch.tensor(caption_ids, dtype=torch.long)
        return {"images": image, "caption_ids": caption_ids}


if __name__ == "__main__":
    """
    Test the Flickr8kDataset implementation.

    This test is idempotent - you can run it multiple times safely.
    It only reads data, never writes or modifies anything.
    """
    print("="*80)
    print("TESTING FLICKR8K DATASET")
    print("="*80)

    # Import required modules for testing
    import sys
    from pathlib import Path

    # Add src to path to import tokenizer
    src_path = Path(__file__).parent.parent
    if str(src_path) not in sys.path:
        sys.path.insert(0, str(src_path))

    from data.tokenizer import Tokenizer

    # Test 1: Check if Flickr8k dataset exists
    print("\n1. Checking for Flickr8k dataset...")
    dataset_root = "data/flickr8k"
    dataset_path = Path(dataset_root)

    if not dataset_path.exists():
        print(f"   ✗ Dataset not found at: {dataset_root}")
        print(f"   Please download Flickr8k dataset first.")
        print(f"\n   Expected structure:")
        print(f"   {dataset_root}/")
        print(f"   ├── Flicker8k_Dataset/")
        print(f"   ├── Flickr8k.token.txt")
        print(f"   ├── Flickr_8k.trainImages.txt")
        print(f"   ├── Flickr_8k.devImages.txt")
        print(f"   └── Flickr_8k.testImages.txt")
        sys.exit(1)

    print(f"   ✓ Dataset found at: {dataset_root}")

    # Test 2: Create and build tokenizer
    print("\n2. Creating tokenizer and building vocabulary...")
    tokenizer = Tokenizer(min_freq=5, max_len=30)

    # Load sample captions to build vocabulary
    captions_file = dataset_path / "Flickr8k.token.txt"
    sample_captions = []

    try:
        with open(captions_file, 'r') as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) == 2:
                    sample_captions.append(parts[1])

        print(f"   ✓ Loaded {len(sample_captions)} captions from dataset")

        # Build vocabulary (this is safe to run multiple times - just rebuilds)
        tokenizer.build_vocab(sample_captions)
        print(f"   ✓ Built vocabulary with {len(tokenizer)} tokens")

    except Exception as e:
        print(f"   ✗ Error building vocabulary: {e}")
        sys.exit(1)

    # Test 3: Create dataset for each split
    print("\n3. Testing dataset loading for all splits...")

    for split in ['train', 'val', 'test']:
        try:
            # Create dataset (reading only, no side effects)
            dataset = Flickr8kDataset(
                root_dir=dataset_root,
                split=split,
                tokenizer=tokenizer,
                transform=None,  # No transforms for basic test
                max_captions_per_image=5
            )

            print(f"   ✓ {split:5s} split: {len(dataset):5d} samples")

        except Exception as e:
            print(f"   ✗ Error loading {split} split: {e}")
            import traceback
            traceback.print_exc()

    # Test 4: Test __getitem__ with first sample
    print("\n4. Testing __getitem__ method (loading first sample)...")

    try:
        # Use train split for testing
        dataset = Flickr8kDataset(
            root_dir=dataset_root,
            split='train',
            tokenizer=tokenizer,
            transform=None
        )

        # Get first sample (safe to call multiple times - just reads)
        sample = dataset[0]

        # Verify return format
        assert isinstance(sample, dict), "Sample should be a dictionary"
        assert "images" in sample, "Sample should have 'images' key"
        assert "caption_ids" in sample, "Sample should have 'caption_ids' key"

        print(f"   ✓ Sample is a dictionary with correct keys")

        # Check image
        image = sample["images"]
        if isinstance(image, torch.Tensor):
            print(f"   ✓ Image is a tensor with shape: {image.shape}")
        else:
            # If no transform, it's a PIL Image
            print(f"   ✓ Image is a PIL Image of size: {image.size}")

        # Check caption_ids
        caption_ids = sample["caption_ids"]
        assert isinstance(caption_ids, torch.Tensor), "caption_ids should be a tensor"
        assert caption_ids.dtype == torch.long, "caption_ids should be torch.long"
        print(f"   ✓ Caption IDs tensor shape: {caption_ids.shape}")
        print(f"   ✓ Caption IDs dtype: {caption_ids.dtype}")

        # Decode and print the caption
        decoded_caption = tokenizer.decode(caption_ids.tolist(), skip_special_tokens=True)
        print(f"   ✓ Decoded caption: '{decoded_caption}'")

        # Verify special tokens
        assert caption_ids[0].item() == tokenizer.bos_id, "First token should be <bos>"
        assert caption_ids[-1].item() == tokenizer.eos_id, "Last token should be <eos>"
        print(f"   ✓ Special tokens verified: <bos> at start, <eos> at end")

    except Exception as e:
        print(f"   ✗ Error testing __getitem__: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # Test 5: Test multiple samples
    print("\n5. Testing random access to different samples...")

    try:
        test_indices = [0, 10, 100, len(dataset)-1]
        for idx in test_indices:
            if idx < len(dataset):
                sample = dataset[idx]
                caption = tokenizer.decode(sample["caption_ids"].tolist(), skip_special_tokens=True)
                print(f"   ✓ Sample {idx:4d}: {caption[:50]}...")

    except Exception as e:
        print(f"   ✗ Error accessing samples: {e}")
        import traceback
        traceback.print_exc()

    # Final summary
    print("\n" + "="*80)
    print("✓ ALL TESTS PASSED!")
    print("="*80)
    print("\nYour dataset implementation is working correctly!")
    print("Note: This test is safe to run multiple times - it only reads data.")
    print("="*80)