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
from typing import Dict, List, Tuple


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
        # HINT: self.images_dir = os.path.join(root_dir, "Flicker8k_Dataset")
        self.images_dir = None  # REPLACE THIS

        # TODO 3: Set path to captions file
        # HINT: self.captions_file = os.path.join(root_dir, "Flickr8k.token.txt")
        self.captions_file = None  # REPLACE THIS

        # TODO 4: Set path to split file based on split parameter
        # HINT: If split=="val", the file is "Flickr_8k.devImages.txt" (note: "dev" not "val"!)
        split_filename = {
            'train': 'Flickr_8k.trainImages.txt',
            'val': 'Flickr_8k.devImages.txt',
            'test': 'Flickr_8k.testImages.txt'
        }[split]
        self.split_file = None  # REPLACE: os.path.join(root_dir, split_filename)

        # TODO 5: Load the data
        self.image_filenames = None  # REPLACE: self._load_split()
        self.samples = None  # REPLACE: self._load_captions()

        print(f"Loaded {len(self.samples)} samples for {split} split")

    def _load_split(self) -> List[str]:
        """
        Load the list of image filenames for this split.

        Returns:
            List of image filenames (e.g., ["1000268201_693b08cb0e.jpg", ...])

        IMPLEMENTATION STEPS:
        1. Open self.split_file for reading
        2. Read all lines
        3. Strip whitespace from each line
        4. Return the list of filenames
        """
        # TODO 6: Implement this function
        # CODE TO WRITE:
        # with open(self.split_file, 'r') as f:
        #     filenames = [line.strip() for line in f.readlines()]
        # return filenames

        pass  # REMOVE THIS LINE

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
           b. Get filename: img_id = parts[0].split('#')[0]
           c. Get caption: caption = parts[1]
           d. If img_id in self.image_filenames, add (img_id, caption) to samples
        4. Return samples
        """
        # TODO 7: Implement this function

        pass  # REMOVE THIS LINE

    def __len__(self) -> int:
        """Return the number of samples in this dataset."""
        # TODO 8: Implement (HINT: return len(self.samples))
        pass  # REMOVE THIS LINE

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

        pass  # REMOVE THIS LINE


if __name__ == "__main__":
    """Test your implementation here"""
    print("="*80)
    print("TESTING FLICKR8K DATASET")
    print("="*80)
    print("\nComplete the TODOs above, then add test code here.")
    print("Example test:")
    print("  1. Create a tokenizer")
    print("  2. Build vocabulary from sample captions")
    print("  3. Create dataset with transforms")
    print("  4. Print sample[0] shapes")
