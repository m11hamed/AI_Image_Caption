"""
================================================================================
VISION TRANSFORMER (ViT) ENCODER WRAPPER
================================================================================
Owner: Begench Batyrov
Dependencies: torchvision (pre-installed)

WHAT THIS FILE DOES:
-------------------
This file wraps a pre-trained Vision Transformer model from torchvision.
The ViT takes an image and converts it into a feature vector (a list of numbers).

Think of it as: Image (pixels) -> ViT -> Feature vector (768 numbers)
These 768 numbers summarize what's in the image (objects, colors, scene, etc.)

WHY FROZEN (NOT TRAINABLE)?
--------------------------
The ViT is already trained on millions of images (ImageNet dataset).
It already knows how to recognize objects, scenes, colors, etc.
Training it would:
1. Take too long (weeks on powerful GPUs)
2. Risk making it worse for our task
3. Require lots of memory

So we "freeze" it (don't update its weights) and only train the LSTM decoder.

ViT-B/16 ARCHITECTURE:
---------------------
- Input: RGB image 224x224x3
- Output: Feature vector of size 768
- "B" = Base model (smaller than Large or Huge)
- "16" = patch size (image is split into 16x16 pixel patches)

YOUR TASK:
---------
Complete the TODOs below to wrap the torchvision ViT model.

CRITICAL CONTRACT (frozen on Day 4):
------------------------------------
forward() must:
- Input: images tensor of shape [B, 3, 224, 224]
- Output: features tensor of shape [B, 768]
Where B = batch size, 768 = ViT-B/16 feature dimension
"""

import torch
import torch.nn as nn
from torchvision.models import vit_b_16, ViT_B_16_Weights
from torchvision import transforms


class ViTEncoder(nn.Module):
    """
    Frozen ViT-B/16 encoder for extracting image features.

    This class wraps torchvision's pre-trained ViT and extracts features.
    """

    def __init__(self, pretrained: bool = True, frozen: bool = True):
        """
        Initialize the ViT encoder.

        Args:
            pretrained: If True, use pre-trained weights (MUST be True for baseline)
            frozen: If True, freeze all parameters (MUST be True for baseline)

        What this function should do:
        1. Load pre-trained ViT-B/16 from torchvision
        2. Remove the classification head (we only want features, not classifications)
        3. Freeze parameters if frozen=True
        """
        super().__init__()

        # TODO 1: Load pre-trained ViT-B/16 model
        # STEPS:
        # if pretrained:
        #     weights = ViT_B_16_Weights.IMAGENET1K_V1  # Pre-trained weights
        #     self.vit = vit_b_16(weights=weights)
        # else:
        #     self.vit = vit_b_16(weights=None)
        #
        # EXPLANATION:
        # - vit_b_16() creates the ViT-B/16 architecture
        # - ViT_B_16_Weights.IMAGENET1K_V1 are weights trained on ImageNet
        # - These weights know how to recognize 1000 object categories

        # TODO 2: Remove the classification head
        # EXPLANATION:
        # The ViT has a "head" that classifies images into 1000 categories.
        # We don't need classification - we only want the features!
        #
        # The ViT structure is:
        # - self.vit.conv_proj: Converts image to patches
        # - self.vit.encoder: Transformer layers (this is what we want!)
        # - self.vit.heads: Classification head (we remove this)
        #
        # STEPS:
        # self.vit.heads = nn.Identity()  # Replace head with identity (do nothing)
        #
        # Alternatively, you can extract features manually in forward()

        # TODO 3: Freeze parameters if requested
        # EXPLANATION:
        # "Freezing" means telling PyTorch: "Don't update these weights during training"
        # This saves memory and computation, and prevents breaking the pre-trained model.
        #
        # STEPS:
        # if frozen:
        #     for param in self.vit.parameters():
        #         param.requires_grad = False
        #
        # WHAT THIS DOES:
        # - Loops through all parameters (weights) in the ViT
        # - Sets requires_grad=False, meaning "don't compute gradients for this"
        # - Without gradients, weights won't be updated during training

        # Store the feature dimension
        self.feature_dim = 768  # ViT-B/16 outputs 768-dimensional features

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: Extract features from images.

        Args:
            images: Input images tensor of shape [B, 3, 224, 224]

        Returns:
            features: Feature vectors of shape [B, 768]

        IMPLEMENTATION STEPS:
        --------------------
        1. Pass images through ViT encoder
        2. Extract the [CLS] token (this is the image summary)
        3. Return [B, 768] features
        """

        # TODO 4: Forward pass through ViT
        # OPTION A: If you removed the head with nn.Identity():
        # features = self.vit(images)  # Output: [B, 768]
        #
        # OPTION B: If you want to extract manually:
        # The ViT encoder outputs shape [B, num_patches+1, 768]
        # where num_patches = 196 for 224x224 images with 16x16 patches
        # Index 0 is the [CLS] token which summarizes the whole image
        #
        # x = self.vit.conv_proj(images)  # [B, 768, 14, 14]
        # x = x.flatten(2).transpose(1, 2)  # [B, 196, 768]
        # x = self.vit.encoder(x)  # [B, 197, 768] (196 patches + 1 CLS token)
        # features = x[:, 0]  # Take CLS token: [B, 768]
        #
        # return features

        pass  # REMOVE THIS LINE

    @staticmethod
    def get_transforms():
        """
        Get the preprocessing transforms for ViT-B/16.

        Returns:
            torchvision.transforms for preprocessing images

        WHAT THIS DOES:
        --------------
        Images from the dataset are raw PIL images (varying sizes, different formats).
        We need to:
        1. Resize to 224x224 (ViT input size)
        2. Convert to tensor (pixels 0-255 -> 0.0-1.0)
        3. Normalize with ImageNet mean/std (same as ViT was trained on)

        WHY NORMALIZE?
        -------------
        The ViT was trained on ImageNet with specific normalization.
        We must use the SAME normalization at inference, or the features will be wrong!

        ImageNet normalization:
        - Mean: [0.485, 0.456, 0.406] (R, G, B channels)
        - Std: [0.229, 0.224, 0.225]
        """

        # TODO 5: Return the preprocessing transforms
        # STEPS:
        # return transforms.Compose([
        #     transforms.Resize((224, 224)),  # Resize to ViT input size
        #     transforms.ToTensor(),  # Convert PIL Image to tensor [C, H, W] with range [0, 1]
        #     transforms.Normalize(
        #         mean=[0.485, 0.456, 0.406],  # ImageNet mean (R, G, B)
        #         std=[0.229, 0.224, 0.225]    # ImageNet std (R, G, B)
        #     )
        # ])
        #
        # EXPLANATION:
        # - Resize: Makes all images 224x224 regardless of original size
        # - ToTensor: Converts PIL Image (H, W, C) to Tensor (C, H, W) and scales 0-255 to 0-1
        # - Normalize: Shifts and scales values using ImageNet statistics

        pass  # REMOVE THIS LINE


# ============================================================================
# TESTING CODE - Run this file directly to test your implementation
# ============================================================================
if __name__ == "__main__":
    """
    Test your ViT encoder implementation.

    HOW TO TEST:
    -----------
    1. Complete all TODOs above
    2. Run: python -m src.models.vit_encoder
    3. Check that:
       - Model loads without errors
       - Output shape is [B, 768]
       - Parameters are frozen (no gradients)
    """
    print("="*80)
    print("TESTING ViT ENCODER")
    print("="*80)

    # Create encoder
    print("\n1. Creating ViT encoder...")
    encoder = ViTEncoder(pretrained=True, frozen=True)
    print(f"   ✓ Encoder created")
    print(f"   Feature dimension: {encoder.feature_dim}")

    # Check if parameters are frozen
    print("\n2. Checking if parameters are frozen...")
    total_params = sum(p.numel() for p in encoder.parameters())
    trainable_params = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
    print(f"   Total parameters: {total_params:,}")
    print(f"   Trainable parameters: {trainable_params:,}")
    if trainable_params == 0:
        print(f"   ✓ All parameters are frozen (good!)")
    else:
        print(f"   ⚠ WARNING: Some parameters are trainable!")

    # Test forward pass
    print("\n3. Testing forward pass...")
    batch_size = 4
    dummy_images = torch.rand(batch_size, 3, 224, 224)
    print(f"   Input shape: {dummy_images.shape}")

    encoder.eval()  # Set to evaluation mode
    with torch.no_grad():  # Don't compute gradients (for testing)
        features = encoder(dummy_images)

    print(f"   Output shape: {features.shape}")
    print(f"   Expected shape: torch.Size([{batch_size}, 768])")

    if features.shape == (batch_size, 768):
        print(f"   ✓ Output shape is correct!")
    else:
        print(f"   ✗ Output shape is WRONG!")

    # Test transforms
    print("\n4. Testing transforms...")
    transforms_fn = ViTEncoder.get_transforms()
    print(f"   ✓ Transforms created: {transforms_fn}")

    # Test with a dummy PIL image
    from PIL import Image
    import numpy as np
    dummy_pil = Image.fromarray(np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8))
    transformed = transforms_fn(dummy_pil)
    print(f"   Original PIL image size: 100x100")
    print(f"   Transformed tensor shape: {transformed.shape}")
    print(f"   Expected: torch.Size([3, 224, 224])")

    print("\n" + "="*80)
    print("✓ Test complete!")
    print("="*80)
