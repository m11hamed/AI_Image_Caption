"""
================================================================================
LSTM DECODER FOR CAPTION GENERATION
================================================================================
Owner: Martin Abaskharoun
Dependencies: This works with output from vit_encoder.py

WHAT THIS FILE DOES:
-------------------
This file generates captions word-by-word using an LSTM (Long Short-Term Memory).

Think of it like writing a sentence:
1. You see an image (ViT gives you image features)
2. You start with <bos> (beginning of sentence)
3. Based on the image and <bos>, you predict the first word: "a"
4. Based on the image, <bos>, and "a", you predict next word: "dog"
5. Continue until you predict <eos> (end of sentence)

Result: "a dog is running"

TWO MODES:
---------
1. TRAINING (with teacher forcing):
   - Input: image features + FULL caption
   - We give the model the correct previous words
   - Output: predicted next word at each step
   - Used to train the model

2. INFERENCE (generation):
   - Input: image features only
   - Model generates words one by one
   - Each predicted word becomes input for next step
   - Used after training to generate captions

LSTM ARCHITECTURE:
-----------------
Image features [768] -> Linear -> h0, c0 (LSTM initial states)
                                    |
                                    v
Word embeddings [embed_dim] -> LSTM -> Hidden states -> Linear -> Logits [vocab_size]

CONDITIONING:
------------
"Conditioning" means: How do we tell the LSTM what image we're describing?
We do this by converting image features into LSTM's initial hidden state (h0, c0).

YOUR TASK:
---------
Complete the TODOs below to implement the LSTM decoder.

CRITICAL CONTRACT (frozen on Day 4):
------------------------------------
forward() for training:
- Input: image_features [B, 768], captions [B, T]
- Output: logits [B, T-1, V]

generate() for inference:
- Input: image_features [B, 768]
- Output: List of caption token IDs (one list per image)

Where:
- B = batch size
- T = caption length
- V = vocabulary size
- 768 = ViT feature dimension
"""

import torch
import torch.nn as nn
from typing import Tuple, List


class LSTMDecoder(nn.Module):
    """
    LSTM decoder for generating captions from image features.

    Architecture:
    1. Embedding: Convert token IDs to dense vectors
    2. Conditioning: Convert image features to LSTM initial states (h0, c0)
    3. LSTM: Generate sequence of hidden states
    4. Output: Convert hidden states to vocabulary logits
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 256,
        hidden_dim: int = 512,
        num_layers: int = 1,
        dropout: float = 0.5
    ):
        """
        Initialize the LSTM decoder.

        Args:
            vocab_size: Size of vocabulary (number of unique tokens)
            embed_dim: Dimension of word embeddings (how we represent each word)
            hidden_dim: Dimension of LSTM hidden state
            num_layers: Number of LSTM layers (1 is enough for baseline)
            dropout: Dropout probability (prevents overfitting)

        What this function should do:
        1. Create embedding layer (token ID -> dense vector)
        2. Create linear layers for conditioning (image features -> h0, c0)
        3. Create LSTM
        4. Create output layer (hidden state -> vocabulary logits)
        """
        super().__init__()

        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # TODO 1: Create embedding layer
        # EXPLANATION:
        # Embedding converts token IDs (integers) to dense vectors.
        # Example: Token ID 5 -> [0.2, -0.5, 0.8, ..., 0.1] (embed_dim numbers)
        #
        # STEPS:
        # self.embedding = nn.Embedding(vocab_size, embed_dim)
        #
        # ARGUMENTS:
        # - vocab_size: number of unique tokens (e.g., 5000)
        # - embed_dim: size of embedding vector (e.g., 256)

        # TODO 2: Create linear layers for conditioning (image features -> LSTM states)
        # EXPLANATION:
        # The LSTM needs initial states h0 and c0. We create these from image features.
        # Image features are 768-dim, LSTM states are hidden_dim-dim.
        #
        # STEPS:
        # self.init_h = nn.Linear(768, hidden_dim)  # Image features -> h0
        # self.init_c = nn.Linear(768, hidden_dim)  # Image features -> c0
        #
        # WHY TWO LINEAR LAYERS?
        # - h0 = hidden state (short-term memory)
        # - c0 = cell state (long-term memory)
        # - They have different roles in LSTM, so we learn different mappings

        # TODO 3: Create LSTM layer
        # EXPLANATION:
        # LSTM processes sequences and maintains memory of what it has seen.
        #
        # STEPS:
        # self.lstm = nn.LSTM(
        #     input_size=embed_dim,      # Input: word embeddings
        #     hidden_size=hidden_dim,    # Hidden state size
        #     num_layers=num_layers,     # Number of stacked LSTM layers
        #     batch_first=True,          # Input shape: [B, T, embed_dim]
        #     dropout=dropout if num_layers > 1 else 0  # Dropout between layers
        # )
        #
        # IMPORTANT: dropout only works if num_layers > 1

        # TODO 4: Create dropout layer
        # EXPLANATION:
        # Dropout randomly zeros some neurons during training to prevent overfitting.
        #
        # STEPS:
        # self.dropout = nn.Dropout(dropout)

        # TODO 5: Create output linear layer (hidden state -> vocabulary logits)
        # EXPLANATION:
        # The LSTM outputs hidden states (hidden_dim-dim vectors).
        # We need to convert these to vocabulary logits (vocab_size-dim vectors).
        # Logits are scores for each word in the vocabulary.
        #
        # STEPS:
        # self.fc_out = nn.Linear(hidden_dim, vocab_size)

    def _init_hidden(self, image_features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Initialize LSTM hidden states from image features.

        Args:
            image_features: Image features from ViT encoder, shape [B, 768]

        Returns:
            h0: Initial hidden state, shape [num_layers, B, hidden_dim]
            c0: Initial cell state, shape [num_layers, B, hidden_dim]

        EXPLANATION:
        -----------
        The LSTM needs initial states h0 and c0 to start generating.
        We compute these from the image features so the LSTM "knows" what image to describe.

        WHY THIS SHAPE?
        - num_layers: If we have multiple LSTM layers, each needs its own initial state
        - B: Batch size (one state per image in the batch)
        - hidden_dim: Size of the hidden state
        """

        # TODO 6: Project image features to h0 and c0
        # STEPS:
        # h = self.init_h(image_features)  # [B, hidden_dim]
        # c = self.init_c(image_features)  # [B, hidden_dim]

        # TODO 7: Reshape to [num_layers, B, hidden_dim]
        # EXPLANATION:
        # The LSTM expects shape [num_layers, B, hidden_dim]
        # We currently have [B, hidden_dim]
        # If num_layers=1, we just add a dimension at the front.
        # If num_layers>1, we repeat the state for each layer.
        #
        # STEPS:
        # h = h.unsqueeze(0)  # [1, B, hidden_dim]
        # c = c.unsqueeze(0)  # [1, B, hidden_dim]
        #
        # if self.num_layers > 1:
        #     h = h.repeat(self.num_layers, 1, 1)  # [num_layers, B, hidden_dim]
        #     c = c.repeat(self.num_layers, 1, 1)  # [num_layers, B, hidden_dim]
        #
        # return h, c

        pass  # REMOVE THIS LINE

    def forward(
        self,
        image_features: torch.Tensor,
        captions: torch.Tensor,
        lengths: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Forward pass with teacher forcing (for training).

        Args:
            image_features: Features from ViT encoder, shape [B, 768]
            captions: Caption token IDs, shape [B, T] (includes <bos> and <eos>)
            lengths: Original caption lengths, shape [B] (optional, for packing)

        Returns:
            logits: Predicted logits for next token, shape [B, T-1, V]

        TEACHER FORCING:
        ---------------
        During training, we give the model the CORRECT previous words.
        Example caption: [<bos>, "a", "dog", "running", <eos>]
        - Input to LSTM: [<bos>, "a", "dog", "running"]  (remove last token)
        - Target: ["a", "dog", "running", <eos>]  (what we want to predict)

        WHY T-1?
        -------
        If caption has T tokens, we predict T-1 next tokens:
        - At step 1: Given <bos>, predict "a"
        - At step 2: Given <bos>, "a", predict "dog"
        - ...
        - At step T-1: Given all but <eos>, predict <eos>

        IMPLEMENTATION STEPS:
        --------------------
        1. Initialize LSTM hidden states from image features
        2. Embed caption token IDs (except last token)
        3. Pass through LSTM
        4. Apply dropout
        5. Project to vocabulary logits
        6. Return [B, T-1, V]
        """

        # TODO 8: Initialize hidden states
        # h0, c0 = self._init_hidden(image_features)

        # TODO 9: Remove last token from captions (for teacher forcing)
        # EXPLANATION:
        # If captions = [<bos>, "a", "dog", <eos>] (shape [B, 4])
        # We want input = [<bos>, "a", "dog"] (shape [B, 3])
        # So we remove the last token: captions[:, :-1]
        #
        # STEPS:
        # captions_input = captions[:, :-1]  # [B, T-1]

        # TODO 10: Embed the caption tokens
        # STEPS:
        # embeddings = self.embedding(captions_input)  # [B, T-1, embed_dim]

        # TODO 11: Pass through LSTM
        # STEPS:
        # lstm_out, _ = self.lstm(embeddings, (h0, c0))  # [B, T-1, hidden_dim]
        #
        # EXPLANATION:
        # - embeddings: input sequence
        # - (h0, c0): initial hidden states
        # - lstm_out: output hidden states at each time step
        # - _: final hidden states (we don't need them for training)

        # TODO 12: Apply dropout
        # STEPS:
        # lstm_out = self.dropout(lstm_out)  # [B, T-1, hidden_dim]

        # TODO 13: Project to vocabulary logits
        # STEPS:
        # logits = self.fc_out(lstm_out)  # [B, T-1, V]
        #
        # return logits

        pass  # REMOVE THIS LINE

    @torch.no_grad()
    def generate(
        self,
        image_features: torch.Tensor,
        max_len: int = 30,
        bos_id: int = 2,
        eos_id: int = 3
    ) -> List[List[int]]:
        """
        Generate captions using greedy decoding (for inference).

        Args:
            image_features: Features from ViT encoder, shape [B, 768]
            max_len: Maximum caption length to generate
            bos_id: Token ID of <bos> (beginning of sequence)
            eos_id: Token ID of <eos> (end of sequence)

        Returns:
            List of generated caption token IDs (one list per image in batch)

        GREEDY DECODING:
        ---------------
        At each step, pick the word with highest probability (greedy = always pick best).

        GENERATION PROCESS:
        ------------------
        1. Start with <bos>
        2. Predict next word (pick word with max logit)
        3. Feed predicted word back as input for next step
        4. Repeat until <eos> or max_len reached

        EXAMPLE:
        -------
        Start: [<bos>]
        Step 1: Predict "a" -> [<bos>, "a"]
        Step 2: Predict "dog" -> [<bos>, "a", "dog"]
        Step 3: Predict "is" -> [<bos>, "a", "dog", "is"]
        Step 4: Predict <eos> -> STOP
        Result: [<bos>, "a", "dog", "is", <eos>]
        """

        batch_size = image_features.size(0)
        device = image_features.device

        # TODO 14: Initialize hidden states
        # h, c = self._init_hidden(image_features)

        # TODO 15: Start with <bos> token for all samples in batch
        # STEPS:
        # input_token = torch.full((batch_size, 1), bos_id, dtype=torch.long, device=device)
        # # input_token shape: [B, 1] filled with bos_id
        #
        # EXPLANATION:
        # torch.full creates a tensor filled with a specific value
        # We create [B, 1] tensor where all values are bos_id

        # TODO 16: Initialize list to store generated captions
        # STEPS:
        # generated_captions = [[] for _ in range(batch_size)]
        # # This creates B empty lists, one for each image
        #
        # finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
        # # Track which samples have generated <eos>

        # TODO 17: Generate tokens one by one
        # STEPS:
        # for step in range(max_len):
        #     # Embed current token
        #     embeddings = self.embedding(input_token)  # [B, 1, embed_dim]
        #
        #     # LSTM forward
        #     lstm_out, (h, c) = self.lstm(embeddings, (h, c))  # [B, 1, hidden_dim]
        #
        #     # Get logits
        #     logits = self.fc_out(lstm_out)  # [B, 1, V]
        #
        #     # Greedy decoding: pick token with max logit
        #     predicted_token = logits.argmax(dim=-1)  # [B, 1]
        #
        #     # Add predicted token to generated captions
        #     for i in range(batch_size):
        #         if not finished[i]:
        #             token_id = predicted_token[i, 0].item()
        #             generated_captions[i].append(token_id)
        #
        #             # Mark as finished if <eos> generated
        #             if token_id == eos_id:
        #                 finished[i] = True
        #
        #     # If all samples finished, stop early
        #     if finished.all():
        #         break
        #
        #     # Use predicted token as input for next step
        #     input_token = predicted_token
        #
        # return generated_captions

        pass  # REMOVE THIS LINE


# ============================================================================
# TESTING CODE - Run this file directly to test your implementation
# ============================================================================
if __name__ == "__main__":
    """
    Test your LSTM decoder implementation.

    HOW TO TEST:
    -----------
    1. Complete all TODOs above
    2. Run: python -m src.models.lstm_decoder
    3. Check that output shapes are correct
    """
    print("="*80)
    print("TESTING LSTM DECODER")
    print("="*80)

    # Parameters
    batch_size = 4
    seq_len = 10
    vocab_size = 5000
    embed_dim = 256
    hidden_dim = 512

    # Create decoder
    print("\n1. Creating LSTM decoder...")
    decoder = LSTMDecoder(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        hidden_dim=hidden_dim,
        num_layers=1,
        dropout=0.5
    )
    print(f"   ✓ Decoder created")
    print(f"   Vocabulary size: {vocab_size}")
    print(f"   Embedding dim: {embed_dim}")
    print(f"   Hidden dim: {hidden_dim}")

    # Test forward pass (training)
    print("\n2. Testing forward pass (training mode)...")
    dummy_features = torch.rand(batch_size, 768)
    dummy_captions = torch.randint(0, vocab_size, (batch_size, seq_len))
    print(f"   Input features shape: {dummy_features.shape}")
    print(f"   Input captions shape: {dummy_captions.shape}")

    decoder.eval()
    logits = decoder(dummy_features, dummy_captions)
    print(f"   Output logits shape: {logits.shape}")
    print(f"   Expected shape: torch.Size([{batch_size}, {seq_len-1}, {vocab_size}])")

    if logits.shape == (batch_size, seq_len-1, vocab_size):
        print(f"   ✓ Output shape is correct!")
    else:
        print(f"   ✗ Output shape is WRONG!")

    # Test generation (inference)
    print("\n3. Testing generation (inference mode)...")
    generated = decoder.generate(dummy_features, max_len=15, bos_id=2, eos_id=3)
    print(f"   Number of generated captions: {len(generated)}")
    print(f"   Sample generated caption: {generated[0][:10]}...")  # Show first 10 tokens

    print("\n" + "="*80)
    print("✓ Test complete!")
    print("="*80)
