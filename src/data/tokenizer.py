"""
================================================================================
WORD-LEVEL TOKENIZER
================================================================================
Owner: Omar Abdelhamid
Dependencies: None (this should be implemented FIRST before dataset.py)

WHAT THIS FILE DOES:
-------------------
This file converts text captions into numbers (token IDs) that the model can understand.

Think of it like a dictionary:
- Input: "a dog running"
- Output: [2, 15, 234, 67, 3]  where 2=<bos>, 15="a", 234="dog", 67="running", 3=<eos>

SPECIAL TOKENS (FIXED IDs - DO NOT CHANGE):
------------------------------------------
<pad> = 0  (used to make all captions same length in a batch)
<unk> = 1  (used for words not in vocabulary)
<bos> = 2  (beginning of sequence - marks start of caption)
<eos> = 3  (end of sequence - marks end of caption)

WHY THESE IDs?
- ID 0 for <pad> is standard because 0s are easy to filter out
- These IDs are hardcoded so everyone's code works together

VOCABULARY EXAMPLE:
------------------
If min_freq=2, only words that appear 2+ times are included.
Example captions:
- "a dog running"
- "a cat running"
- "a bird flying"

Word counts: "a"=3, "dog"=1, "cat"=1, "bird"=1, "running"=2, "flying"=1

With min_freq=2, vocabulary = {<pad>, <unk>, <bos>, <eos>, "a", "running"}
Words like "dog", "cat", "bird", "flying" become <unk> because they appear <2 times

YOUR TASK:
---------
Complete all TODO functions below. This file must be completed BEFORE dataset.py!

CRITICAL CONTRACT (frozen on Day 4):
------------------------------------
- encode() must return List[int] with <bos> at start and <eos> at end
- Token IDs must not exceed max_len (truncate if needed)
- Unknown words must map to ID 1 (<unk>)
"""

from collections import Counter
from typing import List


class Tokenizer:
    """
    Word-level tokenizer with special tokens.

    This tokenizer:
    1. Builds a vocabulary from training captions
    2. Converts text to token IDs (encode)
    3. Converts token IDs back to text (decode)
    """

    # Special tokens with fixed IDs (DO NOT CHANGE)
    PAD_TOKEN = "<pad>"
    UNK_TOKEN = "<unk>"
    BOS_TOKEN = "<bos>"
    EOS_TOKEN = "<eos>"

    def __init__(self, min_freq: int = 2, max_len: int = 30):
        """
        Initialize the tokenizer.

        Args:
            min_freq: Minimum word frequency to include in vocabulary
            max_len: Maximum caption length (in tokens, including <bos> and <eos>)

        What this function should do:
        1. Store min_freq and max_len
        2. Initialize empty word2idx and idx2word dictionaries
        3. Add special tokens with fixed IDs
        """
        self.min_freq = min_freq
        self.max_len = max_len

        # TODO 1: Initialize vocabulary dictionaries
        # These will map: word -> ID  and  ID -> word
        self.word2idx = {}  # Dictionary: string -> int
        self.idx2word = {}  # Dictionary: int -> string

        # TODO 2: Add special tokens with FIXED IDs
        # CRITICAL: IDs must be exactly: <pad>=0, <unk>=1, <bos>=2, <eos>=3
        # We use a loop for efficiency - pairs of (token, id)
        special_tokens = [
            (self.PAD_TOKEN, 0),
            (self.UNK_TOKEN, 1),
            (self.BOS_TOKEN, 2),
            (self.EOS_TOKEN, 3),
        ]
        for token, idx in special_tokens:
            self.word2idx[token] = idx
            self.idx2word[idx] = token

    def build_vocab(self, captions: List[str]):
        """
        Build vocabulary from a list of captions.

        Args:
            captions: List of caption strings (all training captions)

        What this function should do:
        1. Tokenize all captions (lowercase, split by spaces)
        2. Count word frequencies
        3. Add words with freq >= min_freq to vocabulary
        4. Assign IDs starting from 4 (since 0-3 are special tokens)

        EXAMPLE:
        captions = ["A dog running", "A cat sits", "A dog sits"]
        After lowercasing and splitting:
          all_words = ["a", "dog", "running", "a", "cat", "sits", "a", "dog", "sits"]
        Word counts: {"a": 3, "dog": 2, "running": 1, "cat": 1, "sits": 2}
        With min_freq=2: vocabulary gets "a", "dog", "sits" (not "running" or "cat")
        """
        # TODO 3: Tokenize all captions and count word frequencies
        # Uses a generator expression for memory efficiency - doesn't create intermediate list
        word_counts = Counter(word for caption in captions for word in caption.lower().split())

        # TODO 4: Add words to vocabulary if freq >= min_freq
        # Start ID from 4 (0-3 are special tokens)
        next_id = 4
        for word, count in word_counts.items():
            if count >= self.min_freq:
                self.word2idx[word] = next_id
                self.idx2word[next_id] = word
                next_id += 1

        print(f"Vocabulary built: {len(self.word2idx)} tokens (including special tokens)")

    def encode(self, caption: str, add_special_tokens: bool = True) -> List[int]:
        """
        Convert a caption string to a list of token IDs.

        Args:
            caption: Input caption string (e.g., "a dog running")
            add_special_tokens: If True, add <bos> at start and <eos> at end

        Returns:
            List of token IDs

        EXAMPLE:
        caption = "a dog running"
        Assuming vocab: {"a": 4, "dog": 5, "running": 6}
        With add_special_tokens=True:
          Output: [2, 4, 5, 6, 3]  (where 2=<bos>, 3=<eos>)

        IMPORTANT:
        - Unknown words (not in vocab) should map to <unk> (ID=1)
        - If caption is longer than max_len, truncate it
        - If add_special_tokens=True, <bos> and <eos> count toward max_len
        """
        # TODO 5: Tokenize the caption
        words = caption.lower().split()

        # TODO 6: Convert words to token IDs
        # Unknown words map to unk_id (1)
        token_ids = [self.word2idx.get(word, self.unk_id) for word in words]

        # TODO 7: Add special tokens if requested
        if add_special_tokens:
            token_ids = [self.bos_id] + token_ids + [self.eos_id]

        # TODO 8: Truncate to max_len if needed
        # IMPORTANT: If truncating with special tokens, keep <bos> and ensure <eos> at end
        if len(token_ids) > self.max_len:
            if add_special_tokens:
                token_ids = token_ids[:self.max_len - 1] + [self.eos_id]
            else:
                token_ids = token_ids[:self.max_len]

        # TODO 9: Return token_ids
        return token_ids

    def decode(self, token_ids: List[int], skip_special_tokens: bool = True) -> str:
        """
        Convert a list of token IDs back to a caption string.

        Args:
            token_ids: List of token IDs
            skip_special_tokens: If True, remove <pad>, <bos>, <eos> (NOTE: <unk> is kept to show unknown words)

        Returns:
            Caption string

        EXAMPLE:
        token_ids = [2, 4, 5, 6, 3, 0, 0]  (2=<bos>, 4="a", 5="dog", 6="running", 3=<eos>, 0=<pad>)
        With skip_special_tokens=True:
          Output: "a dog running"
        With skip_special_tokens=False:
          Output: "<bos> a dog running <eos> <pad> <pad>"
        """
        # TODO 10: Convert token IDs to words and optionally filter special tokens
        # NOTE: We do NOT skip <unk> because it represents actual unknown words from the input
        if skip_special_tokens:
            special_tokens = {self.PAD_TOKEN, self.BOS_TOKEN, self.EOS_TOKEN}
            words = [
                self.idx2word.get(token_id, self.UNK_TOKEN)
                for token_id in token_ids
                if self.idx2word.get(token_id, self.UNK_TOKEN) not in special_tokens
            ]
        else:
            words = [self.idx2word.get(token_id, self.UNK_TOKEN) for token_id in token_ids]

        # TODO 11: Join words with spaces and return
        return ' '.join(words)

    def __len__(self) -> int:
        """Return vocabulary size."""
        # TODO 12: Implement
        return len(self.word2idx)

    # Properties for easy access to special token IDs
    @property
    def pad_id(self) -> int:
        """Return ID of <pad> token (always 0)"""
        return 0

    @property
    def unk_id(self) -> int:
        """Return ID of <unk> token (always 1)"""
        return 1

    @property
    def bos_id(self) -> int:
        """Return ID of <bos> token (always 2)"""
        return 2

    @property
    def eos_id(self) -> int:
        """Return ID of <eos> token (always 3)"""
        return 3


# ============================================================================
# TESTING CODE - Run this file directly to test your implementation
# ============================================================================
if __name__ == "__main__":
    """
    Test your tokenizer implementation.

    HOW TO TEST:
    -----------
    1. Complete all TODOs above
    2. Run: python -m src.data.tokenizer
    3. Check that the output looks correct
    """
    print("="*80)
    print("TESTING TOKENIZER")
    print("="*80)

    # Sample captions for testing
    sample_captions = [
        "a dog is running in the park",
        "a cat is sitting on the mat",
        "a dog is playing with a ball",
        "the cat is sleeping",
        "a bird is flying in the sky",
        "a dog is playing in the garden"  # Added: ensures "playing" appears 2+ times
    ]

    # Create tokenizer
    tokenizer = Tokenizer(min_freq=2, max_len=15)

    # Build vocabulary
    print("\n1. Building vocabulary from sample captions...")
    tokenizer.build_vocab(sample_captions)

    # Print vocabulary
    print(f"\n2. Vocabulary size: {len(tokenizer)}")
    print(f"   Special tokens: <pad>={tokenizer.pad_id}, <unk>={tokenizer.unk_id}, " +
          f"<bos>={tokenizer.bos_id}, <eos>={tokenizer.eos_id}")
    print(f"\n3. Full vocabulary:")
    for token_id in range(len(tokenizer)):
        token = tokenizer.idx2word.get(token_id, "MISSING")
        print(f"   {token_id}: {token}")

    # Test encoding
    print("\n4. Testing encode:")
    test_caption = "a dog is running"
    encoded = tokenizer.encode(test_caption, add_special_tokens=True)
    print(f"   Caption: '{test_caption}'")
    print(f"   Encoded: {encoded}")

    # Test decoding
    print("\n5. Testing decode:")
    decoded = tokenizer.decode(encoded, skip_special_tokens=True)
    print(f"   Token IDs: {encoded}")
    print(f"   Decoded: '{decoded}'")

    # Test unknown words
    print("\n6. Testing unknown words:")
    test_caption_unk = "a zebra is running"  # "zebra" not in vocab
    encoded_unk = tokenizer.encode(test_caption_unk, add_special_tokens=True)
    print(f"   Caption: '{test_caption_unk}'")
    print(f"   Encoded: {encoded_unk}")
    decoded_unk = tokenizer.decode(encoded_unk, skip_special_tokens=False)
    print(f"   Decoded: '{decoded_unk}'")

    # Test truncation
    print("\n7. Testing truncation (max_len=15):")
    long_caption = "a dog is running in the park with a ball and having fun"
    encoded_long = tokenizer.encode(long_caption, add_special_tokens=True)
    print(f"   Caption: '{long_caption}'")
    print(f"   Caption word count: {len(long_caption.split())} words")
    print(f"   Encoded length: {len(encoded_long)} tokens (should be <= 15)")
    print(f"   Encoded: {encoded_long}")
    print(f"   First token: {encoded_long[0]} (should be <bos>=2)")
    print(f"   Last token: {encoded_long[-1]} (should be <eos>=3)")
    decoded_long = tokenizer.decode(encoded_long, skip_special_tokens=True)
    print(f"   Decoded: '{decoded_long}'")

    # Test round-trip accuracy
    print("\n8. Testing round-trip accuracy:")
    original = "a dog is playing"
    encoded_rt = tokenizer.encode(original, add_special_tokens=True)
    decoded_rt = tokenizer.decode(encoded_rt, skip_special_tokens=True)
    print(f"   Original:  '{original}'")
    print(f"   Decoded:   '{decoded_rt}'")
    if original == decoded_rt:
        print(f"   ✓ Round-trip successful!")
    else:
        print(f"   ✗ Round-trip failed!")

    # Test without special tokens
    print("\n9. Testing encode without special tokens:")
    encoded_no_special = tokenizer.encode("a dog is running", add_special_tokens=False)
    print(f"   Encoded (no special tokens): {encoded_no_special}")
    print(f"   First token: {encoded_no_special[0]} (should NOT be <bos>=2)")
    print(f"   Last token: {encoded_no_special[-1]} (should NOT be <eos>=3)")

    print("\n" + "="*80)
    print("✓ All tests complete!")
    print("="*80)
    print("\nNote: This test is safe to run multiple times.")
    print("It only uses in-memory data - no files are created or modified.")
    print("="*80)