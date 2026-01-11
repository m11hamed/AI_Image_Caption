# Flickr8k Dataset Setup

**Owner: Omar Abdelhamid**

## Download Instructions

### Option 1: Kaggle (Recommended)
1. Go to https://www.kaggle.com/datasets/adityajn105/flickr8k
2. Download the dataset (requires Kaggle account)
3. Extract to `data/flickr8k/`

### Option 2: Direct Download
1. Images: https://github.com/jbrownlee/Datasets/releases/download/Flickr8k/Flickr8k_Dataset.zip
2. Text: https://github.com/jbrownlee/Datasets/releases/download/Flickr8k/Flickr8k_text.zip
3. Extract both to `data/flickr8k/`

## Expected Structure

After extraction:

```
data/flickr8k/
├── Flicker8k_Dataset/           # 8091 .jpg files
├── Flickr8k.token.txt           # All captions
├── Flickr_8k.trainImages.txt    # Training split (6000 images)
├── Flickr_8k.devImages.txt      # Validation split (1000 images)
└── Flickr_8k.testImages.txt     # Test split (1000 images)
```

## File Formats

**Flickr8k.token.txt:** One caption per line
```
1000268201_693b08cb0e.jpg#0<TAB>A child in a pink dress is climbing up stairs.
1000268201_693b08cb0e.jpg#1<TAB>A girl going into a wooden building.
```

**Split files:** One image filename per line
```
1000268201_693b08cb0e.jpg
1001773457_577c3a7d70.jpg
...
```

## Dataset Statistics

- Total images: 8,091
- Captions per image: 5
- Total captions: 40,455
- Train: 6,000 images (30,000 captions)
- Val: 1,000 images (5,000 captions)
- Test: 1,000 images (5,000 captions)

## Verify Setup

After implementing dataset.py, run:
```bash
python -m src.data.dataset
```

Expected output: Number of samples per split
