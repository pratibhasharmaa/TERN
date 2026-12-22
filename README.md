 # TERN: Transformer-Based Emotion Recognition Network

A deep learning model that recognises emotions from facial images. It combines
a pre-trained Vision Transformer (ViT) with region attention and a separate
classification head for each emotion.

## Objectives

- Capture relationships across the whole face using a Vision Transformer.
- Focus on emotion-relevant features with region attention.
- Improve separation of similar emotions with emotion-specific heads.

## Dataset

**FER-2013+**: the FER-2013 face images (48×48, grayscale) with improved labels.

**8 classes:** anger, contempt, disgust, fear, happiness, neutral, sadness,
surprise.

Augmentation: horizontal flip, rotation (±10°) and small translations.

## Model

```
Face image -> ViT backbone -> Region attention -> 8 emotion heads -> Fusion -> Emotion
```

## Training

| Setting | Value |
|---|---|
| Framework | PyTorch, timm |
| Loss | Weighted cross-entropy |
| Optimizer | AdamW (learning rate 1e-4, weight decay 0.01) |
| Batch size | 32 |
| Schedule | Cosine annealing, 15 epochs |
| Early stopping | Patience of 5 epochs |
| Stages | Train the heads first, then fine-tune all layers |

## Results

| Metric | Value |
|---|---|
| Test accuracy | 84.49% |
| Weighted F1-score | 0.84 |
| Test images | 7,099 |

Happiness and surprise are recognised best (above 90%). Neutral is about 85%.
Contempt is the hardest class.

### Comparison with published work

| Model | Dataset | Accuracy | F1 |
|---|---|---|---|
| CNN (Jaiswal et al., 2020) | FER2013 | 70.1% | 0.69 |
| VGG16 (Thomas et al., 2024) | FER2013 | 74.0% | 0.72 |
| ResNet50 (Pandey et al., 2022) | FER2013 | 76.6% | 0.75 |
| MobileNetV2 (Gursesli et al., 2024) | RAF-DB | 84.0% | 0.81 |
| **TERN (ours)** | **FER2013+** | **84.5%** | **0.84** |

These results are not directly comparable, as no such experiments have been conducted on
the FER2013+ dataset. Furthermore, FER2013+ is an improved and more refined version of the 
original FER2013 dataset. Therefore, comparisons with results obtained using FER2013 or other
datasets may not provide a fair assessment of performance due to differences in dataset 
characteristics and experimental setups.

## How to run

1. Open the notebook on Kaggle and turn on the GPU.
2. Add the FER-2013+ dataset.
3. Run all cells in order.

## Limitations and future work

- Contempt is often confused with other negative emotions.
- Add voice, body posture or physiological signals.
- Build a lighter model and study dataset bias and explainability.   
