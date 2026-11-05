# CNN vs. Vision Transformer

Checks which kind of model is better at recognizing scenes, following the InstaPose paper.

## What it does

`compare_encoders.py` tests four pretrained ImageNet models:

| Model | Type | Parameters |
|---|---|---|
| ResNet-50 | CNN | 25.6M |
| ResNet-152 | CNN | 60.2M |
| ViT-B/16 | Vision transformer | 86.6M |
| ViT-L/16 | Vision transformer | 304.3M |

Each model turns 1,300 Places365 photos into vectors. The photos cover the paper's 13 everyday scenes
(beach, cafe, forest, kitchen, and so on), 100 each. Every photo then looks for its most similar
photos among the other 1,299. A match counts as correct if it is the same kind of scene.

## How to run

```
python evaluation/encoder_comparison/compare_encoders.py data
```

The first run downloads Places365 (about 500 MB) into `data/places365/` and the model weights, then
saves each model's vectors in `data/encoder_comparison/`. Later runs reuse those and take a few seconds.

## Output

In `results/`:

- `places13_scores.png`: the chart used in the slides and report
- `places13_scores.csv`: all four of the paper's scores for each model

## Result

| Model | Closest match correct | Correct out of 10 closest |
|---|---|---|
| ResNet-50 | 72.5% | 65.6% |
| ResNet-152 | 72.3% | 67.6% |
| ViT-B/16 | 74.7% | 71.0% |
| ViT-L/16 | 75.1% | 71.2% |

The vision transformers beat the CNNs, but by a few points rather than the 28 points the paper
reports. Bigger models within the same type barely help. We use ViT-L/16 as the scene encoder.
