# Experimentation

Alternatives we tried and set aside. The main pipeline in `src/` follows the InstaPose paper
(Mask2Former, Telea, ViT-L/16). These are kept for reference and future work.

## diffusion/

We tried Stable Diffusion inpainting as an alternative to Telea for filling in the person.
See `diffusion/README.md` for use.

Set aside because:
- Running it on the full library (236K photos) would take about a week on one GPU, compared with minutes for Telea.
- In the first benchmark (`evaluation/inpainting_benchmark/`), its safety filter blocked 3 of 10 photos,
  and the scene was recognized less often after diffusion than after Telea.

## yolo26/

We tried a lighter version of the pipeline using small YOLO26 models:

| File | What it does |
|---|---|
| `person_mask_yolo26.py` | Masks the person with YOLO26 segmentation (instead of Mask2Former) |
| `scene_embeddings_yolo26.py` | Encodes the scene with the YOLO26 classifier (instead of ViT-L/16) |
| `build_yolo_telea_index.py` | Builds a library with YOLO26 masks, Telea, and YOLO26 encoding |

```
python experimentation/yolo26/build_yolo_telea_index.py      # saves to data/library_yolo26/
```

Set aside because:
- The YOLO26 encoder produces different vectors (1,280 numbers) from ViT-L/16 (1,024), so a library
  built with one can't be searched with the other. We use ViT-L/16 on both sides, as the paper does.
- The YOLO26 masker is compared with Mask2Former in `evaluation/mask_comparison/`.
