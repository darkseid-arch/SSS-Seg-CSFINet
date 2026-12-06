# CSFINet: Cross-Scale Feature Interaction Network

PyTorch code accompanying **Cross-Scale Feature Interaction Network for Semantic Segmentation in Side-Scan Sonar Images**.

> Zhen Wang, Zhuhong You, Nan Xu, Buhong Wang and De-Shuang Huang. IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing, vol. 18, pp. 5928-5948, 2025.

[Overview](#overview) | [Method](#method) | [Installation](#installation) | [Data Preparation](#data-preparation) | [Training](#training) | [Evaluation](#evaluation) | [Inference](#inference) | [Repository Structure](#repository-structure) | [Validation](#validation) | [Reported Results](#reported-results) | [Citation](#citation) | [License](#license)

## Overview

CSFINet combines five-stage VGG16 features with cross-scale selection, multiscale attention, global information modeling and branch feature fusion for side-scan sonar semantic segmentation. The release provides training, checkpoint resumption, evaluation, ID/color prediction, dataset preparation and software tests.

## Method

| Component | Purpose | Code |
| --- | --- | --- |
| VGG16 encoder | Five feature scales at strides 2/4/8/16/32 | `VGGEncoder` |
| CFSM | Detail/semantic feature selection using thresholded attention | `CFSM` |
| MSAM | Group channel and spatial attention across five scales | `MSAM` |
| GIMM | Activation-free gating and channel-transposed global attention | `GIMM`, `NAFBlock` |
| BFFM | Main spatial tokens fused with four pooled supplement tokens | `BFFM` |
| Decoder | Skip fusion and restoration to input resolution | `CSFINet.decoder` |
| Mixture loss | 0.5 focal + 0.5 soft Dice | `MixtureLoss` |

See [IMPLEMENTATION.md](IMPLEMENTATION.md) for equation mappings, threshold updates, attention settings and release configuration. `--fusion-window 0` enables whole-branch Transformer attention. The default window size 32 bounds spatial attention memory; each window also receives four global supplement tokens. The two modes have different receptive fields.

## Installation

Use Python 3.10+ and PyTorch 2.2+. Install the PyTorch build appropriate for your CPU or GPU, then install dependencies:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv/Scripts/Activate.ps1
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

CPU-only PyTorch can be installed with `python -m pip install torch --index-url https://download.pytorch.org/whl/cpu`. MMSegmentation is not required by these standalone entry points. The paper's historical environment used PyTorch 2.1.0 and MMSegmentation 1.2.0.

## Data Preparation

Create JSON manifests with image/mask pairs. Paths resolve relative to the manifest file. Use `group` for the original image, survey line or acquisition area when multiple samples share a source.

```json
[
  {"image": "images/001.png", "mask": "masks/001.png", "group": "survey_001"}
]
```

Inputs are converted to RGB floats in `[0,1]`, including grayscale sonar images. Masks can be class-ID images or RGB annotations with the following default mapping:

| ID | Category | RGB |
| --- | --- | --- |
| 0 | Water bodies | 255, 0, 0 |
| 1 | Mountain | 255, 255, 0 |
| 2 | Land | 0, 255, 0 |
| 3 | Obstructions | 255, 255, 255 |
| 4 | Background | 0, 0, 0 |

Unknown RGB colors become ignore ID 255. Numeric masks must contain valid IDs or the ignore value. Palette-indexed PNGs retain their stored numeric IDs; they are not interpreted through their display colors. Supply `--palette custom.json` for a different RGB mapping:

```json
[{"rgb": [255, 0, 0], "id": 0}, {"rgb": [0, 0, 0], "id": 1}]
```

Prepare deterministic splits before cropping or augmentation:

```bash
python prepare_data.py split --images data/sss/images --masks data/sss/masks --output data/sss/splits --seed 42
```

The split utility expects matching stems and `.png` mask files by default. Set `--mask-suffix` if needed. By default, each original image is a separate group. For correlated images, provide `--groups groups.json`, mapping each image filename to its source group. Group proportions approximate 7:2:1; image proportions can differ when groups have unequal sizes. The training command rejects duplicate images and groups shared between training and validation.

The paper describes 150 original 960x960 images, a 7:2:1 split, 256x256 training inputs, and tenfold augmentation. Original split IDs and datasets are not bundled. `--repeat 10` supplies ten stochastic training views per source image, without materializing a new dataset or augmenting validation/test images.

## Training

```bash
python run.py train --train data/sss/splits/train.json --val data/sss/splits/val.json --classes 5 --size 256 256 --epochs 200 --batch-size 8 --lr 0.001 --weight-decay 0.05 --encoder-weights weights/vgg16.pth --output runs/sss
```

`--encoder-weights` accepts a local torchvision-style VGG16 state dictionary containing `features.N.weight` and `features.N.bias` tensors. No weights are downloaded automatically. Use `--base 64` with standard VGG16 weights. Omitting the file trains from random initialization; the paper's pretrained-encoder setting requires this file.

The default encoder widths are 64/128/256/512/512, with interaction width 64. Training uses SGD, momentum 0.9, cosine LR decay, focal weight 0.5 and Dice weight 0.5. Focal gamma defaults to 2; optional `--alpha` supplies one nonnegative focal weight per class. Geometric augmentation includes mirroring, rotation, crop/scale and elastic deformation, with additional Gaussian noise. Transform ranges are documented in IMPLEMENTATION.md.

`--size` is **height width** and applies to training and validation in this command. For native-resolution validation, pre-resize training inputs and omit `--size`; training images in a batch must then share dimensions. Tiled validation is available with `--tile 256 --overlap 32`. Use batch size >=2 when small inputs produce 1x1 training features because CFSM uses BatchNorm.

Resume from an epoch checkpoint:

```bash
python run.py train --train data/sss/splits/train.json --val data/sss/splits/val.json --classes 5 --size 256 256 --epochs 200 --output runs/sss --resume runs/sss/last.pt
```

Keep the original optimizer, loss and augmentation options when resuming. Model architecture, model weights, optimizer, scheduler, threshold and loss EMA are restored. `--epochs` means the total epoch count. Increasing it extends the cosine schedule and recalculates the current learning rate. Saved files are `last.pt`, validation-mIoU-selected `best.pt`, `config.json` and `history.jsonl`.

Component ablations are available through `--no-selection`, `--no-multiscale`, `--no-global` and `--no-branch-fusion`.

## Evaluation

```bash
python run.py evaluate --manifest data/sss/splits/test.json --checkpoint runs/sss/best.pt --output runs/sss/test_metrics.json --tile 256 --overlap 32
```

Reported software metrics are PA, mPA, macro F1, mIoU, class IoU and the confusion matrix. They are fractions in `[0,1]`. Undefined class denominators are excluded from the corresponding macro average and represented by JSON `null` for class IoU. Ignore pixels do not contribute. Keep the held-out test manifest separate from training and model selection.

With `--tile 0`, the complete image is evaluated. Overlapping tile logits are averaged when tiling is enabled. Tiled inference changes global context, so record this setting with results. Whole-image inputs must be at least 32 pixels in each dimension; tiled inference pads smaller tiles temporarily.

## Inference

```bash
python run.py predict --image data/sss/images/example.png --checkpoint runs/sss/best.pt --output predictions/example.png --tile 256 --overlap 32
```

For the five-class model, this writes the numeric class-ID PNG plus `example_color.png` using the class colors above. The final mask preserves the source image size.

## Repository Structure

```text
CSFINet/
  csfinet/
    model.py              # Encoder, CFSM, MSAM, GIMM, BFFM and decoder
    data.py               # Manifests, palette, augmentation and split checks
    losses.py             # Focal and soft Dice mixture
    metrics.py            # Segmentation metrics
  run.py                  # Train, evaluate and predict
  prepare_data.py         # Demo data and source-group splits
  tests/test_core.py      # Automated functional checks
  .github/workflows/      # CPU test workflow
  IMPLEMENTATION.md       # Module and configuration details
  VALIDATION.md           # Executed verification record
```

## Validation

Run a small synthetic pipeline without external weights or real data:

```bash
python prepare_data.py demo --output data/demo --size 64
python run.py train --train data/demo/train.json --val data/demo/val.json --classes 5 --output runs/demo --epochs 1 --batch-size 2 --base 8 --channels 8 --fusion-window 4 --repeat 1 --device cpu
python run.py evaluate --manifest data/demo/test.json --checkpoint runs/demo/best.pt --output runs/demo/test.json --device cpu
python run.py predict --image data/demo/test_0.png --checkpoint runs/demo/best.pt --output predictions/demo.png --tile 32 --overlap 8 --device cpu
```

The reduced widths are for software checks. See [VALIDATION.md](VALIDATION.md) for completed tests and practical limits.

## Reported Results

The paper reports mIoU 82.84% and mPA 89.37%. These are publication results, not scores measured by the synthetic checks in this release. Reaching them requires the actual data, pretrained encoder, fixed splits and experimental configuration.

## Citation

```bibtex
@article{wang2025csfinet,
  title={Cross-Scale Feature Interaction Network for Semantic Segmentation in Side-Scan Sonar Images},
  author={Wang, Zhen and You, Zhuhong and Xu, Nan and Wang, Buhong and Huang, De-Shuang},
  journal={IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing},
  volume={18},
  pages={5928--5948},
  year={2025},
  doi={10.1109/JSTARS.2025.3534285}
}
```

## License

A code license has not been assigned in this package. Add the license selected by the rights holder before public distribution.
