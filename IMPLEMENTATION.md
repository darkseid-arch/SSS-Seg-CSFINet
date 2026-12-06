# Model implementation

Equation and figure references follow Wang et al., CSFINet, IEEE JSTARS 2025, DOI 10.1109/JSTARS.2025.3534285. This file documents the behavior and configurable settings of this release.

| Paper component | Implementation | Details |
| --- | --- | --- |
| Figure 3 encoder | `VGGEncoder` | VGG16 convolution counts 2/2/3/3/3; stage outputs follow the five max pools; default strides 2/4/8/16/32 |
| CFSM, Eqs. (1)-(13) | `CFSM` | 1x1/3x3 detail and semantic heads, sigmoid attention heads, threshold selection, shallow/deep feature sums, concatenation and projection |
| MSAM, Eqs. (14)-(19) | `MSAM` | Five aligned scale features, GAP, two-layer MLP, trainable group fusion, group spatial gates and three-term residual sum |
| GIMM, Eqs. (20)-(24) | `GIMM`, `NAFBlock` | LayerNorm, gated mobile convolutions and FFN, Q/K/V projection, ReLU channel-transposed attention and residual projection |
| BFFM, Eqs. (25)-(28) | `BFFM` | Main spatial sequence, four GAP supplement tokens, Transformer interaction and removal of supplement tokens |
| Mixture loss, Eqs. (29)-(31) | `MixtureLoss` | Multiclass focal plus soft Dice, each weighted 0.5 by default |

## Cross-scale routing and widths

The encoder outputs five VGG16 scales. Detail/semantic and attention heads project them to a common width, default 64. The first three scales contribute the detail sum; the last two contribute the semantic sum. Each output branch receives both sums resampled to its native scale and concatenated before projection. MSAM, GIMM and BFFM then operate on all five branches. The decoder restores resolution with four skip-fusion blocks and a final classifier.

The article does not specify every intermediate channel count or unambiguously index all CFSM attention heads: Eqs. (3)-(10) and the Fig. 4 description use different stage indices. This release applies one trainable attention head per source scale and explicitly aligns all additions. The interaction width and reduced encoder width are configuration values.

## Threshold selection

The forward gate is Boolean: attention >= threshold. A straight-through derivative through sigmoid attention is used during training so that the attention heads receive gradients. Evaluation uses the hard gate. Threshold starts at 0.5 and is stored in the model checkpoint.

The paper states that the threshold changes with loss but does not give the update formula. This release uses:

```text
improvement = (loss_ema - current_loss) / max(abs(loss_ema), 1e-6)
target = clamp(0.5 + rate * tanh(improvement), 0.1, 0.9)
threshold = 0.9 * threshold + 0.1 * target
loss_ema = 0.9 * loss_ema + 0.1 * current_loss
```

The first finite loss initializes the EMA. Updates happen after optimizer steps, never during evaluation. `--threshold-rate` defaults to 0.05; zero fixes the threshold at 0.5. This rule and the straight-through derivative are explicit release settings, not an update formula recovered from the article.

## Attention settings

MSAM projects each of five feature maps to a common width C. The MLP has input/output 5C and reduction ratio 16, with a minimum hidden width of eight. Learned softmax weights over the C channels in each scale group fuse the MLP outputs into one shared gate per scale. Spatial attention produces five position maps, each broadcast across the corresponding C channels. The three terms S, channel-calibrated S and spatial-calibrated S are summed, then projected to C.

GIMM uses two pre-normalized gated residual paths. The mobile path has pointwise expansion, depthwise 3x3 convolution, pairwise element multiplication, dropout and projection. The FFN uses pointwise expansion, the same simple gate, dropout and projection. Dropout defaults to 0.1. Q/K/V use pointwise and grouped spatial convolution. ReLU replaces softmax in the CxC correlation map. Spatial averaging by H*W stabilizes the correlation magnitude, and the positive learned scale is initialized to sqrt(C). This extra spatial normalization is a release setting relative to the unnormalized expression in Eq. (21).

BFFM uses a pre-normalized four-head Transformer with GELU, FFN expansion ratio four and dropout 0.1. Main branch tokens precede decoding; the other four branches each supply one global pooled token. Full mode (`--fusion-window 0`) attends over all H*W+4 tokens. Windowed mode processes spatial windows separately while retaining the four global supplement tokens in every window. Padding keys are masked and padded outputs discarded. The default window is 32; this memory setting is distinct from input-image sliding-window evaluation and from the article's preprocessing patch size. No absolute positional embedding is added.

## Data and optimization

The default palette follows Fig. 8: water bodies, mountain, land, obstructions, background. Indexed masks are class IDs. Train/validation manifests are checked for duplicate image paths and shared acquisition groups. Split original sources before augmentation. The optional split helper groups related images and approximates a 7:2:1 split.

The loader can repeat each source ten times per epoch with fresh stochastic transforms. This does not assert equivalence to the paper's fixed 1500 augmented images. Augmentation settings are flips at probability 0.5 per axis, rotation in [-20,20] degrees, scale in [0.8,1.2], translations in [-0.1,0.1] normalized coordinates, smooth elastic displacement with probability 0.3 and amplitude 0.02, and Gaussian noise with probability 0.3 and standard deviation [0.005,0.03]. Labels use nearest sampling; out-of-bounds geometric labels are ignored. Images use bilinear sampling. These ranges are configuration choices because their exact values are not listed in the paper.

The implementation uses SGD (lr=0.001, momentum=0.9, weight_decay=0.05), cosine annealing over 200 epochs and batch size eight. A local VGG16 weight loader supports pretrained initialization. Convolutions elsewhere use Kaiming-normal initialization. Focal gamma is two, alpha is uniform unless supplied; soft Dice averages over all configured classes and excludes ignored pixels. Epsilon is 1e-6. Gradient clipping is disabled by default and can be enabled with `--clip-grad`.

## Experiment records

Checkpoint files preserve architecture, parameters, threshold/EMA, optimizer and scheduler state. Training history stores the loss, learning rate, threshold and validation metrics. Seeds are set per epoch, including worker initialization and shuffle seeds. Repeatability across hardware or PyTorch versions is not guaranteed. Save the class mapping, pretrained-weight identity, source split lists, threshold rule, fusion window and inference tiling with real-dataset results.

Software validation is documented in VALIDATION.md. No paper-table accuracy, real-scene robustness, original split membership or historical MMSegmentation configuration is established by synthetic tests.
