# Validation record

Checked on 2026-12-06 (Asia/Shanghai), Windows, Python 3.12.16, PyTorch 2.5.1+cpu, NumPy 2.3.5, Pillow 13.0.0 and pytest 9.2.0. All executed model checks used CPU.

## Automated checks

```text
python -m pytest -q
15 passed in 12.00s
```

The test suite covers:

- Complete forward/backward propagation on 32x32 and 35x49 inputs, including finite gradients for every trainable parameter.
- Checkpoint round-trip prediction equivalence and persisted adaptive threshold/EMA.
- Agreement between full BFFM and a single window covering the whole feature map.
- Finite gradients through multi-window BFFM with padded boundaries.
- All-ignore loss behavior, a confident correct prediction, and manually calculated mIoU/mPA.
- Default five-class RGB palette decoding and synchronized geometric augmentation with valid class IDs.
- Rejection of overlapping train/validation acquisition groups.
- VGG16 tensor-key mapping with a synthetic weight fixture and rejection of incompatible shapes.
- Sliding-window inference on a 37x49 image.
- Separate forward checks disabling CFSM, MSAM, GIMM or BFFM.
- Deterministic source-group splitting, complete source-image coverage and disjoint group memberships across all three splits.
- End-to-end demo command: two synthetic training updates, finite losses, ID/color correspondence, readable output images and embedded offline HTML controls.

## Interactive demonstration

The default `python examples/demo.py` completed 40 synthetic training updates and produced the full offline report in approximately 11 seconds on the recorded CPU run. The generated preview and report are included in `docs/`. A separate invocation loaded a saved five-class checkpoint, predicted a supplied image, and exported its report without demo training. The HTML opacity slider and prediction visibility toggle were exercised in a local browser. Synthetic demo scores are not real-sonar benchmark results.

## Executed CLI pipeline

Synthetic images were generated with `prepare_data.py demo --size 64`. Training used five classes, base=8, channels=8, fusion_window=4, repeat=1 and batch size two. Training augmentation remained enabled.

1. One epoch completed, writing checkpoints, configuration and history.
2. A separate CLI invocation restored `last.pt`, extended the schedule to two total epochs and completed the second epoch with a positive learning rate.
3. A separate evaluation invocation restored `best.pt`, evaluated held-out synthetic test images with tile=32/overlap=8, and wrote metrics JSON.
4. A separate prediction invocation produced both a 64x64 class-ID PNG and a 64x64 color PNG.
5. The default-width five-class model (17,977,351 parameters) completed evaluation-mode inference on a 1x3x64x96 input and produced finite logits of shape 1x5x64x96.

The threshold changed from its initial 0.5 during training and was recorded in history/checkpoint state. Synthetic metric values are not presented as sonar dataset results.

## Release checks and scope

All Python sources passed AST parsing. Release text was checked for Chinese characters and README code fences were checked for balanced delimiters. Archive contents were checked against source files; caches, installed dependencies, generated datasets and checkpoints are excluded.

These checks establish functional software behavior. Real sonar data, the original split IDs, actual pretrained VGG16 weights, full-width training, 200-epoch convergence, CUDA/MMSegmentation execution, noise robustness, FLOPs/FPS and paper-table accuracy were not tested. The attention window, adaptive threshold rule, channel widths, normalization and augmentation settings are described in IMPLEMENTATION.md. The configured GitHub Actions workflow has not been run remotely as part of this local package.
