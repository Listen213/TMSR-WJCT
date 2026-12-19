# Baseline reimplementation notes

## UATFSN

Reference: Chen et al., *Lightweight underwater acoustic time-frequency separation network for efficient marine target recognition*, Ocean Engineering 343 (2026), 123234. DOI: 10.1016/j.oceaneng.2025.123234.

Publicly specified elements reproduced here:

- channel shuffle before branch split;
- parallel frequency and temporal anisotropic paths;
- 3×1 / 1×3 optimal kernel choice;
- Adaptive Residual Normalization;
- two stride-2 stem convolutions;
- nine TFSC blocks over four stages;
- progressive channel expansion;
- 1×1 classification projection + global average pooling.

The original paper used different clip durations/splits. This project intentionally keeps the **manuscript's 3-s front-end and strict group-disjoint protocols** so the comparison isolates the classifier architecture. Therefore label results as `UATFSN (our reimplementation)`.

## LHK-Net

Reference: Sun et al., *Efficient and Interpretable Underwater Acoustic Target Recognition Using a Lightweight Heterogeneous Kernel Network*, Journal of Marine Science and Engineering 14 (2026), 1561. DOI: 10.3390/jmse14171561.

Publicly specified elements reproduced here:

- Macro/Meso/Micro 7×7 / 5×5 / 3×3 branches;
- residual depthwise-separable convolution;
- dual-domain Time-Frequency Attention;
- channel-wise ASKF soft selection;
- auxiliary branch CE;
- diversity regularization;
- 5-epoch main-loss warmup and later joint objective;
- parameter footprint targeted near the reported 0.82M.

The original LHK-Net uses 6-s / 128×128 Mel inputs and a file-level split. This project uses the manuscript's 3-s / 128×47 front-end and strict split for architecture-controlled comparison. Label it `LHK-Net (our reimplementation)`.

## Why these two

They directly close the reviewer concern that the strict same-protocol table previously contained only generic ResNet/EfficientNet/CRNN baselines. UATFSN represents recent time-frequency-decoupled ultra-light UATR, while LHK-Net represents recent multi-scale domain-specific lightweight UATR.
