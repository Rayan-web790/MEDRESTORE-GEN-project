"""
MedRestore Gen — RED-CNN Baseline (Chen et al., 2017)

Reference:
    Chen, H., Zhang, Y., Kalra, M. K., Lin, F., Chen, Y., Liao, P., Zhou, J.,
    & Wang, G. (2017). Low-Dose CT With a Residual Encoder-Decoder
    Convolutional Neural Network. IEEE Transactions on Medical Imaging,
    36(12), 2524-2535. DOI: 10.1109/TMI.2017.2715284

Architecture (adapted):
    - Encoder-decoder with 10 convolutional layers (5 enc + 5 dec)
    - Strided convolutions (stride 2) for downsampling, transposed convolutions
      (stride 2) for upsampling
    - Residual/skip connections: element-wise addition between encoder and
      corresponding decoder feature maps at the same spatial resolution
    - No pooling or unpooling layers
    - ReLU activation after each conv/deconv (except final output layer)
    - No batch normalization (as in original paper)
    - Single-channel input and output

Adaptations for this project:
    - Input patch size: 128x128 (vs. 512x512 in paper) — for consistency with P2
    - Input normalization: [-1, 1] (vs. [0, 1] in paper) — for consistency with P2
    - Loss: L1 (MAE) instead of L2 (MSE) — for fair comparison with P2
    - Filter count: 64 throughout (original uses 64-96)
    - Dose conditioning: NOT used (RED-CNN has no dose conditioning; P2 uses it)
    - Output clipped to [-1, 1] (consistent with P2)

Dose conditioning difference:
    P2 uses a ConditioningMLP to inject dose fraction. RED-CNN has no such
    mechanism. This is an unavoidable architectural difference. The comparison
    is made fair by using identical evaluation metrics and patient-level
    aggregation, not by forcing identical architectures.
"""

import torch
import torch.nn as nn


class REDCNN(nn.Module):
    """
    Residual Encoder-Decoder Convolutional Neural Network for CT denoising.

    Args:
        in_channels: number of input channels (1 for CT)
        out_channels: number of output channels (1 for CT)
        base_filters: number of filters in conv layers (default 64)
    """

    def __init__(self, in_channels=1, out_channels=1, base_filters=64):
        super().__init__()

        f = base_filters

        # Encoder (5 layers, stride 2 downsampling)
        self.enc1 = nn.Conv2d(in_channels, f, kernel_size=3, stride=2, padding=1)
        self.enc2 = nn.Conv2d(f, f, kernel_size=3, stride=2, padding=1)
        self.enc3 = nn.Conv2d(f, f, kernel_size=3, stride=2, padding=1)
        self.enc4 = nn.Conv2d(f, f, kernel_size=3, stride=2, padding=1)
        self.enc5 = nn.Conv2d(f, f, kernel_size=3, stride=2, padding=1)

        # Decoder (5 layers, stride 2 upsampling via transposed conv)
        self.dec1 = nn.ConvTranspose2d(f, f, kernel_size=3, stride=2, padding=1, output_padding=1)
        self.dec2 = nn.ConvTranspose2d(f, f, kernel_size=3, stride=2, padding=1, output_padding=1)
        self.dec3 = nn.ConvTranspose2d(f, f, kernel_size=3, stride=2, padding=1, output_padding=1)
        self.dec4 = nn.ConvTranspose2d(f, f, kernel_size=3, stride=2, padding=1, output_padding=1)
        self.dec5 = nn.ConvTranspose2d(f, out_channels, kernel_size=3, stride=2, padding=1, output_padding=1)

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        # Encoder
        e1 = self.relu(self.enc1(x))
        e2 = self.relu(self.enc2(e1))
        e3 = self.relu(self.enc3(e2))
        e4 = self.relu(self.enc4(e3))
        e5 = self.relu(self.enc5(e4))

        # Decoder with skip connections (residual addition)
        d1 = self.relu(self.dec1(e5) + e4)
        d2 = self.relu(self.dec2(d1) + e3)
        d3 = self.relu(self.dec3(d2) + e2)
        d4 = self.relu(self.dec4(d3) + e1)
        d5 = self.dec5(d4)  # no activation on output

        # Clip to [-1, 1] (consistent with P2)
        out = torch.clamp(d5, -1.0, 1.0)
        return out


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = REDCNN(in_channels=1, out_channels=1, base_filters=64)
    print(f"REDCNN parameters: {count_parameters(model):,}")
    x = torch.randn(2, 1, 128, 128)
    y = model(x)
    print(f"Input: {x.shape} -> Output: {y.shape}")
    print(f"Output range: [{y.min().item():.4f}, {y.max().item():.4f}]")
