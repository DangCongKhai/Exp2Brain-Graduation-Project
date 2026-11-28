import torch
import torch.nn as nn


class SimpleConvResBlock3D(nn.Module):
    def __init__(self, in_channels, out_channels, act_fn, use_batchnorm=True):
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=1, padding=2)
        self.use_batchnorm = use_batchnorm
        self.bn1 = nn.BatchNorm3d(out_channels)
        self.act_fn = act_fn
        
    def forward(self, input_):
        out = self.conv1(input_)
        if self.use_batchnorm:
            out = self.bn1(out)
        out = self.act_fn(out)
        return out


class ConvResBlock3D(nn.Module):
    def __init__(self, in_channels, out_channels, act_fn):
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm3d(out_channels)
        self.act_fn = act_fn
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm3d(out_channels)

    def forward(self, input_):
        identity = self.conv1(input_)
        residue = self.bn1(identity)
        residue = self.act_fn(residue)
        residue = self.conv2(residue)
        out = identity + residue
        out = self.bn2(out)
        out = self.act_fn(out)
        return out


class TransConvResBlock3D(nn.Module):
    def __init__(self, in_channels, out_channels, act_fn):
        super().__init__()
        self.trans_conv1 = nn.ConvTranspose3d(in_channels, out_channels, kernel_size=4, stride=2, padding=1, output_padding=1)
        self.bn1 = nn.BatchNorm3d(out_channels)
        self.act_fn = act_fn

    def forward(self, input_):
        out = self.trans_conv1(input_)
        out = self.bn1(out)
        out = self.act_fn(out)
        return out


def build_output_activation(output_activation: str) -> nn.Module:
    if output_activation == "none":
        return nn.Identity()
    if output_activation == "sigmoid":
        return nn.Sigmoid()
    if output_activation == "relu":
        return nn.ReLU()
    if output_activation == "hardtanh_0_1":
        return nn.Hardtanh(min_val=0.0, max_val=1.0)
    raise ValueError(f"Unsupported output_activation: {output_activation}")


class BrainDecoder(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        act_fn=nn.Sigmoid,
        num_filter=256,
        output_activation: str = "none",
        output_batchnorm: bool = True,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_filter = num_filter
        hidden_act = nn.Hardtanh(min_val=-6, max_val=6)

        self.trans_1 = TransConvResBlock3D(self.in_channels, self.num_filter, hidden_act)
        self.trans_2 = TransConvResBlock3D(self.num_filter, self.num_filter // 2, hidden_act)
        self.trans_3 = TransConvResBlock3D(
            self.num_filter // 2, self.num_filter // 4, hidden_act
        )

        self.out = SimpleConvResBlock3D(
            self.num_filter // 4,
            self.out_channels,
            build_output_activation(output_activation),
            use_batchnorm=output_batchnorm,
        )
        

    def forward(self, input_):
        up_1 = self.trans_1(input_)
        up_2 = self.trans_2(up_1)
        up_3 = self.trans_3(up_2)

        out = self.out(up_3)

        return out[:, :, 1:, 1:, 1:]

