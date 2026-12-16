"""Official Text2Brain architecture used to load the released checkpoint.

The module names match ``ngohgia/text2brain`` so ``best_loss.pth`` loads
without renaming. The released decoder applies a bounded activation on the
output block, and the text encoder is SciBERT.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence


class _OfficialTransConvResBlock3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, act_fn: nn.Module) -> None:
        super().__init__()
        self.trans_conv1 = nn.ConvTranspose3d(
            in_channels,
            out_channels,
            kernel_size=4,
            stride=2,
            padding=1,
            output_padding=1,
        )
        self.bn1 = nn.BatchNorm3d(out_channels)
        self.act_fn = act_fn

    def forward(self, input_: torch.Tensor) -> torch.Tensor:
        out = self.trans_conv1(input_)
        out = self.bn1(out)
        return self.act_fn(out)


class _OfficialSimpleConvResBlock3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, act_fn: nn.Module) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=1, padding=2)
        self.bn1 = nn.BatchNorm3d(out_channels)
        self.act_fn = act_fn

    def forward(self, input_: torch.Tensor) -> torch.Tensor:
        out = self.conv1(input_)
        out = self.bn1(out)
        return self.act_fn(out)


class OfficialImageDecoder(nn.Module):
    """3D decoder from the public Text2Brain release."""

    def __init__(self, in_channels: int, out_channels: int, num_filter: int = 32) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_filter = num_filter
        act_fn = nn.Hardtanh(min_val=-6, max_val=6)
        self.trans_1 = _OfficialTransConvResBlock3D(self.in_channels, self.num_filter, act_fn)
        self.trans_2 = _OfficialTransConvResBlock3D(
            self.num_filter, self.num_filter // 2, act_fn
        )
        self.trans_3 = _OfficialTransConvResBlock3D(
            self.num_filter // 2, self.num_filter // 4, act_fn
        )
        self.out = _OfficialSimpleConvResBlock3D(self.num_filter // 4, self.out_channels, act_fn)

    def forward(self, input_: torch.Tensor) -> torch.Tensor:
        up_1 = self.trans_1(input_)
        up_2 = self.trans_2(up_1)
        up_3 = self.trans_3(up_2)
        out = self.out(up_3)
        return out[:, :, 1:, 1:, 1:]


class OfficialText2BrainModel(nn.Module):
    """SciBERT encoder plus the released 3D decoder."""

    def __init__(
        self,
        pretrained_bert_dir: str,
        fc_channels: int = 64,
        decoder_filters: int = 32,
        drop_p: float = 0.55,
        decoder_input_shape: list[int] | None = None,
    ) -> None:
        super().__init__()
        import transformers

        self.fc_channels = fc_channels
        self.decoder_filters = decoder_filters
        self.decoder_input_shape = decoder_input_shape or [4, 5, 4]
        self.drop_p = drop_p
        self.tokenizer = transformers.BertTokenizer.from_pretrained(pretrained_bert_dir)
        self.encoder = transformers.BertModel.from_pretrained(pretrained_bert_dir)
        flat_size = self.fc_channels
        for axis_size in self.decoder_input_shape:
            flat_size *= axis_size
        self.fc = nn.Linear(in_features=768, out_features=flat_size)
        self.dropout = nn.Dropout(self.drop_p)
        self.relu = nn.ReLU()
        self.decoder = OfficialImageDecoder(
            in_channels=self.fc_channels,
            out_channels=1,
            num_filter=self.decoder_filters,
        )

    def forward(self, texts: tuple[str, ...] | list[str]) -> torch.Tensor:
        batch = [self._tokenize(text) for text in texts]
        attention_mask = pad_sequence(
            [torch.ones(len(tokens)) for tokens in batch],
            batch_first=True,
        )
        input_ids = pad_sequence(batch, batch_first=True)
        device = next(self.parameters()).device
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        encoder_outputs = self.encoder(input_ids, attention_mask=attention_mask)
        embedding = encoder_outputs.pooler_output
        hidden = self.dropout(embedding)
        hidden = self.fc(hidden)
        hidden = self.dropout(hidden)
        hidden = self.relu(hidden)
        decoder_shape = [-1, self.fc_channels, *self.decoder_input_shape]
        hidden = hidden.view(decoder_shape)
        return self.decoder(hidden)

    def _tokenize(self, text: str) -> torch.Tensor:
        return self.tokenizer.encode(
            text,
            add_special_tokens=True,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        ).squeeze(0)


def load_official_state_dict(checkpoint_path: Path | str) -> dict:
    """Read a released Text2Brain checkpoint into a state dict.

    Args:
        checkpoint_path (Path | str): ``.pth`` or ``.safetensors`` file.

    Returns:
        dict: Parameters keyed like ``OfficialText2BrainModel``.
    """
    path = Path(checkpoint_path)
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        state_dict = load_file(path)
    else:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        state_dict = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
    cleaned = {}
    for key, value in state_dict.items():
        cleaned_key = key
        if cleaned_key.startswith("module."):
            cleaned_key = cleaned_key[len("module.") :]
        if cleaned_key.startswith("model."):
            cleaned_key = cleaned_key[len("model.") :]
        cleaned[cleaned_key] = value
    return cleaned
