import torch
import torch.nn as nn
from .decoder import BrainDecoder
import transformers


def mean_pool_token_embeddings(
    token_embeddings: torch.Tensor, attention_mask: torch.Tensor
) -> torch.Tensor:
    """Average token embeddings, ignoring padding tokens.

    Args:
        token_embeddings (torch.Tensor): Encoder states, shape ``(batch, length, hidden)``.
        attention_mask (torch.Tensor): ``1`` for real tokens and ``0`` for padding.

    Returns:
        torch.Tensor: One vector per sample, shape ``(batch, hidden)``.
    """
    token_mask = attention_mask.unsqueeze(-1).to(token_embeddings.dtype)
    token_count = token_mask.sum(dim=1).clamp(min=1e-9)
    return (token_embeddings * token_mask).sum(dim=1) / token_count


class Text2BrainModel(nn.Module):
    def __init__(self, out_channels, fc_channels, decoder_filters, pretrained_bert_dir, decoder_act_fn=nn.Sigmoid, drop_p=0.5, decoder_input_shape=[4, 5, 4], output_activation="none", output_batchnorm=True, freeze_encoder=False, encoder_pooling="pooler", unfreeze_encoder_last_n_layers=None):
        super().__init__()
        if encoder_pooling not in {"pooler", "mean"}:
            raise ValueError(f"Unsupported encoder_pooling: {encoder_pooling}")
        self.out_channels = out_channels
        self.fc_channels = fc_channels
        self.decoder_filters = decoder_filters
        self.decoder_input_shape = decoder_input_shape
        self.drop_p = drop_p
        self.freeze_encoder = freeze_encoder
        self.encoder_pooling = encoder_pooling
        self.unfreeze_encoder_last_n_layers = unfreeze_encoder_last_n_layers
        self._frozen_encoder_modules: list[nn.Module] = []

        self.encoder = transformers.BertModel.from_pretrained(pretrained_bert_dir)
        self._apply_encoder_freezing()

        self.fc = nn.Linear(
          in_features=768,
          out_features=self.decoder_input_shape[0]*self.decoder_input_shape[1]*self.decoder_input_shape[2]*self.fc_channels)
        self.dropout = nn.Dropout(self.drop_p)
        self.relu = nn.ReLU()

        self.decoder = BrainDecoder(
            in_channels=self.fc_channels,
            out_channels=1,
            num_filter=self.decoder_filters,
            act_fn=decoder_act_fn,
            output_activation=output_activation,
            output_batchnorm=output_batchnorm,
        )

    def _apply_encoder_freezing(self) -> None:
        """Freeze whole SciBERT blocks, leaving the top ``k`` blocks trainable.

        ``unfreeze_encoder_last_n_layers`` counts complete transformer blocks in
        ``encoder.encoder.layer``, from the top of the stack. Embeddings stay
        frozen in that mode. The pooler stays trainable only when the model
        reads ``pooler_output``.
        """
        unfreeze_encoder_last_n_layers = self.unfreeze_encoder_last_n_layers
        if unfreeze_encoder_last_n_layers is None:
            if not self.freeze_encoder:
                self._frozen_encoder_modules = []
                return
            unfreeze_encoder_last_n_layers = 0
        if unfreeze_encoder_last_n_layers == 0:
            for parameter in self.encoder.parameters():
                parameter.requires_grad = False
            self.encoder.eval()
            self._frozen_encoder_modules = [self.encoder]
            return
        transformer_blocks = list(self.encoder.encoder.layer)
        if unfreeze_encoder_last_n_layers > len(transformer_blocks):
            raise ValueError(
                f"unfreeze_encoder_last_n_layers={unfreeze_encoder_last_n_layers} exceeds "
                f"the {len(transformer_blocks)} SciBERT transformer blocks"
            )
        frozen_modules = [
            self.encoder.embeddings,
            *transformer_blocks[:-unfreeze_encoder_last_n_layers],
        ]
        if self.encoder_pooling != "pooler":
            frozen_modules.append(self.encoder.pooler)
        for module in frozen_modules:
            for parameter in module.parameters():
                parameter.requires_grad = False
            module.eval()
        self._frozen_encoder_modules = frozen_modules

    def forward(self, input_ids, attention_mask):
        encoder_is_frozen = not any(
            parameter.requires_grad for parameter in self.encoder.parameters()
        )
        if encoder_is_frozen:
            with torch.no_grad():
                encoder_outputs = self.encoder(input_ids, attention_mask=attention_mask)
        else:
            encoder_outputs = self.encoder(input_ids, attention_mask=attention_mask)
        if self.encoder_pooling == "pooler":
            embedding = encoder_outputs.pooler_output
        else:
            embedding = mean_pool_token_embeddings(
                encoder_outputs.last_hidden_state, attention_mask
            )

        x = self.dropout(embedding)
        x = self.fc(x)
        x = self.dropout(x)
        x = self.relu(x)

        decoder_tensor_shape = [-1, self.fc_channels] + self.decoder_input_shape
        x = x.view(decoder_tensor_shape)

        out = self.decoder(x)

        return out

    def train(self, mode: bool = True):
        """Keep frozen SciBERT blocks in eval mode.

        Args:
            mode (bool): Training mode for the projection, decoder, and any
                unfrozen encoder blocks.

        Returns:
            Text2BrainModel: This module.
        """
        super().train(mode)
        for module in self._frozen_encoder_modules:
            module.eval()
        return self
