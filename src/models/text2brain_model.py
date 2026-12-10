import torch
import torch.nn as nn
from .decoder import BrainDecoder
import transformers


class Text2BrainModel(nn.Module):
    def __init__(self, out_channels, fc_channels, decoder_filters, pretrained_bert_dir, decoder_act_fn=nn.Sigmoid, drop_p=0.5, decoder_input_shape=[4, 5, 4], output_activation="none", output_batchnorm=True, freeze_encoder=False):
        super().__init__()
        self.out_channels = out_channels
        self.fc_channels = fc_channels
        self.decoder_filters = decoder_filters
        self.decoder_input_shape = decoder_input_shape
        self.drop_p = drop_p
        self.freeze_encoder = freeze_encoder

        self.encoder = transformers.BertModel.from_pretrained(pretrained_bert_dir)
        if self.freeze_encoder:
            for parameter in self.encoder.parameters():
                parameter.requires_grad = False
            self.encoder.eval()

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


    def forward(self, input_ids, attention_mask):
        if self.freeze_encoder:
            with torch.no_grad():
                encoder_outputs = self.encoder(input_ids, attention_mask=attention_mask)
        else:
            encoder_outputs = self.encoder(input_ids, attention_mask=attention_mask)
        embedding = encoder_outputs.pooler_output

        x = self.dropout(embedding)
        x = self.fc(x)
        x = self.dropout(x)
        x = self.relu(x)

        decoder_tensor_shape = [-1, self.fc_channels] + self.decoder_input_shape
        x = x.view(decoder_tensor_shape)

        out = self.decoder(x)

        return out

    def train(self, mode: bool = True):
        """Keep a frozen SciBERT encoder in eval mode.

        Args:
            mode (bool): Training mode for the projection and decoder.

        Returns:
            Text2BrainModel: This module.
        """
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self
    
    
        
