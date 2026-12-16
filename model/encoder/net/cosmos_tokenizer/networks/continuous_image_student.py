from collections import OrderedDict, namedtuple
from typing import Dict, Union
import torch
from loguru import logger as logging
from torch import nn

from plannn3.model.encoder.net.cosmos_tokenizer.modules import (
    ContinuousFormulation,
    DecoderType,
    EncoderType,
)

NetworkEval = namedtuple("NetworkEval", ["reconstructions", "latent", "down_0", "down_1", "mid"])


class ContinuousImageTokenizer_student(nn.Module):
    def __init__(
        self, z_channels: int, z_factor: int, latent_channels: int, **kwargs
    ) -> None:
        super().__init__()
        self.name = kwargs.get("name", "ContinuousImageTokenizer")
        self.latent_channels = latent_channels

        encoder_name = kwargs.get("encoder", EncoderType.Student.name)
        self.encoder = EncoderType[encoder_name].value(
            z_channels=z_factor * z_channels, **kwargs
        )

        decoder_name = kwargs.get("decoder", DecoderType.Student.name)
        self.decoder = DecoderType[decoder_name].value(z_channels=z_channels, **kwargs)

        self.quant_conv = torch.nn.Conv2d(
            z_factor * z_channels, z_factor * latent_channels, 1
        )
        self.post_quant_conv = torch.nn.Conv2d(latent_channels, z_channels, 1)

        formulation_name = kwargs.get("formulation", ContinuousFormulation.AE.name)
        self.distribution = ContinuousFormulation[formulation_name].value()
        # logging.info(
        #     f"{self.name} based on {formulation_name} formulation, with {kwargs}."
        # )

        num_parameters = sum(param.numel() for param in self.parameters())
        # logging.info(f"model={self.name}, num_parameters={num_parameters:,}")
        # logging.info(
        #     f"z_channels={z_channels}, latent_channels={self.latent_channels}."
        # )

    def encoder_jit(self):
        return nn.Sequential(
            OrderedDict(
                [
                    ("encoder", self.encoder),
                    ("quant_conv", self.quant_conv),
                    ("distribution", self.distribution),
                ]
            )
        )

    def decoder_jit(self):
        return nn.Sequential(
            OrderedDict(
                [
                    ("post_quant_conv", self.post_quant_conv),
                    ("decoder", self.decoder),
                ]
            )
        )

    def last_decoder_layer(self):
        return self.decoder.conv_out

    def encode(self, x):
        h, down_0, down_1= self.encoder(x)
        moments = self.quant_conv(h)
        return moments, down_0, down_1

    def decode(self, z):
        z = self.post_quant_conv(z)
        dec, mid = self.decoder(z)
        return dec, mid

    def forward(self, input) -> Union[Dict[str, torch.Tensor], NetworkEval]:
        latent, down_0, down_1= self.encode(input)
        dec, mid = self.decode(latent)
        if self.training:
            return dict(reconstructions=dec, latent=latent, down_0=down_0, down_1=down_1, mid=mid)
        return NetworkEval(reconstructions=dec, latent=latent, down_0=down_0, down_1=down_1, mid=mid)
