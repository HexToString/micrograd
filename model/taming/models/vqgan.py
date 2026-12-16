import torch
import torch.nn.functional as F

import importlib

from ..modules.diffusionmodules.model import (
    Encoder,
    Decoder,
    Encoder3d,
    Decoder3d,
    Encoder3dMS,
    Decoder3dMS
)
from ..modules.diffusionmodules.model_mini import Encoder as miniEncoder
from ..modules.diffusionmodules.model_mini import Decoder as miniDecoder
from ..modules.vqvae.quantize import VectorQuantizer2 as VectorQuantizer
from ..modules.vqvae.quantize import GumbelQuantize, ClusterVectorQuntizer2
from ..modules.vqvae.quantize import (
    EMAVectorQuantizer,
    ClusterVectorQuntizer,
    GumbelQuantize,
    CosVectorQuntizer,
    FSQ
)
from ..modules.vqvae.lfq import LFQ
import torch.distributed as dist
import os


ENCODER_MAP = {"vqgan": Encoder, "mini_vqgan": miniEncoder, "3d": Encoder3d, '3dms': Encoder3dMS}

DECODER_MAP = {"vqgan": Decoder, "mini_vqgan": miniDecoder, '3d': Decoder3d, '3dms': Decoder3dMS}


QUANTIZER_MAP = {
    "vq": VectorQuantizer,
    "gumbel": GumbelQuantize,
    "ema": EMAVectorQuantizer,
    "cluster": ClusterVectorQuntizer,
    "cluster2": ClusterVectorQuntizer2,
    "vqcos": CosVectorQuntizer,
    "fsq": FSQ,
    "lfq": LFQ,
}


def get_obj_from_str(string, reload=False):
    module, cls = string.rsplit(".", 1)
    if reload:
        module_imp = importlib.import_module(module)
        importlib.reload(module_imp)
    return getattr(importlib.import_module(module, package=None), cls)


def instantiate_from_config(config):
    if not "target" in config:
        raise KeyError("Expected key `target` to instantiate.")
    return get_obj_from_str(config["target"])(**config.get("params", dict()))


class VQModel(torch.nn.Module):
    def __init__(
        self,
        ddconfig,
        lossconfig,
        n_embed,
        embed_dim,
        ckpt_path=None,
        ignore_keys=[],
        image_key="image",
        colorize_nlabels=None,
        monitor=None,
        remap=None,
        encoder="vqgan",
        decoder="vqgan",
        quantizer="vq",
        sane_index_shape=False,  # tell vector quantizer to return indices as bhw
        max_epochs=-1,
        warm_up=5000,
        decay=2e5,
        encode_only=False,
        **kwargs,
    ):
        super().__init__()
        self.image_key = image_key
        self.warm_up = warm_up
        self.decay = decay
        self.encoder = ENCODER_MAP[encoder](**ddconfig)
        self.decoder = None
        if not encode_only:
            self.decoder = DECODER_MAP[decoder](**ddconfig)
            #self.loss = instantiate_from_config(lossconfig)

        quantizer_type = quantizer
        quantizer = QUANTIZER_MAP[quantizer]

        if quantizer_type == 'fsq':
            self.quantize = quantizer(
                list(n_embed),
                embed_dim,
            )
        elif quantizer_type == 'lfq':
            self.quantize = quantizer(
                dim=embed_dim,
                codebook_size=n_embed,
                **kwargs,
            )
        else:
            self.quantize = quantizer(
                n_embed,
                embed_dim,
                beta=0.25,
                remap=remap,
                sane_index_shape=sane_index_shape,
                **kwargs,
            )

        if os.environ.get("RANK") == "0":
            print(
                f"Use Encoder: {type(self.encoder)},\nDecoder: {type(self.decoder)},\nQuantizer: {quantizer}"
            )

        self.max_epochs = max_epochs
        self.quant_conv = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        if not encode_only:
            self.post_quant_conv = torch.nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)
        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path, ignore_keys=ignore_keys)
        self.image_key = image_key
        if colorize_nlabels is not None:
            assert type(colorize_nlabels) == int
            self.register_buffer("colorize", torch.randn(3, colorize_nlabels, 1, 1))
        if monitor is not None:
            self.monitor = monitor

    def init_from_ckpt(self, path, ignore_keys=list()):
        sd = torch.load(path, map_location="cpu")["state_dict"]
        keys = list(sd.keys())
        for k in keys:
            for ik in ignore_keys:
                if k.startswith(ik):
                    print("Deleting key {} from state_dict.".format(k))
                    del sd[k]
        self.load_state_dict(sd, strict=False)
        print(f"Restored from {path}")

    def encode(self, x):
        h = self.encoder(x)
        h = self.quant_conv(h)
        quant, emb_loss, info = self.quantize(h)
        return quant, emb_loss, info

    def decode(self, quant):
        quant = self.post_quant_conv(quant)
        dec = self.decoder(quant)
        return dec

    def decode_code(self, code_b):
        quant_b = self.quantize.embed_code(code_b)
        dec = self.decode(quant_b)
        return dec

    def forward(self, input):
        quant, diff, _ = self.encode(input)
        dec = self.decode(quant)
        return dec, diff

    def get_input(self, batch, k):
        if k is None:
            x = batch
        else:
            x = batch[k]
        if len(x.shape) == 3:
            x = x[..., None]

        if len(x.shape) == 5:
            x = x.permute(0, 2, 1, 3, 4).to(memory_format=torch.contiguous_format)
        else:
            x = x.permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format)
        return x.float()

    def training_step(self, batch, batch_idx, optimizer_idx):
        x = self.get_input(batch, self.image_key)
        xrec, qloss = self(x)

        if optimizer_idx == 0:
            # autoencode
            aeloss, log_dict_ae = self.loss(
                qloss,
                x,
                xrec,
                optimizer_idx,
                self.global_step,
                last_layer=self.get_last_layer(),
                split="train",
            )

            self.log(
                "train/aeloss",
                aeloss,
                prog_bar=True,
                logger=True,
                on_step=True,
                on_epoch=True,
            )
            self.log_dict(
                log_dict_ae, prog_bar=False, logger=True, on_step=True, on_epoch=True
            )
            return aeloss

        if optimizer_idx == 1:
            # discriminator
            discloss, log_dict_disc = self.loss(
                qloss,
                x,
                xrec,
                optimizer_idx,
                self.global_step,
                last_layer=self.get_last_layer(),
                split="train",
            )
            self.log(
                "train/discloss",
                discloss,
                prog_bar=True,
                logger=True,
                on_step=True,
                on_epoch=True,
            )
            self.log_dict(
                log_dict_disc, prog_bar=False, logger=True, on_step=True, on_epoch=True
            )
            return discloss

    def validation_step(self, batch, batch_idx):
        x = self.get_input(batch, self.image_key)
        xrec, qloss = self(x)
        aeloss, log_dict_ae = self.loss(
            qloss,
            x,
            xrec,
            0,
            self.global_step,
            last_layer=self.get_last_layer(),
            split="val",
        )

        discloss, log_dict_disc = self.loss(
            qloss,
            x,
            xrec,
            1,
            self.global_step,
            last_layer=self.get_last_layer(),
            split="val",
        )
        rec_loss = log_dict_ae["val/rec_loss"]
        self.log(
            "val/rec_loss",
            rec_loss,
            prog_bar=True,
            logger=True,
            on_step=True,
            on_epoch=True,
            sync_dist=True,
        )
        self.log(
            "val/aeloss",
            aeloss,
            prog_bar=True,
            logger=True,
            on_step=True,
            on_epoch=True,
            sync_dist=True,
        )
        self.log_dict(log_dict_ae)
        self.log_dict(log_dict_disc)
        return self.log_dict

    def configure_optimizers(self):
        lr = self.learning_rate
        opt_ae = torch.optim.Adam(
            list(self.encoder.parameters())
            + list(self.decoder.parameters())
            + list(self.quantize.parameters())
            + list(self.quant_conv.parameters())
            + list(self.post_quant_conv.parameters()),
            lr=lr,
            betas=(0.5, 0.9),
        )
        opt_disc = torch.optim.Adam(
            self.loss.discriminator.parameters(), lr=lr, betas=(0.5, 0.9)
        )

        if self.decay > 0:
            # GAIA: warmup to 1e-4, linear decay to 1e-5
            lambdaf = (
                lambda step: step / self.warm_up
                if step < self.warm_up
                else max((self.decay - step) / self.decay, 0.1)
            )
            scheduler_ae = torch.optim.lr_scheduler.LambdaLR(opt_ae, lr_lambda=lambdaf)
            scheduler_disc = torch.optim.lr_scheduler.LambdaLR(
                opt_disc, lr_lambda=lambdaf
            )
            return [opt_ae, opt_disc], [
                {
                    "scheduler": scheduler_ae,
                    "interval": "step",
                },
                {
                    "scheduler": scheduler_disc,
                    "interval": "step",
                },
            ]

        return [opt_ae, opt_disc], []

    def get_last_layer(self):
        return self.decoder.conv_out.weight

    def log_images(self, batch, **kwargs):
        log = dict()
        x = self.get_input(batch, self.image_key)
        x = x.to(self.device)
        xrec, _ = self(x)

        # print('>', xrec.shsape)
        if xrec.shape[1] == 6 and x.shape[1] == 3:
            xrec = xrec[:, :3]
        elif len(x.shape) > 4:
            # colorize with random projection
            # print(x.shape)
            x = x[:, :, 0]
            xrec = xrec[:, :, 0]
            # print(x.shape, xrec.shape)
            # x = self.to_rgb(x)
            # xrec = self.to_rgb(xrec)

        # print('>>', x.shape, xrec.shape)
        log["inputs"] = x
        log["reconstructions"] = xrec
        return log

    @torch.no_grad()
    def to_rgb(self, x):
        # assert self.image_key == "segmentation"
        if not hasattr(self, "colorize"):
            self.register_buffer("colorize", torch.randn(3, x.shape[1], 1, 1).to(x))
        x = F.conv2d(x, weight=self.colorize)
        x = 2.0 * (x - x.min()) / (x.max() - x.min()) - 1.0
        return x

class VQRasterModel(VQModel):
    def training_step(self, batch, batch_idx):
        x = self.get_input(batch, self.image_key)
        xrec, qloss = self(x)

        aeloss, log_dict_ae = self.loss(
            qloss,
            x,
            xrec,
            self.global_step,
            last_layer=self.get_last_layer(),
            split="train",
        )

        self.log(
            "train/aeloss",
            aeloss,
            prog_bar=True,
            logger=True,
            on_step=True,
            on_epoch=True,
        )
        self.log_dict(
            log_dict_ae, prog_bar=False, logger=True, on_step=True, on_epoch=True
        )
        return aeloss

    def validation_step(self, batch, batch_idx):
        x = self.get_input(batch, self.image_key)
        xrec, qloss = self(x)
        aeloss, log_dict_ae = self.loss(
            qloss,
            x,
            xrec,
            0,
            self.global_step,
            last_layer=self.get_last_layer(),
            split="val",
        )

        self.log(
            "val/aeloss",
            aeloss,
            prog_bar=True,
            logger=True,
            on_step=True,
            on_epoch=True,
            sync_dist=True,
        )
        self.log_dict(log_dict_ae)
        return self.log_dict

    def configure_optimizers(self):
        lr = self.learning_rate
        opt_ae = torch.optim.Adam(
            list(self.encoder.parameters())
            + list(self.decoder.parameters())
            + list(self.quantize.parameters())
            + list(self.quant_conv.parameters())
            + list(self.post_quant_conv.parameters()),
            lr=lr,
            betas=(0.5, 0.9),
        )

        if self.max_epochs > 0:
            # GAIA: warmup to 1e-4, linear decay to 1e-5
            lambdaf = (
                lambda step: step / 5000
                if step < 5000
                else max((2e5 - step) / 2e5, 0.1)
            )
            scheduler_ae = torch.optim.lr_scheduler.LambdaLR(opt_ae, lr_lambda=lambdaf)
            return [opt_ae], [
                {
                    "scheduler": scheduler_ae,
                    "interval": "step",
                }
            ]

        return [opt_ae], []

    def log_images(self, batch, **kwargs):
        log = dict()
        x = self.get_input(batch, self.image_key)
        x = x.to(self.device)
        xrec, _ = self(x)
        if x.shape[1] > 3:
            # colorize with random projection
            assert xrec.shape[1] > 3
            x = self.to_rgb(x)
            xrec = self.to_rgb(xrec.sigmoid())
        log["inputs"] = x
        log["reconstructions"] = xrec
        return log


class VQDistillModel(VQModel):
    def __init__(self, distill_size="dino_vits16", distill_weight=1.0, distill_loss='cos', encode_only=False, *args, **kwargs):
        super().__init__(*args, **kwargs, encode_only=encode_only)
        if not encode_only:
            self.dino_backbone = [
                torch.hub.load("facebookresearch/dino:main", distill_size)
            ]
            self.predict_layer = torch.nn.Sequential(
                torch.nn.Linear(kwargs["embed_dim"], 384), torch.nn.LayerNorm(384),torch.nn.GELU(),
                torch.nn.Linear(384, 384), torch.nn.LayerNorm(384)
            )
            self.distill_weight = distill_weight
            self.distill_loss = distill_loss

    def forward_dino(self, x):
        self.dino_backbone[0].to(x.device)
        x = self.dino_backbone[0].prepare_tokens(x)
        for blk in self.dino_backbone[0].blocks[:-1]:
            # skip the last layer
            x = blk(x)
        x = self.dino_backbone[0].norm(x)
        return x[:, 1:]

    def update_loss_dict(self, l_dict, loss_d):
        if "train/total_loss" in l_dict:
            l_dict["train/total_loss"] += loss_d
        l_dict["train/loss_distill"] = loss_d
        return l_dict

    def training_step(self, batch, batch_idx, optimizer_idx):
        x = self.get_input(batch, self.image_key)
        quant, qloss, _ = self.encode(x)
        xrec = self.decode(quant)

        if optimizer_idx == 0:
            distill_target = self.forward_dino(x)
            predict_feat = quant.flatten(2).permute(0, 2, 1)
            predict_feat = self.predict_layer(predict_feat)

            if self.distill_loss == 'cos':
                loss_dino = (
                    -F.cosine_similarity(distill_target, predict_feat, dim=2)
                    # F.mse_loss(distill_target, predict_feat)
                ).mean() * self.distill_weight
            elif self.distill_loss == 'mse':
                loss_dino = (
                    F.mse_loss(distill_target, predict_feat)
                ).mean() * self.distill_weight
            else:
                raise Exception(f"Unknown distill loss {self.distill_loss}")

            # autoencode
            aeloss, log_dict_ae = self.loss(
                qloss,
                x,
                xrec,
                optimizer_idx,
                self.global_step,
                last_layer=self.get_last_layer(),
                split="train",
            )

            aeloss += loss_dino
            log_dict_ae = self.update_loss_dict(log_dict_ae, loss_dino)

            self.log(
                "train/aeloss",
                aeloss,
                prog_bar=True,
                logger=True,
                on_step=True,
                on_epoch=True,
            )
            self.log_dict(
                log_dict_ae, prog_bar=False, logger=True, on_step=True, on_epoch=True
            )
            return aeloss

        if optimizer_idx == 1:
            # discriminator
            discloss, log_dict_disc = self.loss(
                qloss,
                x,
                xrec,
                optimizer_idx,
                self.global_step,
                last_layer=self.get_last_layer(),
                split="train",
            )

            self.log(
                "train/discloss",
                discloss,
                prog_bar=True,
                logger=True,
                on_step=True,
                on_epoch=True,
            )
            self.log_dict(
                log_dict_disc, prog_bar=False, logger=True, on_step=True, on_epoch=True
            )
            return discloss


class VQSegmentationModel(VQModel):
    def __init__(self, n_labels, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.register_buffer("colorize", torch.randn(3, n_labels, 1, 1))

    def configure_optimizers(self):
        lr = self.learning_rate
        opt_ae = torch.optim.Adam(
            list(self.encoder.parameters())
            + list(self.decoder.parameters())
            + list(self.quantize.parameters())
            + list(self.quant_conv.parameters())
            + list(self.post_quant_conv.parameters()),
            lr=lr,
            betas=(0.5, 0.9),
        )
        return opt_ae

    def training_step(self, batch, batch_idx):
        x = self.get_input(batch, self.image_key)
        xrec, qloss = self(x)
        aeloss, log_dict_ae = self.loss(qloss, x, xrec, split="train")
        self.log_dict(
            log_dict_ae, prog_bar=False, logger=True, on_step=True, on_epoch=True
        )
        return aeloss

    def validation_step(self, batch, batch_idx):
        x = self.get_input(batch, self.image_key)
        xrec, qloss = self(x)
        aeloss, log_dict_ae = self.loss(qloss, x, xrec, split="val")
        self.log_dict(
            log_dict_ae, prog_bar=False, logger=True, on_step=True, on_epoch=True
        )
        total_loss = log_dict_ae["val/total_loss"]
        self.log(
            "val/total_loss",
            total_loss,
            prog_bar=True,
            logger=True,
            on_step=True,
            on_epoch=True,
            sync_dist=True,
        )
        return aeloss

    @torch.no_grad()
    def log_images(self, batch, **kwargs):
        log = dict()
        x = self.get_input(batch, self.image_key)
        x = x.to(self.device)
        xrec, _ = self(x)
        if x.shape[1] > 3:
            # colorize with random projection
            assert xrec.shape[1] > 3
            # convert logits to indices
            xrec = torch.argmax(xrec, dim=1, keepdim=True)
            xrec = F.one_hot(xrec, num_classes=x.shape[1])
            xrec = xrec.clone().squeeze(1).permute(0, 3, 1, 2).float()
            x = self.to_rgb(x)
            xrec = self.to_rgb(xrec)
        log["inputs"] = x
        log["reconstructions"] = xrec
        return log


class VQNoDiscModel(VQModel):
    def __init__(
        self,
        ddconfig,
        lossconfig,
        n_embed,
        embed_dim,
        ckpt_path=None,
        ignore_keys=[],
        image_key="image",
        colorize_nlabels=None,
    ):
        super().__init__(
            ddconfig=ddconfig,
            lossconfig=lossconfig,
            n_embed=n_embed,
            embed_dim=embed_dim,
            ckpt_path=ckpt_path,
            ignore_keys=ignore_keys,
            image_key=image_key,
            colorize_nlabels=colorize_nlabels,
        )


    def configure_optimizers(self):
        optimizer = torch.optim.Adam(
            list(self.encoder.parameters())
            + list(self.decoder.parameters())
            + list(self.quantize.parameters())
            + list(self.quant_conv.parameters())
            + list(self.post_quant_conv.parameters()),
            lr=self.learning_rate,
            betas=(0.5, 0.9),
        )
        return optimizer


class GumbelVQ(VQModel):
    def __init__(
        self,
        ddconfig,
        lossconfig,
        n_embed,
        embed_dim,
        temperature_scheduler_config,
        ckpt_path=None,
        ignore_keys=[],
        image_key="image",
        colorize_nlabels=None,
        monitor=None,
        kl_weight=1e-8,
        remap=None,
    ):
        z_channels = ddconfig["z_channels"]
        super().__init__(
            ddconfig,
            lossconfig,
            n_embed,
            embed_dim,
            ckpt_path=None,
            ignore_keys=ignore_keys,
            image_key=image_key,
            colorize_nlabels=colorize_nlabels,
            monitor=monitor,
        )

        self.loss.n_classes = n_embed
        self.vocab_size = n_embed

        self.quantize = GumbelQuantize(
            z_channels,
            embed_dim,
            n_embed=n_embed,
            kl_weight=kl_weight,
            temp_init=1.0,
            remap=remap,
        )

        self.temperature_scheduler = instantiate_from_config(
            temperature_scheduler_config
        )  # annealing of temp

        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path, ignore_keys=ignore_keys)

    def temperature_scheduling(self):
        self.quantize.temperature = self.temperature_scheduler(self.global_step)

    def encode_to_prequant(self, x):
        h = self.encoder(x)
        h = self.quant_conv(h)
        return h

    def decode_code(self, code_b):
        raise NotImplementedError

    def training_step(self, batch, batch_idx, optimizer_idx):
        self.temperature_scheduling()
        x = self.get_input(batch, self.image_key)
        xrec, qloss = self(x)

        if optimizer_idx == 0:
            # autoencode
            aeloss, log_dict_ae = self.loss(
                qloss,
                x,
                xrec,
                optimizer_idx,
                self.global_step,
                last_layer=self.get_last_layer(),
                split="train",
            )

            self.log_dict(
                log_dict_ae, prog_bar=False, logger=True, on_step=True, on_epoch=True
            )
            self.log(
                "temperature",
                self.quantize.temperature,
                prog_bar=False,
                logger=True,
                on_step=True,
                on_epoch=True,
            )
            return aeloss

        if optimizer_idx == 1:
            # discriminator
            discloss, log_dict_disc = self.loss(
                qloss,
                x,
                xrec,
                optimizer_idx,
                self.global_step,
                last_layer=self.get_last_layer(),
                split="train",
            )
            self.log_dict(
                log_dict_disc, prog_bar=False, logger=True, on_step=True, on_epoch=True
            )
            return discloss

    def validation_step(self, batch, batch_idx):
        x = self.get_input(batch, self.image_key)
        xrec, qloss = self(x, return_pred_indices=True)
        aeloss, log_dict_ae = self.loss(
            qloss,
            x,
            xrec,
            0,
            self.global_step,
            last_layer=self.get_last_layer(),
            split="val",
        )

        discloss, log_dict_disc = self.loss(
            qloss,
            x,
            xrec,
            1,
            self.global_step,
            last_layer=self.get_last_layer(),
            split="val",
        )
        rec_loss = log_dict_ae["val/rec_loss"]
        self.log(
            "val/rec_loss",
            rec_loss,
            prog_bar=True,
            logger=True,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        self.log(
            "val/aeloss",
            aeloss,
            prog_bar=True,
            logger=True,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        self.log_dict(log_dict_ae)
        self.log_dict(log_dict_disc)
        return self.log_dict

    def log_images(self, batch, **kwargs):
        log = dict()
        x = self.get_input(batch, self.image_key)
        x = x.to(self.device)
        # encode
        h = self.encoder(x)
        h = self.quant_conv(h)
        quant, _, _ = self.quantize(h)
        # decode
        x_rec = self.decode(quant)
        log["inputs"] = x
        log["reconstructions"] = x_rec
        return log
