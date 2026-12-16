import torch
from plannn3.model.taming.load_vq_encoder import load_vqgan
from plannn3.model.taming.modules.diffusionmodules.model_mini import ResnetBlock

class GQGAN:
    def __init__(self, config_path, ckpt_path):
        vqgan = load_vqgan(config_path, ckpt_path)
        self.vqgan = vqgan.eval().cuda()

    @torch.no_grad()
    def __call__(self, frame):
        frame = frame.float()
        _, _, [_, _, indices] = self.vqgan.encode(frame)
        return indices

class ContinuousGAN(torch.nn.Module):
    def __init__(self, config_path, ckpt_path, mid_channel=64, out_channel=1024):
        super().__init__()
        self.patchify = torch.nn.Conv2d(
            3,
            64,
            kernel_size=2,
            stride=2,
            padding=0
        )
        self.vqgan = load_vqgan(config_path, ckpt_path, requires_grad=True).encoder
        self.expand = torch.nn.Conv2d(
            mid_channel,
            out_channel,
            kernel_size=3,
            stride=1,
            padding=1
        )

    def __call__(self, frame):
        latent_x = self.patchify(frame)
        latent_x = self.vqgan(latent_x)
        latent_x = self.expand(latent_x)
        return latent_x