import torch

from plannn3.model.encoder.net.cosmos_tokenizer.networks.continuous_image_student import ContinuousImageTokenizer_student


def load_model(checkpoint_path="", use_hpc=False):
    model = ContinuousImageTokenizer_student(
        attn_resolutions=[32],
        # The base number of channels.
        channels=128,
        # The channel multipler for each resolution.
        channels_mult=[2, 4, 4],
        dropout=0.0,
        in_channels=3,
        # The spatial compression ratio.
        spatial_compression=16,
        # The number of layers in each res block.
        num_res_blocks=2,
        out_channels=3,
        resolution=1024,
        patch_size=4,
        patch_method="haar",
        # The output latent dimension (channels).
        latent_channels=16,
        # The encoder output channels just before sampling.
        # Which is also the decoder's input channels.
        z_channels=16,
        # A factor over the z_channels, to get the total channels the encoder should output.
        # For a VAE for instance, we want to output the mean and variance, so we need 2 * z_channels.
        z_factor=1,
        name="CI",
        # What formulation to use, either "AE" or "VAE".
        # Chose VAE here, since the pre-trained ckpt were of a VAE formulation.
        formulation="AE",
        # Specify type of encoder ["Default", "LiteVAE"]
        encoder="Student",
        # Specify type of decoder ["Default"]
        decoder="Student",
        use_hpc=use_hpc,
    )
    if checkpoint_path != "":
        checkpoint = torch.load(checkpoint_path, map_location='cuda')
        model.load_state_dict(checkpoint, strict=False)
    model = model.to('cuda')
    model.to(dtype=torch.float32)
    return model


class CosmosEncoder(torch.nn.Module):
    def __init__(self, checkpoint, use_hpc=False):
        super().__init__()
        self.model = load_model(checkpoint, use_hpc=use_hpc)
        del self.model.decoder
        del self.model.post_quant_conv
        del self.model.distribution
        self.model.train()

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        quant_info = self.model.encode(input_tensor)[0]
        return quant_info
    

if __name__ == '__main__':
    checkpoint_path = "/perception-hl/jialing.fang/CI16_16_student_checkpoint_512_512_step_20000.pth"
    model = CosmosEncoder(checkpoint_path)
    print(model)

    x = torch.randn(1, 3, 512, 512).cuda()
    out = model(x)
    print(x.shape, out.shape)
