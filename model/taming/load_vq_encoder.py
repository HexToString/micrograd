import yaml
import logging
import torch

from omegaconf import OmegaConf
from .models.vqgan import VQDistillModel

logger = logging.getLogger(__name__)

def load_vqgan(config_path, ckpt_path=None, encode_only=True, display=False, requires_grad=False):
    config = OmegaConf.load(config_path)
    if display:
        print(yaml.dump(OmegaConf.to_container(config)))
    model = VQDistillModel(**config.model.params, encode_only=encode_only)
    if not requires_grad:
        for p in model.parameters():
            p.requires_grad = False
    if ckpt_path is not None:
        sd = torch.load(ckpt_path, map_location="cpu")["state_dict"]
        model_state_dict = model.state_dict()
        if model_state_dict["encoder.conv_in.weight"].shape != sd["encoder.conv_in.weight"].shape:
            print(f"Skip loading encoder.conv_in.weight, model: {model_state_dict['encoder.conv_in.weight'].shape}, checkpoint: {sd['encoder.conv_in.weight'].shape}")
            sd.pop("encoder.conv_in.weight")
        missing, unexpected = model.load_state_dict(sd, strict=False)
        logger.info(f"Loaded VQ encoder from {ckpt_path}")
        logger.info(f"Missing keys: {missing}")
        logger.info(f"Unexpected keys: {unexpected}")
    return model


if __name__ == "__main__":
    import time

    config_path = "/perception-hl/jayden.wang/shares/models/vq_encoder/version_20ms_1128/2024-11-25T09-09-53-project.yaml"
    ckpt_path = "/perception-hl/jayden.wang/shares/models/vq_encoder/version_20ms_1128/last.ckpt"

    num_run = 1
    
    model = load_vqgan(config_path, ckpt_path)

    model = model.cuda()
    
    for _ in range(num_run):
        x = torch.rand(8, 3, 272, 480).cuda()
        s_time = time.time()
        z, _, [_, _, indices] = model.encode(x)
        print('time', time.time() - s_time)
    
    print(z.shape, indices.shape)