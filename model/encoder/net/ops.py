import torch
import torch.nn.functional as F


def image_normalize(x, mean, std, input_range=(-1, 1)):
    if input_range == (-1, 1):
        x = (x + 1) / 2

    mean = torch.tensor(mean, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(std, device=x.device).view(1, 3, 1, 1)
    x = (x - mean) / std
    return x


def split_image(input_image, patch_size):
    bs, c, h, w = input_image.shape
    patch_h, patch_w = patch_size
    
    patches = input_image.unfold(2, patch_h, patch_h).unfold(3, patch_w, patch_w)  # (bs, 3, num_patches_h, num_patches_w, patch_h, patch_w)
    
    patches = patches.permute(0, 2, 3, 1, 4, 5).contiguous()  # (bs, num_patches_h, num_patches_w, 3, patch_h, patch_w)
    num_patches_h, num_patches_w = patches.shape[1: 3]
    patches = patches.view(-1, c, patch_h, patch_w)  # (bs * num_patches_h * num_patches_w, 3, patch_h, patch_w)
    
    return patches, (num_patches_h, num_patches_w)


def combine_image(patches, bs, size, patch_size):
    h, w = size
    patch_h, patch_w = patch_size
    c = patches.shape[1]
    num_patches_h = h // patch_h
    num_patches_w = w // patch_w
    
    patches = patches.view(bs, num_patches_h, num_patches_w, c, patch_h, patch_w)
    
    output = patches.permute(0, 3, 1, 4, 2, 5).contiguous()  # (bs, 3, num_patches_h, patch_h, num_patches_w, patch_w)
    output = output.view(bs, c, h, w)  # (bs, 3, h, w)
    
    return output


def spatial_interpolate(x, patch_size):
    patch_h, patch_w = patch_size
    x = F.interpolate(x, mode='bilinear', scale_factor=(1 / patch_h, 1 / patch_w))
    return x


def maxpool(x, patch_size):
    patch_h, patch_w = patch_size
    x = F.max_pool2d(x, kernel_size=(patch_h, patch_w))
    return x


def avgpool(x, patch_size):
    patch_h, patch_w = patch_size
    x = F.avg_pool2d(x, kernel_size=(patch_h, patch_w))
    return x


def channel_reshuffle(x, patch_size):
    patch_h, patch_w = patch_size
    B, C, H, W = x.shape
    num_h = H // patch_h
    num_w = W // patch_w
    x_reshaped = x.view(B, C, num_h, patch_h, num_w, patch_w)
    
    x_permuted = x_reshaped.permute(0, 1, 3, 5, 2, 4).contiguous()  # (B, C, ph, pw, num_h, num_w)
    
    shuffled = x_permuted.view(B, C * patch_h * patch_w, num_h, num_w)
    return shuffled


def channel_inverse_reshuffle(x, original_size, patch_size):
    original_h, original_w = original_size
    patch_h, patch_w = patch_size
    B, C_merged, num_h, num_w = x.shape
    original_C = C_merged // (patch_h * patch_w)

    patches = x.view(B, original_C, patch_h, patch_w, num_h, num_w)
    patches = patches.permute(0, 1, 4, 5, 2, 3).contiguous()
    output = patches.reshape(B, original_C, original_h, original_w)
    return output


def image_tile(x, patch_size=224):
    B, C, H, W = x.shape
    assert H % patch_size == 0 and W % patch_size == 0, \
        f"input shape {H}x{W} must be multiply of {patch_size}"

    num_h, num_w = H // patch_size, W // patch_size
    x_patches = x.reshape(B, C, num_h, patch_size, num_w, patch_size)
    x_patches = x_patches.permute(0, 2, 4, 1, 3, 5).contiguous()
    patches = x_patches.reshape(B * num_h * num_w, C, patch_size, patch_size)
    return patches


def image_untile(x, original_shape, patch_size=224):
    B, _, H, W = original_shape
    num_h, num_w = H // patch_size, W // patch_size
    # [N, H', W', C] -> [B, num_h, num_w, H', W', C]
    x = x.permute(0, 2, 3, 1).contiguous()  # [N, H', W', C]
    _, h_p, w_p, C_feat = x.shape
    x = x.reshape(B, num_h, num_w, h_p, w_p, C_feat)
    # [B, C_feat, num_h*h_p, num_w*w_p]
    x = x.permute(0, 5, 1, 3, 2, 4).reshape(
        B, C_feat, num_h * h_p, num_w * w_p
    ).contiguous()
    return x
