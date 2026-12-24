import torch


def prepare_b64_projection_weights(weight: torch.Tensor, scales: torch.Tensor):
    """Pack one static WO-A, WO-B, W13 or W2 weight for fp8_b64_projection.

    Prepare once at load time. Rebuild the pair whenever the weight or its
    per-channel scales change. The returned tensors have no extra padding.
    """
    if weight.dtype != torch.float8_e4m3fn or scales.dtype != torch.float32:
        raise TypeError("Expected FP8 E4M3FN weights and FP32 channel scales")
    if weight.device != scales.device or scales.shape != (*weight.shape[:-1], 1):
        raise ValueError("Expected one scale per output channel on the weight device")
    if weight.shape == (8, 1024, 4096):
        tile, warps, fragments = 256, 4, 2
    elif weight.shape == (4608, 5120):
        tile, warps, fragments = 128, 2, 2
    elif weight.shape in ((5120, 8192), (5120, 2304)):
        tile, warps, fragments = 5120, 1, 1
    else:
        raise ValueError("Unsupported B64 projection weight shape")

    # Group the two pairs of each MMA fragment in one lane for vector stores.
    *prefix, n, k = weight.shape
    # Fuse blocking and the lane permutation into one copy of 64-bit words.
    # The bitcast never changes values. Handle offset views by realigning once.
    raw = weight.contiguous()
    if raw.storage_offset() % 8:
        raw = raw.clone()
    groups = tile // (16 * warps * fragments)
    words = raw.view(torch.int64).reshape(-1, groups, warps, 4, fragments, 2, 2, k // 128, 16)
    blocked = words.permute(0, 7, 1, 4, 2, 5, 3, 6, 8).contiguous()
    shape = (*prefix, n // tile, k // 128, tile, 128) if tile != n else (k // 128, n, 128)
    channels = scales.reshape(-1, warps, 4, fragments, 2, 2)
    packed_scales = channels.permute(0, 3, 1, 4, 2, 5).contiguous().view_as(scales)
    return blocked.view(weight.dtype).view(shape), packed_scales
