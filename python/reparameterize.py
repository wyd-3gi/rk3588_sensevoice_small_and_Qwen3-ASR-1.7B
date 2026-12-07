"""Equivalent terminal residual scaling for a pre-norm SANM encoder stage."""
import torch


class ScaledTerminalFFN(torch.nn.Module):
    def __init__(self, block, scale):
        super().__init__()
        if not block.normalize_before or block.concat_after or block.in_size != block.size:
            raise ValueError("Expected a pre-norm terminal block with equal residual width")
        self.block = block
        self.scale = scale

    def forward(self, x, mask, cache=None, mask_shfit_chunk=None, mask_att_chunk_encoder=None):
        block = self.block
        x = x + block.dropout(block.self_attn(
            block.norm1(x), mask, mask_shfit_chunk=mask_shfit_chunk,
            mask_att_chunk_encoder=mask_att_chunk_encoder,
        ))
        x = x * self.scale + block.dropout(block.feed_forward(block.norm2(x)))
        return x, mask, cache, mask_shfit_chunk, mask_att_chunk_encoder


def apply_terminal_scale(model, scale=0.5):
    """Keep the terminal FFN residual finite until its immediate LayerNorm.

    For y = residual + FFN(x), export r*y and replace the next LN epsilon
    with r*r*epsilon. LN(r*y, r*r*epsilon) = LN(y, epsilon) for positive r.
    The FFN's last weight/bias absorb r; the residual gets one scalar Mul.
    This changes exported parameters, never the original checkpoint file.
    """
    if model.training:
        raise ValueError("Export reparameterization requires eval mode")
    if scale not in (0.5, 1.0):
        raise ValueError("Use a supported power-of-two scale")
    if scale == 1.0:
        return model
    block = model.encoder.encoders[-1]
    if isinstance(block, ScaledTerminalFFN):
        raise ValueError("Terminal residual scaling has already been applied")
    # Validate before changing any parameters.
    wrapper = ScaledTerminalFFN(block, scale).eval()
    with torch.no_grad():
        block.feed_forward.w_2.weight.mul_(scale)
        if block.feed_forward.w_2.bias is not None:
            block.feed_forward.w_2.bias.mul_(scale)
    model.encoder.encoders[-1] = wrapper
    model.encoder.after_norm.eps *= scale * scale
    return model
