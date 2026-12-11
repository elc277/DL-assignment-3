import torch


@torch.no_grad()
def sample_batch(data, batch_size, length):
    """Sample random contiguous subsequences from a 1D integer tensor."""
    if data.ndim != 1 or data.is_floating_point() or data.is_complex() or data.dtype == torch.bool:
        raise ValueError("data must be a one-dimensional integer tensor")
    if batch_size < 1 or not 1 <= length <= data.numel():
        raise ValueError("invalid batch size or sequence length")
    starts = torch.randint(data.numel() - length + 1, (batch_size,),
                           device=data.device)
    offsets = torch.arange(length, device=data.device)
    return data[starts[:, None] + offsets[None, :]].long()


def make_next_token_batch(data, batch_size, length):
    batch = sample_batch(data, batch_size, length + 1)
    return batch[:, :-1], batch[:, 1:]
