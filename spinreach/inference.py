"""Bounded-memory CLI inference with one importance normalization over all draws."""

import math
import numpy as np
import torch

from .checkpoint import atomic_writer


def reduce_batches(model, beta, batches, stream=None):
    device = model.scan_perm.device
    totals = torch.zeros(2, dtype=torch.float64, device=device)
    log_sums = totals.new_full((2,), -torch.inf)
    count = 0
    for x in batches:
        lp = model(x, beta).double()
        if not torch.isfinite(lp).all():
            raise ValueError("check the first spin and model weights")
        energy = model.energy(x).double()
        totals[0] += energy.sum()
        totals[1] += lp.sum()
        count += len(x)
        if stream is not None:
            lw = -beta * energy - lp
            log_sums = torch.logaddexp(
                log_sums, torch.stack([lw.logsumexp(0), (2 * lw).logsumexp(0)])
            )
            stream.write(memoryview(x.contiguous().cpu().numpy()).cast("B"))
    e, logq = (totals / count).tolist()
    result: dict = dict(n=count, mean_energy=e, mean_log_prob=logq)
    if stream is not None:
        a, b = log_sums.tolist()
        result["ess_fraction"] = math.exp(2 * a - b) / count
    return result


@torch.inference_mode()
def infer(model, beta, *, batch_size, source=None, output=None, count=None, seed=42):
    if batch_size < 1:
        raise ValueError("batch size must be positive")
    device = model.scan_perm.device
    if source is not None:
        bank = np.load(source, allow_pickle=False, mmap_mode="c")
        if not isinstance(bank, np.ndarray) or bank.ndim < 2 or not len(bank):
            raise ValueError("expected a nonempty .npy spin batch")
        chunks = (
            torch.as_tensor(bank[i : i + batch_size], device=device)
            for i in range(0, len(bank), batch_size)
        )
        return reduce_batches(model, beta, chunks)
    if count is None or count < 1 or output is None:
        raise ValueError("provide a positive count and output path")
    if output.exists():
        raise FileExistsError(output)
    rng = torch.Generator(device=device).manual_seed(seed)
    draws = (
        model.sample(min(batch_size, count - i), beta, generator=rng)
        for i in range(0, count, batch_size)
    )
    return save_draws(model, beta, draws, output, count)


def save_draws(model, beta, draws, output, count):
    with atomic_writer(output, mode=0o666, exclusive=True) as stream:
        np.lib.format.write_array_header_1_0(
            stream,
            dict(
                descr=np.dtype(np.int64).str,
                fortran_order=False,
                shape=(count, model.lattice.n_sites),
            ),
        )
        result = reduce_batches(model, beta, draws, stream)
        if result["n"] != count:
            raise ValueError("incomplete sample stream")
        return result
