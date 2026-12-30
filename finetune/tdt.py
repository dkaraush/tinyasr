"""Log-domain forward/backward for token-duration transducers."""

import time

import numpy as np
import torch
from align import read_example
from corpus import WORK, load
from torch.nn import functional as F
from tzf import Joiner


def posterior(blank, token, duration):
    """Marginalize all paths ending exactly at frame T and label U.

    The time/label lattice is stored by diagonal t + u. Blank consumes d>0
    frames. An emission consumes d>=0 frames and advances the label index.
    """
    t, n = blank.shape
    d = duration.shape[-1]
    if n < 2 or d < 2 or token.shape != (t, n - 1) or duration.shape[:2] != (t, n):
        raise ValueError("Invalid token-duration lattice")
    i, j = np.indices((t, n))
    k = i + j
    length = t + n
    # Extra inaccessible diagonals at either end simplify slicing at boundaries.
    offset = d
    shape = (length + 2 * d, n)
    stay = np.full((*shape, d - 1), -np.inf)
    emit = np.full((*shape, d), -np.inf)
    stay[k + offset, j] = blank[..., None] + duration[:, :, 1:]
    emit[k[:, :-1] + offset, j[:, :-1]] = token[..., None] + duration[:, :-1]
    f, g = (np.full(shape, -np.inf) for _ in range(2))
    f[offset, 0] = g[offset + length - 1, -1] = 0.0
    # Forward scatter: each source state's destination diagonals are contiguous.
    for a in range(offset, offset + length - 1):
        block = f[a + 1 : a + d]
        np.logaddexp(block, f[a] + stay[a].T, out=block)
        block = f[a + 1 : a + d + 1, 1:]
        np.logaddexp(block, f[a, :-1] + emit[a, :-1].T, out=block)
    for a in reversed(range(offset, offset + length - 1)):
        g[a] = np.logaddexp.reduce(g[a + 1 : a + d] + stay[a].T, axis=0)
        g[a, :-1] = np.logaddexp(
            g[a, :-1], np.logaddexp.reduce(g[a + 1 : a + d + 1, 1:] + emit[a, :-1].T, axis=0)
        )
    z = f[offset + length - 1, -1]
    if not np.isfinite(z) or not np.isclose(z, g[offset, 0]):
        raise ValueError("Unalignable TDT sequence")
    p0, p1 = np.zeros_like(blank, dtype=float), np.zeros_like(blank, dtype=float)
    start = k + offset
    for length in range(d):
        if length:
            p0 += np.exp(f[start, j] + stay[start, j, length - 1] + g[start + length, j] - z)
        v, u = start[:, :-1], j[:, :-1]
        p1[:, :-1] += np.exp(f[v, u] + emit[v, u, length] + g[v + length + 1, u + 1] - z)
    if not np.allclose(p1.sum(0)[:-1], 1) or not np.allclose(p0[0, 0] + p1[0, 0], 1):
        raise ValueError("Invalid TDT alignment")
    return p0, p1, -z / (n - 1)


@torch.no_grad()
def align(item, w, b, dw, db):
    enc, dec, labels, size = read_example(item["feature"])
    return align_states(item, w, b, dw, db, enc, dec, labels, size)


@torch.no_grad()
def align_states(item, w, b, dw, db, enc, dec, labels, size):
    if size != 1056:
        raise ValueError("Expected the first 1056 output rows")
    x = torch.from_numpy(enc).to(w.device)
    y = torch.from_numpy(dec).to(w.device)
    label = np.append(labels, 0)
    target = torch.from_numpy(label).to(w.device)
    probs = []
    for block in x.split(max(1, 4096 // len(y))):
        h = torch.tanh(block[:, None] + y[None, :])
        lp = F.log_softmax(F.linear(h, w[:size], b[:size]), dim=-1)
        ld = F.log_softmax(F.linear(h, dw, db), dim=-1)
        chosen = lp.gather(-1, target[None, :, None].expand(len(block), -1, 1))
        probs.append(torch.cat([lp[:, :, :1], chosen, ld], dim=-1))
    p = torch.cat(probs).cpu().numpy()
    p0, p1, loss = posterior(p[:, :, 0], p[:, :-1, 1], p[:, :, 2:])
    i, j = np.nonzero(p0 + p1 > 0.005)
    return dict(
        h=np.tanh(enc[i] + dec[j]).astype(np.float16),
        label=label[j],
        blank=p0[i, j].astype("f"),
        emit=p1[i, j].astype("f"),
        nll=loss,
        vocab=size,
        group=item["group"],
    )


def align_all(lang, path, device, parts):
    model = Joiner(path)
    params = model.parameters() + model.parameters("joiner.duration_linear")
    params = [torch.from_numpy(a).to(device) for a in params]
    out = WORK / "tdt-posterior"
    out.mkdir(exist_ok=True)
    items = sum([load(s) for s in parts], [])
    start = time.monotonic()
    for i, item in enumerate(items, 1):
        if item["split"] != "train" or item["group"] != lang:
            raise ValueError("Unexpected partition or language")
        dest = out / (item["id"] + ".npz")
        if not dest.exists():
            result = align(item, *params)
            np.savez(dest, **result)
            if i % 50 == 0 or i in (1, len(items)):
                print(
                    lang, i, round(result["nll"], 3), round(time.monotonic() - start, 1), flush=True
                )
