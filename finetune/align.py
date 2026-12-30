"""One E-step with the original joiner. Exact forward/backward before pruning."""

import argparse
import struct
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from corpus import BASE, WORK, load
from tzf import Joiner


def read_example(path):
    raw = Path(path).read_bytes()
    t, u, d, v = struct.unpack_from("<4I", raw)
    ids = np.frombuffer(raw, "<u4", v, 16).astype("int64")
    labels = np.frombuffer(raw, "<u4", u, 16 + v * 4).astype("int64")
    x = np.frombuffer(raw, "<f4", offset=16 + (v + u) * 4).reshape(t + u + 1, d).copy()
    if not (np.array_equal(ids, np.arange(v)) and np.all((labels > 0) & (labels < v))):
        raise ValueError("This recipe expects the contiguous en-fa vocabulary")
    return x[:t], x[t:], labels, v


def posterior(blank, token):
    """Blank stays at u. A non-blank advances u. Both consume one frame."""
    t, states = blank.shape
    f = np.full((t + 1, states), -np.inf)
    g = np.full_like(f, -np.inf)
    f[0, 0] = g[t, -1] = 0
    for i in range(t):
        f[i + 1] = f[i] + blank[i]
        f[i + 1, 1:] = np.logaddexp(f[i + 1, 1:], f[i, :-1] + token[i])
    for i in reversed(range(t)):
        g[i] = g[i + 1] + blank[i]
        g[i, :-1] = np.logaddexp(g[i, :-1], g[i + 1, 1:] + token[i])
    z = f[t, -1]
    if not np.isfinite(z) or not np.isclose(z, g[0, 0]):
        raise ValueError("Unalignable sequence")
    p0 = np.exp(f[:-1] + blank + g[1:] - z)
    p1 = np.zeros_like(p0)
    p1[:, :-1] = np.exp(f[:-1, :-1] + token + g[1:, 1:] - z)
    if not np.allclose((p0 + p1).sum(axis=1), 1.0) or not np.allclose(p1.sum(axis=0)[:-1], 1.0):
        raise ValueError("Invalid alignment probabilities")
    return p0, p1, -z / (states - 1)


@torch.no_grad()
def align(item, w, b, indices=False):
    enc, dec, labels, size = read_example(item["feature"])
    return align_states(item, w, b, enc, dec, labels, size, indices)


@torch.no_grad()
def align_states(item, w, b, enc, dec, labels, size, indices=False):
    device = w.device
    x = torch.from_numpy(enc).to(device)
    y = torch.from_numpy(dec).to(device)
    label = np.append(labels, 0)
    target = torch.from_numpy(label).to(device)
    probs = []
    # Bound peak memory independently of clip duration.
    for block in x.split(max(1, 4096 // len(y))):
        h = torch.tanh(block[:, None] + y[None, :])
        logits = torch.nn.functional.linear(h, w[:size], b[:size])
        lp = torch.log_softmax(logits, dim=-1)
        chosen = lp.gather(-1, target[None, :, None].expand(len(block), -1, 1))
        probs.append(torch.stack([lp[:, :, 0], chosen[:, :, 0]], dim=-1))
    p = torch.cat(probs).cpu().numpy()
    p0, p1, loss = posterior(p[:, :, 0], p[:, :-1, 1])
    i, j = np.nonzero(p0 + p1 > 0.005)
    if indices:
        return i, j, label[j], p0[i, j].astype("f"), p1[i, j].astype("f")
    h = np.tanh(enc[i] + dec[j]).astype(np.float16)
    return dict(
        h=h,
        label=label[j],
        blank=p0[i, j].astype("f"),
        emit=p1[i, j].astype("f"),
        nll=loss,
        vocab=size,
        group=item["group"],
    )


def main(device, augmented, extended):
    torch.set_num_threads(4)
    w, b = [torch.from_numpy(a).to(device) for a in Joiner(BASE).parameters()]
    out = WORK / "posterior"
    out.mkdir(exist_ok=True)
    stats = Counter()
    start = time.monotonic()
    items = load("aligned") + load("cross") + (load("aug") if augmented else [])
    if extended:
        items.extend(load("phone") + load("podcast"))
    for i, item in enumerate(items, 1):
        if item["split"] != "train":
            raise ValueError("Validation/test leakage")
        path = out / (item["id"] + ".npz")
        if not path.exists():
            result = align(item, w, b)
            np.savez(path, **result)
        with np.load(path) as r:
            stats[item["group"]] += 1
            if i % 25 == 0 or i == 1:
                print(
                    i,
                    "loss/token",
                    round(float(r["nll"]), 3),
                    "elapsed",
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
    print(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--aug", action="store_true")
    p.add_argument("--extended", action="store_true")
    args = p.parse_args()
    main(args.device, args.aug, args.extended)
