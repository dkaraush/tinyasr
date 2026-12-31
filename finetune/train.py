"""Fit the row-quantized transducer output layer with a frozen encoder and predictor."""

import argparse

import numpy as np
import torch
from corpus import BASE, WORK, load
from torch.nn import functional as F
from tzf import Joiner, W


def dataset(device, cross, augmented, extended):
    items = load("aligned") + (load("cross") if cross else []) + (load("aug") if augmented else [])
    if extended:
        items.extend(load("phone") + load("podcast"))
    return cached_states(device, items)


def cached_states(device, items, directory="posterior"):
    data = {k: [] for k in ("h", "label", "blank", "emit", "group")}
    for x in items:
        if x["split"] != "train":
            raise ValueError("Non-training label encountered")
        with np.load(WORK / directory / (x["id"] + ".npz")) as a:
            if str(a["group"]) != x["group"] or int(a["vocab"]) != (
                1056 if x["lang"] == "en" or directory == "tdt-posterior" else 2080
            ):
                raise ValueError("Unexpected language mask")
            for k in ("h", "label", "blank", "emit"):
                data[k].append(a[k])
            data["group"].append(
                np.full(
                    len(a["h"]),
                    {"mixed": 0, "fa": 1, "en": 2, "cross": 3}[x["group"]],
                    dtype="int64",
                )
            )
    return [torch.from_numpy(np.concatenate(a)).to(device) for a in data.values()]


def fit(args, base=BASE, parts=None, refined=None):
    torch.manual_seed(47)
    torch.set_num_threads(4)
    model = Joiner(base)
    w0, b0 = [torch.from_numpy(x).to(args.device) for x in model.parameters()]
    shape, _, bits, _, scale_off, scale_dtype = model.tensors[W]
    if bits != 8 or (parts is None and shape != (2080, 512)):
        raise ValueError("Expected the bilingual INT8 joiner")
    scales = np.frombuffer(model.base, scale_dtype, shape[0], scale_off).astype("float32")
    scale = torch.from_numpy(scales[:, None]).to(args.device).clamp_min(1e-12)
    if refined is not None:
        h, label, p0, p1, group = cached_states(args.device, refined, "realigned")
    elif parts is None:
        h, label, p0, p1, group = dataset(args.device, args.cross, args.aug, args.extended)
    else:
        items = sum([load(s) for s in parts], [])
        if len({x["group"] for x in items}) != 1 or len({x["sha256"] for x in items}) != len(items):
            raise ValueError("Expected distinct specialist training samples in one language")
        h, label, p0, p1, group = cached_states(args.device, items, "tdt-posterior")
        # Only the first language is trainable in these packs. Preserve all other rows.
        w0, b0, scale = w0[:1056], b0[:1056], scale[:1056]
    w = w0.clone().requires_grad_()
    b = b0.clone().requires_grad_()
    opt = torch.optim.AdamW([w, b], lr=args.lr, weight_decay=0)
    vocab = torch.arange(len(w), device=args.device)
    print("posterior states", len(h), "training", w.numel() + b.numel(), "parameters", flush=True)
    for epoch in range(1, args.epochs + 1):
        loss_sum = 0.0
        for idx in torch.randperm(len(h)).split(1024):
            idx = idx.to(args.device)
            x, y, g = h[idx].float(), label[idx], group[idx]
            # Straight-through estimator for the same per-row INT8 quantizer used on export.
            quantized = (w / scale).round().clamp(-128, 127) * scale
            effective = w + (quantized - w).detach()
            logits = F.linear(x, effective, b)
            mask = (g[:, None] == 2) & (vocab[None, :] >= 1056)
            logp = F.log_softmax(logits.masked_fill(mask, -1e5), dim=1)
            token_logp = logp.gather(1, y[:, None]).squeeze(1)
            mass = p0[idx] + p1[idx]
            row_loss = -p0[idx] * logp[:, 0] - p1[idx] * token_logp
            weights = torch.where(g == 0, args.mixed_weight, 1.0)
            if refined is not None:
                # Favor actual English token emissions inside mixed speech.
                latin = ((g == 0) & (y >= 42) & (y < 1056)).float()
                row_loss -= args.extra_english * latin * p1[idx] * token_logp
            if args.keep:
                old = F.softmax(F.linear(x, w0, b0).masked_fill(mask, -1e5), dim=1)
                # Retain soft targets on monolingual data to limit forgetting.
                row_loss -= args.keep * ((g == 1) | (g == 2)).float() * mass * (old * logp).sum(1)
            loss = (row_loss * weights).sum() / (mass * weights).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += loss.detach()
        print(epoch, round(float(loss_sum) * 1024 / len(h), 5), flush=True)
        if epoch in args.save or epoch == args.epochs:
            target = WORK / f"{args.name}-{epoch}.tzf"
            full_w, full_b = model.parameters()
            full_w[: len(w)] = w.detach().cpu().numpy()
            full_b[: len(b)] = b.detach().cpu().numpy()
            model.export(full_w, full_b, target)
            print("exported", target, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--aug", action="store_true")
    p.add_argument("--extended", action="store_true")
    p.add_argument("--cross", action="store_true")
    p.add_argument("--name", default="mixed")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--save", nargs="+", type=int, default=[1, 2, 4])
    p.add_argument("--lr", type=float, default=0.0015)
    p.add_argument("--mixed-weight", type=float, default=2.0)
    p.add_argument("--keep", type=float, default=2.0)
    fit(p.parse_args())
