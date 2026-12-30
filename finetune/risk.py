"""Minimum expected word error adaptation on a fixed native beam."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from competition import MODELS, NBEST, RISK
from corpus import digest
from raw import native_input
from risk_cache import LIMIT, prepare
from torch.nn import functional as F
from tzf import Joiner, W


def training_cache(key, device):
    rows, directory = prepare(key, device)
    table = []
    for row in rows:
        stem = Path(row["beam"]).stem + "-" + digest(row["ref"].encode())[:12]
        file = directory / (stem + ".npz")
        with np.load(file) as r:
            if len(r["errors"]):
                table.append(file)
    return rows, table


def batch(files, device):
    scores = np.full((len(files), LIMIT), -1e5, dtype="f")
    risks = np.zeros_like(scores)
    values = {k: [] for k in ("h", "label", "blank", "emit", "path_id")}
    for i, file in enumerate(files):
        with np.load(file) as r:
            n = len(r["errors"])
            scores[i, :n] = r["scores"] - r["scores"][0]
            risks[i, :n] = r["errors"] - r["errors"].min()
            for k, buf in values.items():
                a = r[k]
                if k == "path_id":
                    a += i * LIMIT
                buf.append(a)
    data = {k: np.concatenate(v) for k, v in values.items()}
    data["h"] = native_input(data["h"].astype("f"))
    data.update(scores=scores, risks=risks)
    return {k: torch.from_numpy(a).to(device) for k, a in data.items()}


def risk(logp, anchor, targets, temperature, keep):
    # Approximate each updated log path probability by the native beam log
    # probability plus the expected log likelihood ratio under fixed alignment.
    delta = logp - anchor
    step = targets["blank"] * delta[:, 0]
    step = step + targets["emit"] * delta.gather(1, targets["label"][:, None]).squeeze(1)
    prior = targets["scores"]
    change = torch.zeros_like(prior).view(-1).index_add(0, targets["path_id"], step)
    probs = F.softmax((prior + change.view_as(prior)) / temperature, dim=-1)
    expected = (probs * targets["risks"]).sum(1).mean()
    mass = targets["blank"] + targets["emit"]
    kl = -((anchor.exp() * delta).sum(1) * mass).sum() / mass.sum()
    return expected + keep * kl, expected, kl


def train(key, device, lr=0.0004, temperature=1.5, keep=10.0, epochs=4):
    torch.manual_seed(814)
    rng = np.random.default_rng(814)
    rows, table = training_cache(key, device)
    model = Joiner(MODELS[key])
    shape, _, bits, group, offset, dtype = model.tensors[W]
    if bits != 8 or group != 512:
        raise ValueError("Unexpected output layer")
    size = 2080 if key == "mixed" else 1056
    w0, b0 = [torch.from_numpy(a[:size].copy()).to(device) for a in model.parameters()]
    s = np.frombuffer(model.base, dtype, shape[0], offset).astype("float32")
    scale = torch.from_numpy(s[:size, None]).to(device).clamp_min(1e-12)
    w = w0.clone().requires_grad_()
    b = b0.clone().requires_grad_()
    opt = torch.optim.AdamW([w, b], lr=lr, weight_decay=0)
    stats = dict(
        key=key,
        source=digest(model.base),
        recordings=len(rows),
        variable_error=len(table),
        native_beam=NBEST,
        max_alternatives=LIMIT,
        lr=lr,
        temperature=temperature,
        keep=keep,
        epochs=[],
    )
    start = time.monotonic()
    for epoch in range(1, epochs + 1):
        rng.shuffle(table)
        summary = torch.zeros(3, device=device)
        for i in range(0, len(table), 5):
            data = batch(table[i : i + 5], device)
            x = data["h"]
            quant = (w / scale).round().clamp(-128, 127) * scale
            effective = w + (quant - w).detach()
            base = F.log_softmax(F.linear(x, w0, b0), dim=-1)
            lp = F.log_softmax(F.linear(x, effective, b), dim=-1)
            values = risk(lp, base, data, temperature, keep)
            opt.zero_grad(set_to_none=True)
            values[0].backward()
            opt.step()
            summary += torch.stack(values).detach() * len(data["scores"])
        loss, expected, kl = (summary / len(table)).tolist()
        if not np.all(np.isfinite([loss, expected, kl])):
            raise ValueError("Diverged")
        entry = dict(epoch=epoch, loss=loss, excess_errors=expected, kl=kl)
        if epoch in (2, epochs):
            full_w, full_b = model.parameters()
            full_w[:size] = w.detach().cpu().numpy()
            full_b[:size] = b.detach().cpu().numpy()
            dest = RISK / f"{key}-{epoch}.tzf"
            model.export(full_w, full_b, dest)
            entry["export_sha256"] = digest(dest.read_bytes())
        stats["epochs"].append(entry)
        print(key, entry, round(time.monotonic() - start, 1), flush=True)
    (RISK / f"{key}-fit.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("key", choices=MODELS)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = p.parse_args()
    train(args.key, args.device)
