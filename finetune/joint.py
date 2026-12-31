"""Quantization-aware adaptation of all three native bilingual joiner projections."""

import argparse
import time

import numpy as np
import torch
from align import align, read_example
from corpus import WORK, load
from evaluate import evaluate
from raw import DEC, ENC, OUT, START, items, native_input, path
from torch.nn import functional as F
from tzf import Joiner

LAYERS = (ENC, DEC, OUT)


def examples(model, device):
    w, b = [torch.from_numpy(a).to(device) for a in model.parameters()]
    rows = items()
    acoustic, history = [], []
    frame = state = 0
    data = [[] for _ in range(6)]
    for k, row in enumerate(rows, 1):
        e, d, labels, v = read_example(path(row))
        if v != (1056 if row["lang"] == "en" else 2080):
            raise ValueError("Wrong language mask")
        i, j, y, p0, p1 = align(row, w, b, indices=True)
        if not np.array_equal(np.append(labels, 0)[j], y):
            raise ValueError("Mismatch with raw predictor state")
        group = {"mixed": 0, "fa": 1, "en": 2, "cross": 3}[row["group"]]
        for table, value in zip(
            data,
            (i + frame, j + state, y, p0, p1, np.full(len(i), group, dtype="int64")),
            strict=True,
        ):
            table.append(value)
        acoustic.append(native_input(e).astype("f2"))
        history.append(native_input(d).astype("f2"))
        frame += len(e)
        state += len(d)
        if k % 200 == 0:
            print("aligned", k, flush=True)

    def stack(arrays):
        buf = np.concatenate(arrays)
        arrays.clear()
        return torch.from_numpy(buf).to(device)

    return stack(acoustic), stack(history), *[stack(x) for x in data]


class Linear:
    def __init__(self, model, name, device):
        self.w0, self.b0 = [torch.from_numpy(a).to(device) for a in model.parameters(name)]
        self.params = [x.clone().requires_grad_() for x in (self.w0, self.b0)]
        shape, _, bits, group, offset, dtype = model.tensors[name + ".weight"]
        if bits != 8 or group != shape[1]:
            raise ValueError("Expected per-row INT8")
        scale = np.frombuffer(model.base, dtype, shape[0], offset).astype("float32")
        self.scale = torch.from_numpy(scale[:, None]).to(device).clamp_min(1e-12)

    def __call__(self, x, base=False):
        if base:
            return F.linear(x, self.w0, self.b0)
        w, b = self.params
        quantized = (w / self.scale).round().clamp(-128, 127) * self.scale
        return F.linear(x, w + (quantized - w).detach(), b)

    def numpy(self):
        return [v.detach().cpu().numpy() for v in self.params]


def fit(args):
    torch.manual_seed(47)
    torch.set_num_threads(4)
    start = time.monotonic()
    device = args.device
    model = Joiner(START)
    e, d, frame, state, y, p0, p1, g = examples(model, device)
    enc, dec, out = [Linear(model, key, device) for key in LAYERS]
    params = enc.params + dec.params + out.params
    opt = torch.optim.AdamW(
        [
            {"params": enc.params + dec.params, "lr": args.lr},
            {"params": out.params, "lr": args.output_lr},
        ],
        weight_decay=0,
    )
    vocab = torch.arange(len(out.w0), device=device)
    print(
        "training",
        sum(v.numel() for v in params),
        "parameters",
        len(y),
        "alignment states",
        flush=True,
    )
    for epoch in range(1, args.epochs + 1):
        total = 0.0
        for idx in torch.randperm(len(y)).split(1024):
            idx = idx.to(device)
            a = e[frame[idx]].float()
            b = d[state[idx]].float()
            group = g[idx]
            mask = (group[:, None] == 2) & (vocab[None, :] >= 1056)
            emit = p1[idx]
            blank = p0[idx]
            mass = emit + blank
            weights = torch.where(group == 0, args.mixed_weight, 1.0)
            with torch.no_grad():
                old = out(torch.tanh(enc(a, True) + dec(b, True)), True)
                teacher = F.softmax(old.masked_fill(mask, -1e5), dim=1)
            logits = out(torch.tanh(enc(a) + dec(b)))
            logp = F.log_softmax(logits.masked_fill(mask, -1e5), dim=1)
            nll = -blank * logp[:, 0] - emit * logp.gather(1, y[idx, None]).squeeze(1)
            retain = torch.where(group == 0, 0.2, args.keep)
            loss = (weights * (nll - retain * mass * (teacher * logp).sum(1))).sum() / (
                mass * weights
            ).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            total += loss.detach()
        print(
            epoch,
            round(float(total) * 1024 / len(y), 5),
            round(time.monotonic() - start, 1),
            flush=True,
        )
        if epoch in args.save or epoch == args.epochs:
            target = WORK / f"{args.name}-{epoch}.tzf"
            model.export_layers(
                {k: layer.numpy() for k, layer in zip(LAYERS, [enc, dec, out], strict=True)}, target
            )
            print("exported", target, flush=True)


def validate(args):
    rows = load("dev")
    for epoch in sorted(set(args.save + [args.epochs])):
        if epoch > args.epochs:
            continue
        tag = args.name + "-" + str(epoch)
        model = WORK / (tag + ".tzf")
        evaluate(model, rows, tag + "-dev")
        evaluate(model, rows, tag + "-assisted-dev", mode="turns", specialists="assist")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--name", default="joint")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--save", nargs="+", type=int, default=[1])
    p.add_argument("--lr", type=float, default=0.00015)
    p.add_argument("--output-lr", type=float, default=0.00025)
    p.add_argument("--keep", type=float, default=2.0)
    p.add_argument("--mixed-weight", type=float, default=3.0)
    p.add_argument("--validate-only", action="store_true")
    args = p.parse_args()
    if not args.validate_only:
        fit(args)
    validate(args)
