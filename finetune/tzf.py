"""Read and update only the native TinyASR joiner output tensors."""

import math
from pathlib import Path

W = "joiner.output_linear.weight"
B = "joiner.output_linear.bias"


class Joiner:
    def __init__(self, path):
        with Path(path).open("rb") as f:

            def u(n=4):
                b = f.read(n)
                if len(b) != n:
                    raise ValueError("truncated TZF")
                return int.from_bytes(b, "little")

            def string():
                return f.read(u(2)).decode()

            def align():
                f.seek(-f.tell() % 4, 1)

            if f.read(4) not in (b"TZF3", b"TZF4", b"TZF5", b"TZF6", b"TZF7"):
                raise ValueError("Expected TZF3 to TZF7")
            self.cfg = {string(): u() for _ in range(u())}
            self.text = {string(): string() for _ in range(u())}
            self.tensors = {}
            for _ in range(u()):
                key, integer = string(), u(1)
                shape = tuple(u() for _ in range(u(1)))
                size = math.prod(shape)
                if integer:
                    bits, group, st = u(1), u(), u(1)
                    if bits not in (4, 8) or not group:
                        raise ValueError(key)
                    groups = shape[0] * math.ceil(size / shape[0] / group)
                    align()
                    offset = f.tell()
                    f.seek((groups * group * bits + 7) // 8, 1)
                    align()
                    dtype = "<f2" if st == 1 else "<f4"
                    self.tensors[key] = (shape, offset, bits, group, f.tell(), dtype)
                    f.seek(groups * (2 if st == 1 else 4), 1)
                else:
                    align()
                    self.tensors[key] = (shape, f.tell(), 32, None, None, None)
                    f.seek(4 * size, 1)
            self.pieces = [string() for _ in range(u())]
            f.seek(0)
            self.base = f.read()

    def parameters(self, layer="joiner.output_linear"):
        import numpy as np

        shape, off, bits, group, so, dtype = self.tensors[layer + ".weight"]
        bs, bo, bb, *_ = self.tensors[layer + ".bias"]
        if len(shape) != 2 or bs != shape[:1] or bb != 32:
            raise ValueError("Unsupported joiner shape or bias type")
        b = np.frombuffer(self.base, "<f4", bs[0], bo).copy()
        if bits == 32:
            w = np.frombuffer(self.base, "<f4", math.prod(shape), off).reshape(shape).copy()
        elif bits == 8 and group == shape[1]:
            q = np.frombuffer(self.base, "i1", math.prod(shape), off).reshape(shape)
            s = np.frombuffer(self.base, dtype, shape[0], so).astype("float32")
            w = q * s[:, None]
        else:
            raise ValueError("Only row-int8 or FP32 output weights supported")
        return w, b

    def export(self, w, b, path):
        self.export_layers({"joiner.output_linear": (w, b)}, path)

    def export_layers(self, layers, path):
        data = bytearray(self.base)
        for layer, (w, b) in layers.items():
            if layer not in {"joiner.encoder_proj", "joiner.decoder_proj", "joiner.output_linear"}:
                raise ValueError("Unexpected projection layer")
            self._write_layer(data, layer, w, b)
        Path(path).write_bytes(data)

    def _write_layer(self, data, layer, w, b):
        import numpy as np

        shape, off, bits, group, so, dtype = self.tensors[layer + ".weight"]
        bs, bo, bb, *_ = self.tensors[layer + ".bias"]
        if w.shape != shape or b.shape != bs or not (np.isfinite(w).all() and np.isfinite(b).all()):
            raise ValueError("Invalid parameters")

        def write(pos, matrix):
            data[pos : pos + matrix.nbytes] = matrix.tobytes()

        if bits == 8 and group == shape[1]:
            # Preserve the calibrated scales. Avoid re-quantizing untouched rows.
            scales = np.frombuffer(self.base, dtype, shape[0], so).astype("float32")
            q = np.rint(w / np.maximum(scales[:, None], 1e-12)).clip(-128, 127)
            write(off, q.astype("i1"))
        elif bits == 32:
            write(off, w.astype("<f4"))
        else:
            raise ValueError("Unsupported weight format")
        if bb != 32:
            raise ValueError("Unsupported bias type")
        write(bo, b.astype("<f4"))


if __name__ == "__main__":
    import sys

    m = Joiner(sys.argv[1])
    print(m.text)
    print({k: v for k, v in m.tensors.items() if k.startswith("joiner.")})
    for start in [0, 1000, 1056, 2000]:
        print(start, m.pieces[start : start + 48])
