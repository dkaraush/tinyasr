import itertools
import tempfile
import unittest
from pathlib import Path

import numpy as np
from align import posterior
from corpus import BASE, WORK, load, normalize
from evaluate import score
from tzf import B, Joiner, W


class TrainingTests(unittest.TestCase):
    def test_scored_transcripts(self):
        from beam_runtime import choose, parse, paths

        a, b = parse("mixed\tHi دنیا!\t-2.0\tHi دنیا\t-2.4\thi دنیا!\t-3.0\tHello دنیا!\x1ffa\t")
        options = paths(a)
        self.assertEqual(options, [(0.0, "Hi دنیا!"), (-1.0, "Hello دنیا!")])
        self.assertEqual(paths(b), [(0.0, "")])
        self.assertEqual(choose(a, [0.0] * 14, {}), "Hi دنیا!")
        self.assertEqual(choose(a, [-1.0] + [0.0] * 13, {}), "Hello دنیا!")
        self.assertEqual(choose(a, [-1.0] + [0.0] * 13, {}, 2.0), "Hi دنیا!")
        for raw in [
            "fake\tbad",
            "mixed",
            "\t",
            "fa\ta\t2",
            "en\ta\tnan\tb",
            "en\ta\t-2\tx\t-1\ty",
            "en\tx" + "\t-1\ty" * 13,
        ]:
            with self.assertRaises(ValueError):
                parse(raw)

    def test_pairwise_training(self):
        from beam_rank import fit

        group = np.array([[1.0, -2.0]])
        a = fit([group], 2)
        b = fit([np.repeat(group, 9, axis=0)], 2)
        self.assertGreater(a[0], 0.0)
        self.assertLess(a[1], 0.0)
        np.testing.assert_allclose(a, b, rtol=1e-10)

    def test_mixed_speech_cues(self):
        from beam_cues import forms

        variants = forms(["T", "IY1", "M"])
        self.assertIn("تیم", variants)
        self.assertFalse(forms(["T", "UNKNOWN"]))

    @unittest.skipUnless((WORK / "rank/dev.beam.jsonl").exists(), "collect development beams")
    def test_native_transcript_beams(self):
        from beam_rank import paths, spans
        from beam_text import decode
        from corpus import CLI, LID, VAD

        examples = {}
        for row, ss in spans("dev"):
            if len(ss) == 1:
                examples.setdefault(ss[0]["branch"], (row, ss))
        self.assertEqual(set(examples), {"fa", "en", "mixed"})
        rows = list(examples.values())
        predicted = decode(
            CLI,
            WORK / "refine-2.tzf",
            VAD,
            LID,
            WORK / "en-ru-uk.tzf",
            WORK / "fa.tzf",
            WORK / "spacing.tsv",
            [r["pcm"] for r, _ in rows],
        )
        for (_, ss), check in zip(rows, predicted, strict=True):
            self.assertEqual(len(check), 1)
            self.assertEqual(ss[0]["anchor"], check[0]["anchor"])
            self.assertEqual(paths(ss[0]), paths(check[0]))

    def test_risk_gradient(self):
        import torch
        from risk import risk

        # Two complete alternatives, one emission each, with equal initial
        # probabilities. Only the first alternative matches the transcript.
        logits = torch.zeros(2, 3, requires_grad=True)
        values = torch.log_softmax(logits, dim=1)
        scores = torch.tensor([[0.0, 0.0, -1e5, -1e5]])
        data = dict(
            scores=scores,
            risks=torch.tensor([[0.0, 2.0, 0.0, 0.0]]),
            path_id=torch.tensor([0, 1]),
            blank=torch.zeros(2),
            emit=torch.ones(2),
            label=torch.tensor([1, 2]),
        )
        loss, expected, kl = risk(values, values.detach(), data, 1.0, 10.0)
        self.assertAlmostEqual(float(expected.detach()), 1)
        self.assertAlmostEqual(float(kl.detach()), 0)
        loss.backward()
        self.assertLess(float(logits.grad[0, 1]), 0)
        self.assertGreater(float(logits.grad[1, 2]), 0)

    def test_risk_pruning(self):
        from risk_cache import subset

        self.assertEqual(subset([(2,)] * 8), [])
        self.assertEqual(subset([(2,)] * 6 + [(0,)])[-1], (0,))
        self.assertEqual(subset([(0,)] * 6 + [(1,)])[-1], (1,))

    @unittest.skipUnless((WORK / "data/radio/test.csv").exists(), "prepare the radio tables")
    def test_radio_episodes(self):
        from radio import episode, partition

        groups = partition()
        self.assertEqual(len(groups["test"]), 300)
        used = [{episode(r) for r in rows} for rows in groups.values()]
        for a, b in itertools.combinations(used, 2):
            self.assertFalse(a & b)
        for r in groups["train"] + groups["dev"]:
            self.assertEqual(r["orig_transcript"], r["label"])
            self.assertEqual(r["label_source"], "original_confirmed")
            self.assertGreaterEqual(float(r["orig_confidence"]), 0.9)
            self.assertEqual(r["in_test300"], "False")

    @unittest.skipUnless((WORK / "radio-train.jsonl").exists(), "prepare radio audio")
    def test_radio_audio(self):
        from radio import audit

        counts = audit()
        self.assertEqual(counts["test"]["files"], 300)
        train = load("radio-train")
        held = [
            r
            for name in ("dev", "extra-dev", "media-test", "phone-test", "test", "fresh-fa")
            for r in load(name)
        ]
        for key in (lambda r: r["sha256"], lambda r: normalize(r["ref"])):
            self.assertFalse({key(r) for r in train} & {key(r) for r in held})

    @unittest.skipUnless((WORK / "risk/mixed-fit.json").exists(), "prepare N-best training")
    def test_native_paths(self):
        from align import read_example
        from competition import MODELS, sources, unpack
        from corpus import run

        with tempfile.TemporaryDirectory() as d:
            dest = Path(d) / "paths.bin"
            for key, model in MODELS.items():
                r = sources(key)[0]
                result = run(model, [("nbest-" + r["lang"], r["pcm"], dest)], beam=4)
                self.assertEqual(result, ["ok"])
                raw = dest.read_bytes()
                enc, size, paths = unpack(raw)
                x, y, _, vocab = read_example(r["feature"])
                self.assertEqual(size, vocab)
                self.assertGreater(len(paths), 1)
                np.testing.assert_allclose(x, enc, atol=1e-4)
                for _, labels, dec in paths:
                    self.assertEqual(len(labels) + 1, len(dec))
                    np.testing.assert_allclose(y[0], dec[0], atol=1e-4)
                with self.assertRaises(ValueError):
                    unpack(raw + b"bad")

    def test_activation_rounding(self):
        from raw import native_input

        x = np.array([[127.0, 0.5, -1.5, 2.4], [0.0, 0.0, 0.0, 0.0]], dtype="float32")
        np.testing.assert_array_equal(
            native_input(x), [[127.0, 1.0, -2.0, 2.0], [0.0, 0.0, 0.0, 0.0]]
        )

    def test_spacing_training(self):
        from spacing import learn

        changes = learn(["این یکی از نمونهها است. می‌شود مثال زد."] * 7)
        self.assertEqual(changes["یکیاز"], "یکی از")
        self.assertEqual(changes["می شود"], "می‌شود")
        for a, b in changes.items():
            self.assertEqual(a.replace(" ", ""), b.replace(" ", "").replace("\u200c", ""))
        ambiguous = learn(["می‌شود"] * 6 + ["می شود"] * 6)
        self.assertFalse(ambiguous)

    @unittest.skipUnless((WORK / "raw").exists(), "prepare the raw inputs")
    def test_raw_joiner(self):
        from raw import START, check, items

        model = Joiner(START)
        check(items()[0], model)

    @unittest.skipUnless(BASE.exists(), "unpack the base model for the projection test")
    def test_whole_joiner_export(self):
        from raw import DEC, ENC, OUT

        m = Joiner(BASE)
        layers = {key: m.parameters(key) for key in (ENC, DEC, OUT)}
        with tempfile.TemporaryDirectory() as d:
            output = Path(d) / "joint.tzf"
            m.export_layers(layers, output)
            self.assertTrue(output.read_bytes() == m.base)
            for w, b in layers.values():
                w[100, 0] += 0.4
                b[20] -= 0.1
            m.export_layers(layers, output)
            other = Joiner(output)
            for key in layers:
                w, b = m.parameters(key)
                w2, b2 = other.parameters(key)
                self.assertNotEqual(w[100, 0], w2[100, 0])
                self.assertNotEqual(b[20], b2[20])
            with self.assertRaises(ValueError):
                m.export_layers({"decoder.embedding": layers[ENC]}, output)

    def test_alignment(self):
        # Exhaustive probability sum for two emitted labels in four frames.
        rng = np.random.default_rng(42)
        blank = rng.uniform(0.05, 0.8, size=(4, 3))
        token = (1 - blank[:, :-1]) * 0.7
        a, b, nll = posterior(np.log(blank), np.log(token))
        total = 0.0
        expected = np.zeros((2, 4, 3))
        for emit in itertools.combinations(range(4), 2):
            u, prob, path = 0, 1.0, []
            for t in range(4):
                step = int(t in emit)
                path.append((step, t, u))
                prob *= (token if step else blank)[t, u]
                u += step
            for index in path:
                expected[index] += prob
            total += prob
        np.testing.assert_allclose(np.stack((a, b)), expected / total)
        self.assertAlmostEqual(nll, -np.log(total) / 2)

    def test_duration_alignment(self):
        from tdt import posterior as duration_posterior

        rng = np.random.default_rng(411)
        # Compare to exhaustive paths, including zero duration label emissions,
        # skipped frames and more target labels than acoustic frames.
        for t, u, d in ((3, 2, 4), (2, 3, 2), (1, 1, 3)):
            with self.subTest(t=t, u=u, d=d):
                self.compare_duration(duration_posterior, rng, t, u, d)

    def compare_duration(self, duration_posterior, rng, t, u, d):
        blank = rng.uniform(0.05, 0.8, size=(t, u + 1))
        token = (1 - blank[:, :-1]) * 0.6
        duration = rng.dirichlet(np.ones(d), (t, u + 1))
        a, b, nll = duration_posterior(np.log(blank), np.log(token), np.log(duration))
        expected = np.zeros((2, t, u + 1))

        def visit(i, j, mass, path):
            if i == t:
                if j == u:
                    for index in path:
                        expected[index] += mass
                    return mass
                return 0
            total = 0
            for step in (0, 1):
                if j + step > u:
                    continue
                for length in range(1 - step, min(d, t - i + 1)):
                    prob = (token if step else blank)[i, j] * duration[i, j, length]
                    total += visit(i + length, j + step, mass * prob, path + [(step, i, j)])
            return total

        total = visit(0, 0, 1.0, [])
        np.testing.assert_allclose(np.stack((a, b)), expected / total, atol=1e-10)
        self.assertAlmostEqual(nll, -np.log(total) / u)

    @unittest.skipUnless((WORK / "extra.jsonl").exists(), "prepare the expanded training split")
    def test_extra_disjoint(self):
        training = load("extra")
        existing = sum(
            [
                load(s)
                for s in ("train", "dev", "test", "phone", "phone-test", "podcast", "fresh-fa")
            ],
            [],
        )
        self.assertTrue(all(x["split"] == "train" and x["seconds"] <= 20 for x in training))
        for key in (lambda r: r["sha256"], lambda r: normalize(r["ref"])):
            self.assertEqual(len({key(r) for r in training}), len(training))
            self.assertFalse({key(r) for r in training} & {key(r) for r in existing})

    @unittest.skipUnless((WORK / "extra-train.jsonl").exists(), "prepare the specialist split")
    def test_extended_partitions(self):
        train = load("extra-train")
        dev = load("extra-dev")
        self.assertEqual(len(train) + len(dev), len(load("extra")))
        self.assertEqual(len(dev), 96)
        self.assertTrue(all(x["split"] == "train" for x in train))
        self.assertTrue(all(x["split"] == "dev" for x in dev))
        allowed = {r["sha256"] for r in train}
        evaluation = dev + load("media-test")
        for key in (lambda r: r["sha256"], lambda r: normalize(r["ref"])):
            self.assertFalse({key(r) for r in train} & {key(r) for r in evaluation})
        for name in ("tdt-en-extra", "tdt-fa-extra", "more-bilingual"):
            if (WORK / (name + ".jsonl")).exists():
                self.assertTrue(all(r["sha256"] in allowed for r in load(name)))

    @unittest.skipUnless((WORK / "media-test.jsonl").exists(), "prepare Persian-Media")
    def test_media_holdout(self):
        from media_eval import check

        rows = check()
        self.assertEqual(len(rows), 120)
        self.assertEqual(len({r["id"].split("_part")[0] for r in rows}), len(rows))
        self.assertTrue(all(r["split"] == "test" for r in rows))

    @unittest.skipUnless((WORK / "tdt-en-initial-2.tzf").exists(), "train the specialist models")
    def test_specialist_export(self):
        from specialists import MODELS

        for lang, base in MODELS.items():
            first = Joiner(base)
            path = WORK / f"tdt-{lang}-initial-2.tzf"
            second = Joiner(path)
            restore = bytearray(second.base)
            for key in (W, B):
                shape, start, bits, *_ = first.tensors[key]
                end = start + 1056 * int(np.prod(shape[1:])) * bits // 8
                restore[start:end] = first.base[start:end]
            self.assertTrue(bytes(restore) == first.base)
            self.assertFalse(second.base == first.base)

    def test_wer(self):
        self.assertEqual(normalize("كتاب، می‌خوام! ۱۵ Test"), "کتاب میخوام 15 test")
        rows = [
            dict(group="mixed", seconds=2, ref="این is تست", hyp="این test تست"),
            dict(group="mixed", seconds=1, ref="hello", hyp=""),
        ]
        summary = score(rows)["all"]
        self.assertEqual(summary["wer"], 0.5)
        self.assertEqual(summary["latin_wer"], 1.0)

    @unittest.skipUnless(BASE.exists(), "unpack the base model for the round-trip test")
    def test_export(self):
        m = Joiner(BASE)
        w, b = m.parameters()
        with tempfile.TemporaryDirectory() as d:
            output = Path(d) / "checkpoint.tzf"
            m.export(w, b, output)
            self.assertEqual(m.base, output.read_bytes())
            w[50, 10] += 0.5
            b[33] -= 0.1
            m.export(w, b, output)
            changed = np.flatnonzero(
                np.frombuffer(m.base, "u1") != np.frombuffer(output.read_bytes(), "u1")
            )
            self.assertGreater(len(changed), 1)
            offsets = [m.tensors[k][1] for k in (W, B)]
            self.assertTrue(
                all(
                    offsets[0] <= i < offsets[0] + w.size
                    or offsets[1] <= i < offsets[1] + 4 * b.size
                    for i in changed
                )
            )

    @unittest.skipUnless((WORK / "test.jsonl").exists(), "prepare the evaluation set first")
    def test_disjoint(self):
        for key in (lambda x: x["sha256"], lambda x: normalize(x["ref"])):
            sets = [{key(r) for r in load(split)} for split in ("train", "dev", "test")]
            for a, b in itertools.combinations(sets, 2):
                self.assertFalse(a & b)
        allowed = {r["sha256"] for r in load("train")}
        for source in ("aligned", "cross"):
            self.assertTrue(
                all(r["split"] == "train" and r["sha256"] in allowed for r in load(source))
            )

    @unittest.skipUnless((WORK / "podcast.jsonl").exists(), "prepare the extended corpus first")
    def test_phone_and_podcast(self):
        training = load("phone") + load("podcast") + load("aligned")
        eva = load("phone-test") + load("dev") + load("test") + load("fresh-fa")
        self.assertTrue(all(x["split"] == "train" for x in training))
        self.assertEqual(len({x["sha256"] for x in training}), len(training))
        for key in (lambda r: r["sha256"], lambda r: normalize(r["ref"])):
            self.assertFalse({key(r) for r in training} & {key(r) for r in eva})
        for key in ("speaker", "prompt"):
            left = {r[key] for r in load("phone")}
            right = {r[key] for r in load("phone-test") if r["group"] == "read"}
            self.assertFalse(left & right)
        self.assertTrue(all(0 < x["seconds"] <= 20 for x in training))


if __name__ == "__main__":
    unittest.main()
