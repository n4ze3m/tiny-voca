import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from test_export import small_model, utterance

from tiny_voca.config import Config
from tiny_voca.export import Exportable, _FrameOwners, export
from tiny_voca.model import TinyVoca


class OptimizedExportTest(unittest.TestCase):
    def test_frame_owners_with_zero_durations(self):
        durations = torch.tensor([[0, 3, 0, 1, 0]])
        ends = durations.cumsum(1)
        frame = torch.arange(4)[None]
        expected = (ends[:, None, :] <= frame[:, :, None]).sum(-1)
        self.assertEqual(expected.tolist(), [[1, 1, 1, 3]])
        torch.testing.assert_close(_FrameOwners.apply(ends, frame), expected)

    def test_packed_filter_matches_filter(self):
        model = small_model()
        reference, optimized = Exportable(model), Exportable(model, optimized=True)
        rng = torch.Generator().manual_seed(3)
        for name, fft, hop in (("synth", 512, 128), ("noise", 256, 64)):
            for samples in (256, 768, 2304):
                signal = torch.randn(1, samples, generator=rng)
                shape = (1, samples // hop + 3, fft // 2 + 1)
                real, imaginary = torch.randn(shape, generator=rng), torch.randn(shape, generator=rng)
                target = reference._filter(signal, real, imaginary, name, fft, hop)
                # The optimized path needs one response frame less.
                result = optimized._packed_filter(signal, real[:, :-1], imaginary[:, :-1], name, fft, hop)
                torch.testing.assert_close(result, target, rtol=1e-5, atol=3e-6)

    def test_onnx_same_audio_standard_ops(self):
        try:
            import onnx
            import onnxruntime as ort
        except ImportError:
            self.skipTest("onnx and onnxruntime are required")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        model = small_model()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            baseline = export(model, root / "base.onnx", external_noise=True)
            candidate = export(model, root / "optimized.onnx", external_noise=True, optimized=True)
            graph = onnx.load(candidate)
            onnx.checker.check_model(graph)
            self.assertTrue(all(n.domain in ("", "ai.onnx") for n in graph.graph.node))
            self.assertFalse(any(n.op_type == "IsNaN" for n in graph.graph.node))
            self.assertLess(len(graph.graph.node), len(onnx.load(baseline).graph.node))
            sessions = [ort.InferenceSession(str(p), options, providers=["CPUExecutionProvider"]) for p in (baseline, candidate)]
            for length in (1, 11, 45):
                ids, stress = utterance(length)
                feed = {"tokens": ids.numpy(), "stress": stress.numpy(), "voice": np.array([1]),
                        "speed": np.array([1.0], dtype=np.float32), "pitch_shift": np.array([0.0], dtype=np.float32),
                        "pitch_range": np.array([1.0], dtype=np.float32),
                        "noise": np.random.default_rng(4).standard_normal((1, 200000), dtype=np.float32)}
                (a, da), (b, db) = (session.run(None, feed) for session in sessions)
                np.testing.assert_array_equal(da, db)
                self.assertEqual(a.shape, b.shape)
                self.assertLess(np.linalg.norm(a - b), 1e-5 * max(np.linalg.norm(a), 1e-12))

    def test_optimized_needs_opset_16(self):
        with self.assertRaises(ValueError):
            export(small_model(), "unused.onnx", optimized=True, opset=15)

    def test_attention_tile_options(self):
        model = small_model()
        for size in (0, -1, model.config.max_frames + 1):
            with self.assertRaises(ValueError):
                export(model, "unused.onnx", optimized=True, attention_tile=size)
        with self.assertRaises(ValueError):
            export(model, "unused.onnx", attention_tile=64)

    def test_attention_tiles_keep_full_context(self):
        try:
            import onnx
            import onnxruntime as ort
        except ImportError:
            self.skipTest("onnx and onnxruntime are required")
        torch.manual_seed(9)
        config = Config(channels=64, heads=2, feedforward=128, predictor_channels=32,
                        encoder_layers=1, prosody_layers=1, acoustic_layers=2)
        model = TinyVoca(config).eval()
        # Pin one frame per token so the tests exercise exact tile boundaries.
        torch.nn.init.zeros_(model.duration.out.weight)
        torch.nn.init.constant_(model.duration.out.bias, 0.5)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = [export(model, root / f"{tile}.onnx", optimized=True, external_noise=True,
                            attention_tile=tile) for tile in (None, 64)]
            tiled = onnx.load(paths[1])
            onnx.checker.check_model(tiled)
            self.assertEqual(sum(n.op_type == "Loop" for n in tiled.graph.node), 3)
            sessions = [ort.InferenceSession(str(p), options, providers=["CPUExecutionProvider"]) for p in paths]
            noise = np.random.default_rng(5).standard_normal((1, 200000), dtype=np.float32)
            for length in (1, 63, 64, 65, 127, 128, 129):
                ids, stress = utterance(length)
                feed = {"tokens": ids.numpy(), "stress": stress.numpy(), "voice": np.array([1]),
                        "speed": np.array([1.0], dtype=np.float32), "pitch_shift": np.array([0.0], dtype=np.float32),
                        "pitch_range": np.array([1.0], dtype=np.float32), "noise": noise}
                (a, da), (b, db) = [s.run(None, feed) for s in sessions]
                self.assertEqual(da.sum(), length)
                np.testing.assert_array_equal(da, db)
                self.assertEqual(a.shape, b.shape)
                self.assertLess(np.linalg.norm(a - b), 1e-5 * np.linalg.norm(a))


if __name__ == "__main__":
    unittest.main()
