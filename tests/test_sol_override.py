"""CPU invariants for the sol-attn override's pure planning helpers."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime/src"))

from sol_override import sink_spans, step_is_sparse, validate_token_aug


class _Layout:
    def __init__(self, seq_len, segments):
        self.seq_len = seq_len
        self.segments = segments


class SinkSpansTests(unittest.TestCase):
    def test_text_audio_video_layout(self):
        # the 124-frame 576x768 run: 1405 text rows, 414 target audio rows,
        # 16416 target video rows packed last
        layout = _Layout(18235, [(0, 1405, "text"), (1405, 1819, "audio"), (1819, 18235, "video")])
        sink_blocks, sink_q = sink_spans(layout)
        self.assertEqual(sink_blocks, [0, (1819 + 63) // 64])
        self.assertEqual(sink_q, [1405 // 64, (1819 + 63) // 64])
        self.assertLess(sink_q[0], sink_q[1])

    def test_layout_without_audio_keeps_prefix_rows_dense_as_queries(self):
        layout = _Layout(200, [(0, 100, "text"), (100, 200, "video")])
        sink_blocks, sink_q = sink_spans(layout)
        self.assertEqual(sink_blocks, [0, 2])
        self.assertEqual(sink_q, list(sink_blocks))

    def test_missing_video_segment_raises(self):
        with self.assertRaises(RuntimeError):
            sink_spans(_Layout(10, [(0, 10, "text")]))
        with self.assertRaises(RuntimeError):
            sink_spans(_Layout(10, [(0, 10, "video")]))

    def test_block_count_covers_every_prefix_row(self):
        prefix = 1823
        layout = _Layout(prefix + 64, [(0, prefix, "text"), (prefix, prefix + 64, "video")])
        sink_blocks, _ = sink_spans(layout)
        self.assertEqual(sink_blocks[1], 29)
        self.assertGreaterEqual(sink_blocks[1] * 64, prefix)


class StepWindowTests(unittest.TestCase):
    def test_matches_the_recipe_sigmas_within_tolerance(self):
        wanted = (0.9729729890823364, 0.9230769276618958, 0.800000011920929)
        self.assertTrue(step_is_sparse(0.9729729890823364, wanted))
        self.assertTrue(step_is_sparse(0.9230769276618958 + 1e-12, wanted))
        self.assertFalse(step_is_sparse(1.0, wanted))
        self.assertFalse(step_is_sparse(0.0, wanted))

    def test_empty_window_is_never_sparse(self):
        self.assertFalse(step_is_sparse(1.0, ()))


class TokenAugTests(unittest.TestCase):
    def test_accepts_zero_and_sixtyfour_steps(self):
        self.assertEqual(validate_token_aug(0), 0)
        self.assertEqual(validate_token_aug(256), 256)
        self.assertEqual(validate_token_aug(192), 192)

    def test_rejects_out_of_range_or_off_grid_values(self):
        for bad in (-64, 1, 63, 65, 320):
            with self.assertRaises(ValueError):
                validate_token_aug(bad)


if __name__ == "__main__":
    unittest.main()
