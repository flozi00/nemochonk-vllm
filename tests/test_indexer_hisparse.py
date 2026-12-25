# SPDX-License-Identifier: Apache-2.0
"""Regression tests for ML5 HiSparse indexer slot mapping (BUG-023/023b) and v0.36 compat (BUG-024)."""

from types import SimpleNamespace
import unittest

import torch


class TestHiSparseCacheHandleCompat(unittest.TestCase):
    """BUG-024: HiSparseCacheHandle exposes dummy_batch directly in v0.36.0
    and under cache.forward.dummy_batch in later DBO nightlies."""

    @staticmethod
    def _resolve_dummy_batch(cache: object) -> bool:
        if hasattr(cache, "forward"):
            return bool(cache.forward.dummy_batch)
        if hasattr(cache, "dummy_batch"):
            return bool(cache.dummy_batch)
        raise AttributeError(
            "HiSparseCacheHandle has neither 'forward' nor 'dummy_batch'"
        )

    def test_v036_direct_dummy_batch(self) -> None:
        self.assertTrue(self._resolve_dummy_batch(SimpleNamespace(dummy_batch=True)))
        self.assertFalse(self._resolve_dummy_batch(SimpleNamespace(dummy_batch=False)))

    def test_dbo_forward_dummy_batch(self) -> None:
        c_true = SimpleNamespace(forward=SimpleNamespace(dummy_batch=True))
        c_false = SimpleNamespace(forward=SimpleNamespace(dummy_batch=False))
        self.assertTrue(self._resolve_dummy_batch(c_true))
        self.assertFalse(self._resolve_dummy_batch(c_false))

    def test_missing_both_fails_loud(self) -> None:
        with self.assertRaises(AttributeError):
            self._resolve_dummy_batch(SimpleNamespace())


@unittest.skipUnless(torch.cuda.is_available(), "Triton kernel test requires CUDA")
class TestML5IndexerSlotMapping(unittest.TestCase):
    """BUG-023 / BUG-023b: compute_ml5_indexer_slot_mapping computes valid slots
    directly from (query_start_loc, seq_lens, block_table) even when
    common_attn_metadata.slot_mapping is all -1 under HiSparse."""

    def test_prefill_chunked_verify_and_dummy_requests(self) -> None:
        from nemochonk_vllm.model.indexer import compute_ml5_indexer_slot_mapping

        dev = torch.device("cuda")
        out = torch.empty(128, dtype=torch.int64, device=dev)
        # Req 0: prefill 70 tokens (seq_len=70, qlen=70), blocks=[10, 25]
        # Req 1: chunked prefill 4 tokens (seq_len=132, qlen=4, start_pos=128), blocks=[11, 12, 33]
        # Req 2: MTP verify 5 tokens (seq_len=66, qlen=5, start_pos=61), blocks=[7, 9]
        # Req 3: CUDA-graph dummy null-block req (seq_len=1, qlen=1), blocks=[0, 1]
        # Req 4: CUDA-graph dummy seq_len=0 req (seq_len=0, qlen=1), blocks=[5, 6]
        qsl = torch.tensor([0, 70, 74, 79, 80, 81], dtype=torch.int32, device=dev)
        sl = torch.tensor([70, 132, 66, 1, 0], dtype=torch.int32, device=dev)
        bt = torch.tensor(
            [
                [10, 25, 0],
                [11, 12, 33],
                [7, 9, 0],
                [0, 1, 0],
                [5, 6, 0],
            ],
            dtype=torch.int32,
            device=dev,
        )
        res = compute_ml5_indexer_slot_mapping(
            num_tokens=81,
            query_start_loc=qsl,
            seq_lens=sl,
            block_table=bt,
            block_size=64,
            out=out,
        )
        got = res.cpu().tolist()
        expected = (
            [10 * 64 + i for i in range(64)]
            + [25 * 64 + i for i in range(6)]
            + [33 * 64 + i for i in range(4)]
            + [7 * 64 + 61, 7 * 64 + 62, 7 * 64 + 63, 9 * 64 + 0, 9 * 64 + 1]
            + [-1, -1]
        )
        self.assertEqual(got, expected)
        self.assertEqual(out[81:].cpu().tolist(), [-1] * (128 - 81))

    def test_mtp_draft_decode_advances_slot(self) -> None:
        from nemochonk_vllm.model.indexer import compute_ml5_indexer_slot_mapping

        dev = torch.device("cuda")
        out = torch.full((4,), -1, dtype=torch.int64, device=dev)
        qsl = torch.tensor([0, 1, 2], dtype=torch.int32, device=dev)
        bt = torch.tensor([[7, 9], [12, 15]], dtype=torch.int32, device=dev)

        # Draft step 1: seq_lens=[64, 65] -> positions 63 and 64
        sl1 = torch.tensor([64, 65], dtype=torch.int32, device=dev)
        compute_ml5_indexer_slot_mapping(
            num_tokens=2, query_start_loc=qsl, seq_lens=sl1,
            block_table=bt, block_size=64, out=out,
        )
        self.assertEqual(out.cpu().tolist(), [7 * 64 + 63, 15 * 64 + 0, -1, -1])

        # Draft step 2: seq_lens=[65, 66] -> positions 64 and 65 (crosses block boundary for req 0!)
        sl2 = torch.tensor([65, 66], dtype=torch.int32, device=dev)
        compute_ml5_indexer_slot_mapping(
            num_tokens=2, query_start_loc=qsl, seq_lens=sl2,
            block_table=bt, block_size=64, out=out,
        )
        self.assertEqual(out.cpu().tolist(), [9 * 64 + 0, 15 * 64 + 1, -1, -1])


if __name__ == "__main__":
    unittest.main()
