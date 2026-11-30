"""Mock smoke tests validating every engine integration adapter in `examples/` without requiring GPUs."""
from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

import numpy as np
import torch

from grail_sampler import GrailConfig

from examples.llamacpp_integration import LlamaCppGrailProcessor, LlamaTokenizerAdapter
from examples.omlx_integration import OmlxGrailLogitsProcessor, load_omlx_grail_config
from examples.sglang_integration import SglangGrailLogitProcessor
from examples.vllm_integration import VllmGrailLogitsProcessor, VllmV1GrailLogitsProcessor


class _MockTokenizer:
    eos_token_id = 0

    def __init__(self) -> None:
        self._vocab = {
            "<eos>": 0,
            " the": 1,
            " storage": 2,
            " engine": 3,
            "ing": 4,
            " manifestation": 5,
            " drops": 6,
            ".": 7,
        }
        self._inv = {v: k for k, v in self._vocab.items()}

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return "".join(self._inv.get(int(i), "") for i in ids)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [1, 2, 3]


class _MockLlama:
    def __init__(self) -> None:
        self._pieces = [b"<eos>", b" the", b" storage", b" engine", b"ing", b" manifestation", b" drops", b"."]

    def token_eos(self) -> int:
        return 0

    def n_vocab(self) -> int:
        return len(self._pieces)

    def detokenize(self, ids: list[int]) -> bytes:
        return b"".join(self._pieces[i] for i in ids if 0 <= i < len(self._pieces))

    def tokenize(self, text: bytes, add_bos: bool = False) -> list[int]:
        return [1, 2]


class TestEngineIntegrations(unittest.TestCase):
    def test_omlx_config_and_processor(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "grail_models.json"
            p.write_text(json.dumps({"enabled_models": ["test-model"], "preset": "stock_technical"}))
            cfg = load_omlx_grail_config("test-model", p)
            self.assertIsNotNone(cfg)
            assert cfg is not None
            self.assertEqual(cfg.anti_nominalization, 0.50)
            self.assertIsNone(load_omlx_grail_config("other-model", p))

        tok = _MockTokenizer()
        proc = OmlxGrailLogitsProcessor(tok, prompt_text="storage engine", cfg=GrailConfig.goldilocks())
        logits = np.array([-4.0, 0.5, 2.0, 1.5, -2.0, 1.0, 2.5, 0.0], dtype=np.float32)
        out = proc([1, 2], logits)
        self.assertEqual(out.shape, logits.shape)
        self.assertTrue(np.all(np.isfinite(out)))

    def test_vllm_v0_and_v1_adapters(self) -> None:
        tok = _MockTokenizer()
        v0 = VllmGrailLogitsProcessor(tok, prompt_text="storage engine", cfg=GrailConfig.goldilocks())
        logits = torch.tensor([-4.0, 0.5, 2.0, 1.5, -2.0, 1.0, 2.5, 0.0])
        out1 = v0([1, 2], [], logits)
        out2 = v0([1, 2], [3], logits)
        self.assertEqual(out1.shape, logits.shape)
        self.assertFalse(bool(torch.any(torch.isnan(out2)).item()))
        self.assertTrue(bool(torch.isfinite(out2[6]).item()))
        self.assertEqual(v0._seen_generated, 1)

        # V1 batch adapter (verifies live output_ids ingestion across steps)
        v1 = VllmV1GrailLogitsProcessor(vllm_config=None, device=torch.device("cpu"))
        v1.tok = tok
        live_outputs: list[int] = []

        class _Params:
            extra_args = {"grail_preset": "goldilocks"}

        class _BatchUpdate:
            removed = ()
            added = [(0, _Params(), [1, 2], live_outputs)]
            moved = ()

        v1.update_state(_BatchUpdate())
        batch_logits = torch.stack([logits, logits.clone()], dim=0)
        batch_out = v1.apply(batch_logits)
        self.assertEqual(batch_out.shape, batch_logits.shape)
        self.assertTrue(torch.all(torch.isfinite(batch_out)))
        live_outputs.append(3)
        v1.apply(batch_logits)
        self.assertEqual(v1.req_seen[0], 1)
        self.assertEqual(len(v1.req_procs[0].state["surp_win"]), 1)

    def test_llamacpp_adapter(self) -> None:
        llm = _MockLlama()
        tok = LlamaTokenizerAdapter(llm)
        self.assertEqual(tok.eos_token_id, 0)
        proc = LlamaCppGrailProcessor(llm, prompt_text="storage engine", cfg=GrailConfig.stock_technical())
        scores = np.array([-4.0, 0.5, 2.0, 1.5, -2.0, 2.5, 2.5, 0.0], dtype=np.float32)
        out = proc(np.array([1, 2], dtype=np.int64), scores)
        self.assertEqual(out.shape, scores.shape)
        # Anti-nominalization in stock_technical() suppresses " manifestation" (5) vs " drops" (6)
        self.assertLess(float(out[5]), float(out[6]) - 0.1)

    def test_sglang_adapter(self) -> None:
        tok = _MockTokenizer()
        sg = SglangGrailLogitProcessor(tokenizer=tok)
        logits = torch.tensor([[-4.0, 0.5, 2.0, 1.5, -2.0, 2.5, 2.5, 0.0]])
        out = sg(logits, [{"__req_id": "r1", "preset": "stock_technical", "prompt_text": "storage engine"}])
        self.assertEqual(out.shape, logits.shape)
        self.assertLess(float(out[0, 5]), float(out[0, 6]) - 0.1)


if __name__ == "__main__":
    unittest.main()
