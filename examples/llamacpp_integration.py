"""llama.cpp integration for GRAIL (Python `llama-cpp-python` + native C++ `llama_sampler_i` reference).

Requirements (Python bindings):
    pip install -e ".[torch]" llama-cpp-python

Usage (`llama-cpp-python`):

    from llama_cpp import Llama, LogitsProcessorList
    from examples.llamacpp_integration import LlamaCppGrailProcessor
    from grail_sampler import GrailConfig

    llm = Llama(model_path="model.gguf", n_ctx=4096)
    prompt = "Why B-Trees Still Beat LSM-Trees on Read-Heavy Workloads\\n\\n"
    proc = LlamaCppGrailProcessor(llm, prompt_text=prompt, cfg=GrailConfig.goldilocks())

    # Always disable llama.cpp's truncating cutoffs (top_p=1.0, min_p=0.0, top_k=0) so GRAIL owns the tail.
    out = llm(
        prompt,
        max_tokens=1024,
        temperature=1.0,
        top_p=1.0,
        min_p=0.0,
        top_k=0,
        repeat_penalty=1.0,
        logits_processor=LogitsProcessorList([proc]),
    )
    print(out["choices"][0]["text"])

Native C++ `llama_sampler_i` integration:
    See `LLAMACPP_NATIVE_SAMPLER_CPP` at the bottom of this file for a minimal `llama_sampler_i`
    skeleton that drops directly into `llama.cpp`'s `llama_sampler_chain_add(...)`.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch

from grail_sampler import GrailConfig, GrailLogitsProcessor


class LlamaTokenizerAdapter:
    """Thin tokenizer adapter exposing a `llama_cpp.Llama` vocab to `GrailLogitsProcessor`."""

    def __init__(self, llm: Any):
        self._llm = llm
        self.eos_token_id = int(llm.token_eos())
        n_vocab = int(llm.n_vocab())
        vocab: dict[str, int] = {}
        for tid in range(n_vocab):
            try:
                piece = llm.detokenize([tid]).decode("utf-8", errors="ignore")
            except Exception:
                piece = ""
            # Ensure unique key per token ID for vocab table scanning
            key = piece if piece not in vocab else f"{piece}\x00{tid}"
            vocab[key] = tid
        self._vocab = vocab

    def get_vocab(self) -> dict[str, int]:
        return self._vocab

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        raw = self._llm.detokenize([int(i) for i in ids])
        return raw.decode("utf-8", errors="ignore") if isinstance(raw, (bytes, bytearray)) else str(raw)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        raw = text.encode("utf-8") if isinstance(text, str) else text
        return [int(i) for i in self._llm.tokenize(raw, add_bos=add_special_tokens)]


class LlamaCppGrailProcessor:
    """Drop-in `llama-cpp-python` `LogitsProcessor` (`(input_ids: ndarray, scores: ndarray) -> ndarray`)."""

    def __init__(
        self,
        llm: Any,
        prompt_text: str = "",
        cfg: GrailConfig | None = None,
        tokenizer_adapter: Any | None = None,
    ):
        tok = tokenizer_adapter if tokenizer_adapter is not None else LlamaTokenizerAdapter(llm)
        self.proc = GrailLogitsProcessor(
            tokenizer=tok,
            lm_head_weight=None,
            prompt_text=prompt_text,
            cfg=cfg or GrailConfig.goldilocks(),
            device="cpu",
            vocab_size=int(llm.n_vocab()) if hasattr(llm, "n_vocab") else None,
        )

    def reset(self) -> None:
        self.proc.reset()

    def __call__(self, input_ids: np.ndarray, scores: np.ndarray) -> np.ndarray:
        ids_t = torch.as_tensor(np.asarray(input_ids, dtype=np.int64)).reshape(1, -1)
        scores_np = np.asarray(scores, dtype=np.float32)
        scores_t = torch.from_numpy(scores_np.reshape(1, -1))
        out_t = self.proc(ids_t, scores_t)
        return out_t[0].numpy().astype(scores.dtype, copy=False)


# Native C++ `llama.cpp` sampler chain reference (`llama_sampler_i` interface, 0 external deps).
LLAMACPP_NATIVE_SAMPLER_CPP = r"""
// Minimal native llama.cpp `llama_sampler_i` plugin for GRAIL Word-Boundary vs. Subword Split,
// Morphological Stem Anti-Echo, and Two-Sided Goldilocks Surprisal Thermostat.
//
// Add to a llama_sampler_chain right BEFORE `llama_sampler_init_dist(seed)`:
//   llama_sampler_chain_add(smpl, llama_sampler_init_grail(vocab, /*flat_boost=*/0.20f, /*hot_cool=*/0.12f));
//   llama_sampler_chain_add(smpl, llama_sampler_init_dist(seed));

#include "llama.h"
#include <algorithm>
#include <cmath>
#include <deque>
#include <string>
#include <unordered_map>
#include <vector>

struct grail_ctx {
    const llama_vocab * vocab;
    float flat_boost;
    float hot_cool;
    float subword_min_p = 0.02f;
    float subword_temp  = 0.72f;
    std::vector<bool> ws_mask;       // true for word-start / punctuation tokens
    std::vector<bool> nl_mask;       // true for tokens containing '\n'
    std::vector<std::string> stem5;  // 5-char lowercase morphological stem (empty if exempt)
    std::deque<float> surp_win;      // rolling 64-token surprisal window
    std::deque<std::string> recent_stems;
    float last_lse = 0.0f;
    std::unordered_map<llama_token, float> last_logits;
};

static void grail_apply(struct llama_sampler * smpl, llama_token_data_array * cur_p) {
    auto * ctx = static_cast<grail_ctx *>(smpl->ctx);
    const size_t n = cur_p->size;
    if (n == 0) return;

    // 1. Compute softmax over candidates and word-start probability mass.
    float max_l = -INFINITY;
    for (size_t i = 0; i < n; ++i) max_l = std::max(max_l, cur_p->data[i].logit);
    double sum_exp = 0.0, ws_mass = 0.0;
    size_t top_i = 0;
    for (size_t i = 0; i < n; ++i) {
        if (cur_p->data[i].logit == max_l) top_i = i;
        double e = std::exp(double(cur_p->data[i].logit - max_l));
        sum_exp += e;
        if (ctx->ws_mask[cur_p->data[i].id]) ws_mass += e;
    }
    ctx->last_lse = max_l + float(std::log(sum_exp + 1e-12));
    ws_mass /= std::max(sum_exp, 1e-12);

    // 2. Subword-Continuation Guard: strictly mid-word -> crisp spelling clamp (min_p=0.02 @ T=0.72).
    if (!ctx->ws_mask[cur_p->data[top_i].id] && ws_mass < 0.20) {
        const float thresh = max_l + std::log(ctx->subword_min_p);
        for (size_t i = 0; i < n; ++i) {
            if (cur_p->data[i].logit < thresh || ctx->nl_mask[cur_p->data[i].id]) {
                cur_p->data[i].logit = -INFINITY;
            } else {
                cur_p->data[i].logit /= ctx->subword_temp;
            }
        }
        return;
    }

    // 3. Two-Sided Goldilocks Surprisal Thermostat (word boundaries stay 100% unclipped!).
    float eff_temp = 1.0f;
    if (ctx->surp_win.size() >= 24) {
        float s_bar = 0.0f;
        for (float s : ctx->surp_win) s_bar += s;
        s_bar /= float(ctx->surp_win.size());
        if (ctx->flat_boost > 0.0f && s_bar < 2.15f) {
            float deficit = std::clamp((2.15f - s_bar) / 1.15f, 0.0f, 1.0f);
            eff_temp = 1.0f + ctx->flat_boost * deficit;
        } else if (ctx->hot_cool > 0.0f && s_bar > 2.68f) {
            float excess = std::clamp((s_bar - 2.68f) / 0.65f, 0.0f, 1.0f);
            eff_temp = std::max(0.84f, 1.0f - ctx->hot_cool * excess);
        }
    }

    // 4. Local 64-content-token morphological stem log-frequency damping + temperature scaling.
    std::unordered_map<std::string, int> stem_cnt;
    for (const auto & st : ctx->recent_stems) stem_cnt[st]++;
    for (size_t i = 0; i < n; ++i) {
        const auto & st = ctx->stem5[cur_p->data[i].id];
        if (!st.empty()) {
            auto it = stem_cnt.find(st);
            if (it != stem_cnt.end()) {
                cur_p->data[i].logit -= 0.42f * std::log1p(float(it->second));
            }
        }
        cur_p->data[i].logit /= eff_temp;
    }
}
"""
