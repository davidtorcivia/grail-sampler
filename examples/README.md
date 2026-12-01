# Inference Engine Integrations

GRAIL operates strictly on next-token logits, so it drops into any engine that exposes a per-step logits hook.

**Golden rule across all engines:** Always disable downstream tail truncation (`temperature=1.0, top_p=1.0, min_p=0.0, top_k=0, repeat_penalty=1.0`) when GRAIL is attached so the engine does not re-clip GRAIL's unclipped word-boundary tail.

| Engine | Example File | Single-Stream `GRAIL` | Dual-Stream `GRAIL-SC` | Draft-Contrast / Fork |
| :--- | :--- | :---: | :---: | :---: |
| **HuggingFace Transformers** | [huggingface_grail.py](huggingface_grail.py) | `GrailLogitsProcessor` | `generate_sc()` (batched `B=2`) | `generate_draft_sc()` (sparse cross-tokenizer) |
| **Apple Silicon MLX (`mlx-lm`)** | [mlx_grail_demo.py](mlx_grail_demo.py) | `GrailSampler` | `GrailSCSampler` (`B=2`) | `make_draft_sc_stepper()` + built-in KV/DeltaNet fork |
| **oMLX** | [omlx_integration.py](omlx_integration.py) | `OmlxGrailLogitsProcessor` + `~/.omlx/grail_models.json` | Via batch=2 stream | Optional |
| **vLLM (V0 & V1)** | [vllm_integration.py](vllm_integration.py) | `VllmGrailLogitsProcessor` (V0) / `VllmV1GrailLogitsProcessor` (V1) | Paired requests | N/A |
| **llama.cpp (Native C++17 & Python)** | [llamacpp_grail_sampler.hpp](llamacpp_grail_sampler.hpp), [llamacpp_integration.py](llamacpp_integration.py) | `llama_sampler_init_grail()` (C++17) + `LlamaCppGrailProcessor` | Custom dual-ctx loop | `llama_kv_cache_seq_rm` |
| **SGLang** | [sglang_integration.py](sglang_integration.py) | `SglangGrailLogitProcessor` (`CustomLogitProcessor`) | Paired requests | RadixAttention |
