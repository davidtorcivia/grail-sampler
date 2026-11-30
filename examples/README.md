# Inference Engine Integrations

GRAIL operates strictly on next-token logits (`0 MB` extra weights, `0` model hooks), so it drops into any engine that exposes a per-step logits hook.

**Golden rule across all engines:** Always disable downstream tail truncation (`temperature=1.0, top_p=1.0, min_p=0.0, top_k=0, repeat_penalty=1.0`) when GRAIL is attached so the engine does not re-clip GRAIL's unclipped word-boundary tail.

| Engine | Example File | Single-Stream `GRAIL` | Dual-Stream `GRAIL-SC` | Basin/LLR Fork Rollback |
| :--- | :--- | :---: | :---: | :---: |
| **HuggingFace Transformers** | [huggingface_grail.py](huggingface_grail.py) | `GrailLogitsProcessor` | `GrailSCLogitsProcessor` | Custom loop |
| **Apple Silicon MLX (`mlx-lm`)** | [mlx_grail_demo.py](mlx_grail_demo.py) | `GrailSampler` | `GrailSCSampler` | Built-in (`<0.5 ms` KV/DeltaNet rewind) |
| **oMLX** | [omlx_integration.py](omlx_integration.py) | `OmlxGrailLogitsProcessor` + `~/.omlx/grail_models.json` | Via batch=2 stream | Optional |
| **vLLM (V0 & V1)** | [vllm_integration.py](vllm_integration.py) | `VllmGrailLogitsProcessor` (V0) / `VllmV1GrailLogitsProcessor` (V1) | Paired requests | N/A |
| **llama.cpp / `llama-cpp-python`** | [llamacpp_integration.py](llamacpp_integration.py) | `LlamaCppGrailProcessor` + C++ `llama_sampler_i` skeleton | Custom dual-ctx loop | `llama_kv_cache_seq_rm` |
| **SGLang** | [sglang_integration.py](sglang_integration.py) | `SglangGrailLogitProcessor` (`CustomLogitProcessor`) | Paired requests | RadixAttention |
