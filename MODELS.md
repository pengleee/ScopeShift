# Models and scoring server

All scoring ran offline on the author's Mac (Mac16,7, 48 GB; `study/data/status_dev120/environment.json`) through the `llama-server` binary (llama.cpp) bundled with the Ollama app, started from the GGUF weights that Ollama had installed. No remote model API was called.

## Weights

| Model in the paper | Ollama name | Architecture, parameters, quantization (Ollama library page) | License (Ollama license layer) | Weight file SHA-256 (run manifests) | Size (bytes) |
|---|---|---|---|---|---|
| Llama 3 8B (instruction-tuned) | `llama3:latest` | llama, 8.03B, Q4_0 | Meta Llama 3 Community License | `6a0746a1ec1aef3e7ec53868f220ff6e389f6f8ef87a01d77c96807de94ca2aa` | 4,661,211,424 |
| Qwen2.5 7B Instruct | `qwen2.5:7b-instruct-q4_K_M` | qwen2, 7.62B, Q4_K_M | Apache License 2.0 | `2bada8a7450677000f678be90653b85d364de7db25eb5ea54136ada5f3933730` | 4,683,073,952 |
| Gemma 3 12B (instruction-tuned) | `gemma3:12b` | gemma3, 11.8B, Q4_K_M | Gemma Terms of Use | `13576eb6dd8d9d04b4da04d015ff343968628d3c2984195569d9d3585651d4f1` | 7,309,830,496 |

Sources: SHA-256 and sizes from the run manifests and `study/data/status_dev120/environment.json`. Architecture, parameter count, quantization and license from the model-layer entries on ollama.com (`/library/llama3:latest`, `/library/qwen2.5:7b-instruct-q4_K_M`, `/library/gemma3:12b`); the model-layer digests shown there (`6a0746a1ec1a`, `2bada8a74506`, `13576eb6dd8d`) are the first twelve hex digits of the SHA-256 values above. The weights are not redistributed in this repository.

## Server

| Used for | Server build (as recorded in the manifests) | Server binary SHA-256 | Back end |
|---|---|---|---|
| Experiment 1: `pilot`, `confirm`, `order_check` | `b1-39febd2ad` | `00089aaa72646759fbaae9fa38ab0e47a984b40cf9e3d544dcea9db455d4e154` | Metal GPU (`gpu_layers` 99) |
| Experiment 1: `confirm_cpu` | `b1-39febd2ad` | same | CPU (`gpu_layers` 0) |
| Experiment 2: `status_pilot`, `status_dev120`, `status_dev120_replay`, `status_confirm` | `b1-6c01da627` | `3806b140070f86d9fb4ab6eb90bebeda995bcba313a17590d34d3332d406e951` | Metal GPU (`gpu_layers` 99) |

Binary path: `/Applications/Ollama.app/Contents/Resources/llama-server` (`study/src/runtime.py`). The Ollama app version that shipped each build is not recorded. Runtime flags of the Experiment 2 runs (context 2048, parallel 1, `cache_prompt`, seed 0, greedy settings, top 256 log-probabilities first and the full vocabulary when needed) are in the environment records of `status_dev120`.
