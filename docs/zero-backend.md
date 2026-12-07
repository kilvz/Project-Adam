# ZeroLM backend (from-scratch model)

Project Adam can run on a model trained from zero instead of a HuggingFace
Qwen checkpoint. The zero model lives in a separate repo:
[adam-zero](https://github.com/kilvz/adam-zero).

## Setup

```bash
pip install -e /path/to/adam-zero   # exposes the `adam_zero` package
cp config.zero.yaml config.yaml     # base_model -> exported model dir
python3 -m project_adam
```

The model directory must contain `zero_config.json`, `model.pt` and
`tokenizer.json` (produced by `zerollm.backend.export_model`).

## What still works

All 22 COGNET components. The model replaces only the generator:

* `LanguageInterface` streaming (`TextIteratorStreamer`), sentence stopping,
  prompt building, memory/web context injection.
* Per-user LoRA adapters, via `zerollm/lora.py` (no PEFT dependency).
  Adam's existing `state_dict()` + `"lora" in key` save/load contract is
  preserved by naming parameters `lora_A` / `lora_B`.
* `_lora_train_step` online adaptation: `forward(input_ids, labels)` returns
  `.loss`, and only adapters have `requires_grad=True`.
* `metacog.estimate_confidence` receives `scores` stacked from `generate()`.

## What changes

* 12.6M parameters instead of 1.5B: expect Bible/corpus-style answers, weak
  general knowledge.
* No 4-bit bitsandbytes quantization (the model is already small, runs in
  bf16).
* `agent.load_model()` runtime switching still targets HF checkpoints; restart
  Adam to change the zero model.

## Online adaptation on the zero backend

`zerollm/lora.py` wraps `q_proj`/`v_proj` with `LoRALinear`, whose parameters are
created in the *base weight's* dtype and device. That matters when the model is
loaded in bf16 on CPU: before this fix the adapter was float32 and every forward
pass died with a dtype mismatch.

Adam's adaptation step (`_lora_train_step`) works unchanged:

- 512-token window, prompt tokens masked with `-100`
- persistent `AdamW` across turns, replay buffer + recent examples
- L2 anchor on `lora_B` (starts at zero, so the base model is untouched)
- eval gate: an adapter that worsens held-out loss is rolled back

A real-model check lives in `adam-zero/tests/test_lora_real_model.py`; it skips
unless `models/bible-zero` (or `$ZERO_MODEL_DIR`) exists.
