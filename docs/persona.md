# Persona: seed + emergence

`personas/adam.md` is the **seed** identity — it is not the whole persona.

## How it evolves

1. **Style profiling** (`src/project_adam/style.py`). Every user turn updates a
   profiler with: average length, question/exclamation rate, emoji rate,
   lowercase ratio, vocabulary richness, and formal/casual markers. The profile
   is per user (`profile["style"]`) and global (`agent_memory/style_global.json`).
2. **Voice note in the prompt.** The per-user profiler produces one sentence
   ("This person writes short messages (~5 words, casual), usually asks
   questions…") which is appended to the user prompt, so Adam mirrors register.
3. **Learned overlay.** Every 30 interactions the agent rewrites
   `agent_memory/persona_learned.md`:
   - with an API backend: the last five approved exchanges plus the aggregate
     style are summarised into 3–5 voice traits;
   - with a local model: a deterministic note is derived from the profiler.
   `Persona.load_learned()` merges it into the system prompt under
   "Voice learned from conversations". The previous version is kept as `.bak`.
4. **Weights.** Per-user LoRA already adapts on approved replies with an eval
   gate; the overlay steers it, the adapter internalises it.

## What this is not

- It does not rewrite `personas/adam.md`; the seed stays under version control.
- It does not fabricate memories or facts; only register/voice traits.
- 30 turns is the default trigger (`style_global.n % 30`), deliberately slow so
  one unusual conversation cannot redefine the persona.

## Why this matches the goal

The persona is not installed by an instruction dataset. It starts from the seed
file and is shaped by how people actually talk, which is what property 10 of the
architecture asks for.
