# Wiring Audit — does every component actually reach a consumer?

**Date:** 2026-12-07
**Scope:** `src/project_adam/` after the alignment pass.
**Question:** which components are constructed, which are *called*, and which of
their outputs are actually consumed? A component that is instantiated but never
invoked (or whose output nobody reads) is wired in name only.

Legend: **→** output consumed · **⊘** constructed but not driven at runtime ·
**~** telemetry only (stored/exposed, no decision uses it).

## 1. Online chat path

| Component | Constructed | Called from | Output consumed by |
|---|---|---|---|
| SensoryEncoder | `agent.__init__` | `_build_td_features`, `_learn_from_turn` | TD features, episode `latent_z`, profile |
| WorkingMemory | `__init__` | `chat` (add, goal, hypothesis, gated context) | prompt context, consolidation, eviction |
| EpisodicMemory | `__init__` | `chat` (add/search), `_learn_from_turn` (reward/rpe) | consolidation, LoRA replay, selector availability |
| SemanticMemory | `__init__` | `chat` (extract/retrieve/add) | prompt context, TD features, selector |
| ProceduralMemory | `__init__` | `chat` (update_from_rpe, record, retrieve) | hint stored ~, fast path |
| SpatialMemory | `__init__` | `chat` (extract_from_text) | triple store, retrieval, grid training |
| DiffMemory | `__init__` | `chat` retrieve, consolidator update | `profile["memory_patterns"]` → persona prompt |
| RLCore (TD) | `__init__` | `_learn_from_turn` | RPE → SFL, encoder, efficacy, episode |
| SFL | `__init__` | `chat` (temperature, update), `_learn_from_turn` | temperature, `q_value` → selector/metacog |
| WorldModel | `__init__` | `chat` (observe_from_text), selector | EFE, trajectories, MCTS, uncertainty |
| WebSearch | `__init__` | `chat` (questions), `language.generate` | prompt web context, semantic facts |
| Metacog | `__init__` | `chat` (act/learn/calibrate), WM gate | meta_action, gate probability, self-talk |
| Language | `__init__` | selector / teacher | reply, logits → confidence |
| ActionSelector | `__init__` | `chat` | reply, meta_action, used_search |
| Somatic | `__init__` | `chat` (forward + post-RPE update) | `somatic_bias` → instruction |
| Efficacy | `__init__` | `_learn_from_turn`, feedback | 4 features → metacog policy |
| Persona | `__init__` | prompt builder, selector instruction | system prompt |
| Profiles | `__init__` | every turn | per-user state, adapters, histories |
| MCP server | entry point | tools | routes to agent methods |
| Consolidator | `__init__` | REPLAY action, idle thread, API/MCP | memory updates |
| SelfPlay | if enabled | daemon | episodes via teacher |
| LoRA adapter | `__init__` | every N interactions | adapter file per user |

## 2. Dead or half-wired links found (and fixed)

| # | Symptom | Root cause | Fix |
|---|---|---|---|
| W1 | EFE never influenced a decision | `_efe_select_action` returned early unless `_outcome_predictor` existed; the predictor was only created inside `efe()` / `record_outcome()`, both unreachable first | predictor created in `WorldModel.__init__`; readiness check requires 2 training steps; outcomes recorded on every slow-path turn |
| W2 | EFE crashed even when called | `torch.exp(prior_logvar)` with a Python float | `math.exp` |
| W3 | TD ignored probability weighting (§4a) | `update()` had no `probability` argument | `w(p)` scales the eligibility update; agent passes metacognitive confidence |
| W4 | Grid/place cells never driven by conversation | `path_integrate()` only callable manually | `SpatialMemory.observe_entity()` anchors relation endpoints deterministically and feeds replay; `add()` calls it |
| W5 | The agent's own reply could be gated out of WM | PFC gate applied to all roles | gate applies to sensory input only |
| W6 | Outcome predictor never trained offline | consolidator only updated the Bayesian model | `_update_world_model` also trains the predictor |
| W7 | STDP defined but never invoked | no call site | `_train_ensemble` calls `_stdp_update`; orientation fixed to `post^T @ pre` |
| W8 | Self-play stored degenerate pairs | no quality filter | short/echo/duplicate gate; local teacher pairs get lower reward |
| W9 | API had no sensory input | `ChatRequest` text-only | base64 `image_base64`/`audio_base64` → `chat(..., image=, audio=)` |

## 3. Outputs that are still telemetry-only (not bugs, but not decisions)

| Field | Produced in | Read by | Note |
|---|---|---|---|
| `procedural_hints` | `chat` | profile API / UI | spec §7a forbids showing hints to the LM, so it is recorded only |
| `schema_connections` | `chat` | profile API | graph edges are used via `semantic.traverse`; this list is a log |
| `keyword_matches` | `chat` | profile API | count log for the dashboard |
| `somatic_state` (8-dim) | somatic forward | profile | only the scalar bias reaches the instruction |
| `latent_z` (last 5) | encoder | profile | DiffMemory uses the full embedding, not this preview |

If any of these should influence behaviour, that is a design change, not a
wiring fix. They are listed so the next audit does not rediscover them.

## 4. Journal fidelity of the repaired links

| Mechanism | Paper | Status |
|---|---|---|
| TD(λ) + eligibility traces | Sutton & Barto 1998; Schultz et al. 1997 | ✅ update rule and RPE shape faithful |
| Probability weighting | Tversky & Kahneman 1992 | ✅ now applied in TD and SFL; γ is the rounded 0.65 |
| Expected free energy | Friston et al. 2015 | ✅ corrected to `-pragmatic - KL` (was `+KL`, which rewarded uncertainty); predictor trained online + offline |
| Amortized outcome predictor | Friston et al. 2015 (approximation) | 🟡 the paper uses rollouts; the MLP is an explicit engineering shortcut |
| Entity anchoring → grid replay | Moser et al. 2008 | 🟡 metric anchors are hash-based (symbolic→metric), not physical motion |
| STDP | Markram 1997; Bi & Poo 1998 | 🟡 asymmetric temporal window over pattern steps; not spike trains |
| Hebbian update | Hebb 1949 | ✅ `Δw = lr(pre·post − decay·w)` |
| Somatic marker | Damasio 1996 | ✅ online post-outcome update; prediction used next turn |
| Self-efficacy | Bandura 1977/1997 | ✅ four sources; physiological = 1 − engagement |
| Spaced repetition | Cepeda et al. 2006 | ✅ increasing intervals; exact schedule is engineering choice |
| Calibration | Nelson & Narens 1990 | ✅ `1 − |confidence − performance|` |
| Working memory | Baddeley 1992/2000; Miller 1956 | ✅ 3 buffers + rehearsal; 7 slots (Cowan's 4 is a known simplification) |

## 5. Still open

- Human-level validation of the behavioural claims (harness exists, no study).
- Two-task forgetting experiment.
- 150M model training.
- Vision/audio are reachable but not triggered from text chat (by design).
- SFL reference point: spec now states the current Q(f), matching the code.
- Multimodal input is opt-in by design: text chat does not probe sensors, but
  the REST API now carries images/audio explicitly.
- Human validation kit exists (`scripts/human_eval/`) but has not been run.
