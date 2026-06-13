# COGNET Architecture Revision Plan
## Integrating 17 Verified Brain/Behavior Papers (Phase 1-4)

**Generated:** Sequential thinking session `arch-revision-plan` (8 steps)
**Source papers:** `docs/papers/brain-behavior-foundations.md` (17 verified landmark works)
**Current baseline:** 57/57 architecture tests, 225/225 full tests pass

---

## 1. Coverage Assessment: Current vs. Required

| Paper | Current Depth | Gap | Integration Mechanism | Phase |
|-------|---------------|-----|----------------------|-------|
| **1. McClelland (CLS)** | DEEP | None — DiffMemory + consolidation exactly implements complementary learning | n/a | 0 |
| **2. Squire (Memory Systems)** | DEEP | None — 5-system memory matches taxonomy | n/a | 0 |
| **3. Bliss & Lømo (LTP)** | PARTIAL | No Hebbian plasticity, no STDP, no cell assemblies | **Rev A**: HebbianPlasticity layer | 1 |
| **4. O'Keefe/Moser (Place/Grid)** | PARTIAL | Spatial memory is symbolic graph only — no metric grid cells, no place fields, no path integration | **Rev B**: GridCellLayer + PlaceCellField | 2 |
| **5. Baddeley (WM)** | PARTIAL | WM is flat 64-slot buffer — no phonological loop, no visuospatial sketchpad, no 7±2 | **Rev C**: Multi-component WM (3 sub-buffers) | 2 |
| **6. Miller 1956 (7±2)** | PARTIAL | No chunking — WM doesn't compress n-grams | **Rev D**: Chunking in WM | 2 |
| **7. Hebb (Cell Assemblies)** | PARTIAL | No correlation-based weight updates, no assembly-level competition | **Rev A**: Hebbian plasticity | 1 |
| **8. Schultz (RPE/Dopamine)** | DEEP | TD error drives all learning — matches dopamine broadcast | n/a | 0 |
| **9. Kahneman & Tversky (Prospect)** | SUPERFICIAL | Linear reward function, no loss aversion, no reference-dependence, no probability weighting | **Rev E**: S-shaped value function | 1 |
| **10. Tversky & Kahneman (Heuristics)** | SUPERFICIAL | No anchoring, no availability bias, no representativeness in selector | **Rev F**: Heuristic modules | 2 |
| **11. Damasio (Somatic Marker)** | SUPERFICIAL | No body-state biasing mechanism at all | **Rev G**: SomaticMarker module | 3 |
| **12. Bandura (Self-Efficacy)** | SUPERFICIAL | No self-efficacy estimate, no mastery/vicarious sources | **Rev I**: SelfEfficacy module | 3 |
| **13. Miller & Cohen (PFC Gate)** | PARTIAL | No explicit PFC gating of WM updates, no sustained activity maintenance | **Rev J**: PFC gating of WM | 1 |
| **14. Flavell (Metacognition)** | DEEP | Metacognitive controller with REINFORCE — good but missing calibration | **Rev K**: Metacognitive calibration (FOK, TOT) | 1 |
| **15. Friston (Free Energy)** | SUPERFICIAL | No predictive coding hierarchy, no active inference, no expected free energy | **Rev L+M**: Predictive coding + Active inference | 4 |
| **16. Karpicke (Retrieval)** | PARTIAL | Self-play has 4 strategies but no spaced repetition scheduling | **Rev O**: Spaced repetition in self-play | 4 |
| **17. Edelman (Neural Darwinism)** | SUPERFICIAL | No selectionist competition, no degeneracy, no reentry, no developmental selection (variability generation) | **Rev N**: Selectionist competition + developmental selection in DiffMemory | 3 |

**Summary:** 4 papers at DEEP, 5 at PARTIAL, 8 at SUPERFICIAL/NONE → **16 revisions needed** (Rev A through Rev O).

---

## 2. Proposed Revisions (Detailed)

### Phase 1 — Foundations (Low Risk, High Impact)
*Target: 57 architecture tests pass on every commit*

#### Rev A: Hebbian Plasticity Layer (Bliss/Lømo + Hebb)
- **File:** `src/project_adam/memory/hebbian.py` (new)
- **Mechanism:** `delta_w = lr * (pre * post - decay * w)` — correlation-based weight update
- **Integration:** Wire into `DiffMemory` as supplementary learning signal alongside TD error — DiffMemory's MLP weights receive an additional Hebbian update term computed from pre/post activations during consolidation
- **STDP-like asymmetry:** For sequence learning, use temporal asymmetry: `delta_w = lr * (pre_t * post_{t+1})` making weights sensitive to temporal order
- **Impact:** ~60 LOC, +1 file
- **Test addition:** Verify Hebbian update correlates pre×post activations
- **Architecture test change:** None — new module is an enhancement to existing component

#### Rev E: Prospect Theory Value Function (Kahneman & Tversky 1979)
- **File:** `src/project_adam/rl_core.py`
- **Current (line 121-144):** Linear sentiment → reward mapping
- **Replacement:** S-shaped value function:
  - `v(x) = x^α` for gains (x ≥ 0), `v(x) = -λ(-x)^β` for losses (x < 0)
  - λ = 2.25 (loss aversion), α=β=0.88 (diminishing sensitivity)
  - Reference point = `profile.avg_sentiment` if available, else 0.0
- **Probability weighting (for expected value):** `w(p) = p^γ / (p^γ + (1-p)^γ)^{1/γ}` with γ=0.65
- **Impact:** ~40 LOC modification to `compute_reward()`
- **Test addition:** Verify asymmetry — negative reward weighted ~2.25× more than positive
- **Architecture test change:** None — same function signature, different math inside

#### Rev J: PFC Gating of WM (Miller & Cohen)
- **Files:** `src/project_adam/memory/working.py`, `src/project_adam/metacog.py`
- **Current (working.py line 62-87):** `add()` gates by relevance threshold only
- **Addition:** `MetacognitiveController` gets a `compute_gate(confidence, relevance) → [0,1]` method
  - `P(update_WM) = sigmoid(confidence * relevance - threshold)`
  - Gate is sampled stochastically — WM entry is probabilistic, not deterministic
- **Impact:** ~30 LOC in `metacog.py`, 10 LOC in `working.py`
- **Architecture test change:** None — WM still has same API

#### Rev H: Prospect-Theoretic Social Learning (Kahneman × SFL)
- **File:** `src/project_adam/sfl.py`
- **Current:** SFL uses symmetric Rescorla-Wagner: `Q(f) ← Q(f) + α·(R - Q(f))` — same learning rate for positive/negative
- **Addition:** Apply asymmetric weighting from Prospect Theory to social features:
  - Negative social signals (disapproval, disagreement) weighted `λ = 2.25×` more than positive (approval, agreement)
  - Reference-dependent social valuation: `expected_social = avg_sfl_q` from profile, deviations below reference weighted more heavily
  - Probability weighting applied to noisy social signals: `w(p) = p^γ / (p^γ + (1-p)^γ)^{1/γ}` with γ=0.65
- **Impact:** ~20 LOC in `sfl.py`
- **Architecture test change:** None — same `update()` signature, different weighting inside

#### Rev K: Metacognitive Calibration (Flavell deepen)
- **File:** `src/project_adam/metacog.py`
- **Current:** Confidence tracking without calibration against actual performance
- **Addition:**
  - `metacognitive_accuracy = 1 - |confidence - actual_performance|`
  - FOK (feeling-of-knowing): confidence at retrieval time vs. whether retrieval succeeded
  - TOT (tip-of-tongue): high confidence + failed retrieval → flag as TOT state
- **Impact:** ~50 LOC in `metacog.py`
- **Architecture test change:** None

### Phase 2 — Structural Changes
*Requires careful refactoring of existing modules*

#### Rev B: Metric Spatial Memory (O'Keefe/Moser)
- **File:** `src/project_adam/memory/spatial.py`
- **Current (line 29-116):** Symbolic triple store — `(a, relation, b)` strings only
- **Addition:**
  - `GridCellLayer`: Learned 2D embedding of spatial coordinates (inspired by hex grid modulation)
  - `PlaceCellField`: Gaussian bump at encoded locations — retrieval via nearest-neighbor in 2D space
  - Path integration: `position += velocity * dt` with velocity from sensory input or recurrent dynamics
- **Integration:** `SpatialMemory.consolidate()` replays spatial trajectories through grid cells
- **Impact:** ~100 LOC added to `memory/spatial.py`
- **Architecture test change:** None — existing methods still work, new methods added

#### Rev C: Multi-Component WM (Baddeley + Miller 7±2)
- **File:** `src/project_adam/memory/working.py`
- **Current (line 6-112):** Single flat buffer with sliding eviction
- **Refactoring:**
  - Baddeley's 4th component, the **central executive**, is already delegated to `MetacognitiveController` (attention control, strategy selection, goal maintenance). The report's Rev J (PFC gating) further strengthens this mapping. No structural change needed for the central executive.
  - Split into 3 sub-buffers:
    - **Phonological:** Verbal tokens (string chunks) with articulatory rehearsal loop — periodic refresh via re-reading
    - **Visuospatial:** Position embeddings (2D coordinate arrays) — built from spatial encoder output
    - **Episodic buffer:** Cross-modal bindings (content + position tuples) — shared capacity
  - 7±2 capacity per buffer (4-9 items) — enforced via eviction when exceeded
  - Items decay with `τ = 15s` (Baddeley's 2s rehearsal loop scaled up for LLM time constants)
- **Impact:** Refactor `memory/working.py`, ~150 LOC
- **Architecture test change:** WM class name stays `WorkingMemory`, same API methods — tests unaffected

#### Rev D: Chunking in WM (Miller)
- **File:** `src/project_adam/memory/working.py`
- **Addition:** `_chunk()` method that detects repeated n-grams (n=2,3) within current session tokens and compresses them into single WM entries
  - Chunk detection via n-gram frequency within the session — when same 3-word phrase appears 3+ times, it becomes a chunk
  - Chunk is stored as `{"chunk": "pos:neg:3x", "expanded": "positive:negative:3times"}` 
- **Impact:** ~30 LOC in `working.py`
- **Architecture test change:** None

#### Rev F: Heuristic Modules (Tversky & Kahneman 1974)
- **File:** `src/project_adam/selector.py`
- **Current:** Fast path uses hardcoded intents, slow path uses LLM
- **Addition:** 3 heuristic biases in `ActionSelector.select()`:
  - **Anchoring:** `_slow_path()` initial world model simulation starts from prior state (already partially done — formalize it)
  - **Availability:** `_fast_path()` for general queries uses recency-weighted sampling of last 5 episodes instead of uniform sampling
  - **Representativeness:** Semantic memory retrieval weights patterns by similarity prototype (already partially in DiffMemory retrieval — add explicit prototypicality score)
- **Impact:** ~60 LOC in `selector.py`
- **Architecture test change:** None — new internal methods

### Phase 3 — New Modules
*New source files, wired into agent.py*

#### Rev G: Somatic Marker Module (Damasio)
- **File:** `src/project_adam/somatic.py` (new)
- **Mechanism:** 3-layer MLP (16→8→1) learns "body state" representations from:
  - Sentiment × engagement cross-product (4 features)
  - Recent RPE (running mean of last 10)
  - Interaction length (proxy for arousal)
  - User profile features (familiarity, trust)
- **Training signal:** `somatic_error = |action_outcome - somatic_prediction|`
- **Integration:** Somatic signals bias `ActionSelector` fast-path decisions when `confidence < 0.4` (intuitive before deliberate)
- **Wired in:** `CognitiveAgent.__init__()` instantiates `SomaticMarker` on mid/high hardware tiers
- **Stored in:** `UserProfile.somatic_state` as 8-dim vector
- **Persona hook:** `Persona.get_behavioral_rules()` incorporates somatic_state as modulation — high arousal (long interactions) shifts rules toward cautious/avoidant responses, matching Damasio's finding that body state biases decision style
- **Impact:** ~80 LOC, +1 file
- **Architecture test change:** +1 component entry in test_architecture.py

#### Rev I: Self-Efficacy Module (Bandura)
- **File:** `src/project_adam/efficacy.py` (new)
- **Mechanism:** Tracks 4 sources of efficacy:
  - **Mastery:** Running average of `reward > 0` rate (last 20 interactions)
  - **Vicarious:** Social feature learning value (`sfl_q`) — learning from others' success
  - **Verbal persuasion:** Linguistic sentiment from user (positive/negative ratio)
  - **Physiological:** Engagement length proxy (longer = more aroused = lower perceived efficacy)
- **Output:** 4-dim efficacy vector + scalar `composite_efficacy = mean(sources)`
- **Integration:** Feeds into `MetacognitiveController` as 4 additional features (expanded policy input from 5→9)
- **Key hook:** `should_explore()` uses `efficacy * confidence` — low efficacy + moderate confidence → explore (Bandura's "I can try even if uncertain")
- **Persona hook:** Self-efficacy beliefs feed into `PersonaManager.generate()` — the persona's behavioral rules reflect the agent's efficacy state (e.g., low efficacy → humble/hesitant persona, high efficacy → confident/assertive persona), matching Bandura's finding that efficacy beliefs shape self-concept
- **Impact:** ~90 LOC, +1 file
- **Architecture test change:** +1 component entry

#### Rev N: Selectionist Competition + Developmental Selection (Edelman)
- **File:** `src/project_adam/memory/diffmemory.py`
- **Current (line 53-317):** MLP stores patterns via gradient descent — no competition or variation mechanisms
- **Additions — implements all 3 Edelman tenets:**
  - **Developmental selection (variability generation):** Noisy perturbations applied to MemoryMLP weights during initialization and periodically during idle time — `w += N(0, σ²)` with σ = 0.01. This creates structural diversity in the pattern space before any selection pressure acts on it. Matches Edelman's primary repertoire formation.
  - **Experiential selection (pattern competition):** Patterns compete for survival via LRU pruning + surprise-gated retention. Patterns that are never accessed (low retrieval, zero reconstruction error) are pruned. Patterns that are accessed frequently survive. Matches Edelman's secondary repertoire selection.
  - **Degeneracy:** Multiple (structurally different) MLP patterns that map to same functional output. Implemented as ensemble of 3 small MemoryMLP instances instead of 1 — if one fails to reconstruct, degenerate alternatives take over
  - **Reentry:** Bidirectional signaling between DiffMemory and EpisodicMemory — retrieved DiffMemory patterns re-activate the episodic traces that created them (implemented as cross-index: each DiffMemory pattern stores `episode_ids` list, and episodic retrieval consults DiffMemory for related pattern IDs)
- **Impact:** ~100 LOC in `diffmemory.py`
- **Architecture test change:** DiffMemory still has same API

### Phase 4 — Framework Unification
*Fundamental changes to inference-time architecture*

#### Rev L: Predictive Coding Hierarchy (Friston)
- **File:** `src/project_adam/encoder.py`
- **Current (line 9-107):** Single VAE per modality — no hierarchy
- **Extension:** Stacked VAEs:
  - Level 1: Input → 128-dim latent (current VAE)
  - Level 2: 128 → 32-dim latent (new, top level)
- **Bottom-up:** Level 1 prediction errors → Level 2 updates its predictions
- **Top-down:** Level 2 predictions → Level 1 prior (replaces static learned prior with dynamic prediction)
- **Precision weighting:** Each level outputs a precision (inverse variance) — prediction errors are weighted by precision at the level above
- **Impact:** ~100 LOC in `encoder.py`
- **Architecture test change:** `_EncoderBase` still has `forward()`, `compute_loss()`, `train_step()`

#### Rev M: Active Inference (Friston)
- **File:** `src/project_adam/selector.py`
- **Current:** Epsilon-greedy exploration (in `_slow_path` temperature modulation)
- **Replacement:** Expected free energy for action selection:
  - `G(π) = -Σ Q(o|π) * log P(o) + Σ KL[Q(s|o,π) || Q(s|π)]`
  - Pragmatic (instrumental) term: `-Σ Q(o|π) * log P(o)` — prefer outcomes with high prior preference (reward)
  - Epistemic (information-seeking) term: `KL divergence` — prefer actions that reduce uncertainty about hidden states
- **Integration:** `ActionSelector._slow_path()` chooses exploration temperature based on EFE — not just uncertainty but *expected information gain*
- **Impact:** ~60 LOC in `selector.py`
- **Architecture test change:** None — same method signatures

#### Rev O: Spacing Effect (Karpicke)
- **File:** `src/project_adam/self_play.py`
- **Current:** Self-play generates Q→A pairs at fixed intervals (120s) with 4 strategies
- **Addition:** Spaced repetition scheduling:
  - Each topic tracked by `last_queried_time` and `interval_number`
  - Intervals grow: `1min → 5min → 30min → 2hr → 12hr`
  - Retrieval difficulty graded: easy queries (factual) at early intervals, hard queries (synthesis) at later intervals
- **Impact:** ~40 LOC in `self_play.py`
- **Architecture test change:** None — same `_generate_question()` signature

---

## 3. Cross-Paper Integration Effects

Several papers reinforce each other — here are the interactions to capitalize on:

| Interaction | Papers | Mechanism |
|-------------|--------|-----------|
| Hebbian × DiffMemory | 3, 7, 17 | Hebbian updates to DiffMemory MLP + selectionist competition creates darwinian learning dynamics |
| Efficacy × Metacognition | 12, 14 | Self-efficacy features (4) expand metacognitive policy input, enabling confidence-calibrated action selection |
| Somatic × Fast path | 11, 10 | Somatic markers bias heuristics — body state modulates anchoring/availability in fast decisions |
| Prospect × SFL | 9, 4c | Social rewards weighted asymmetrically (negative social signals 2.25× positive) — changes social learning dynamics |
| Predictive coding × Encoder | 15, 1 | Hierarchical VAE with Friston-style precision weighting extends the CLS efficient coding principle |
| Active inference × Exploration | 15, 10 | EFE replaces epsilon-greedy — exploration is driven by epistemic value (information gain), not random noise |

---

## 4. Testing Strategy

### New Tests Required (per revision)

| Rev | Test Focus | Test File | Count |
|-----|------------|-----------|-------|
| A | Hebbian weight update correlates pre×post | `tests/test_hebbian.py` | 3 |
| B | Grid cell 2D embedding, place field nearest-neighbor | `tests/test_spatial_extras.py` | 3 |
| C | Buffer capacity 7±2, rehearsal refresh | `tests/test_working_extras.py` | 4 |
| D | n-gram chunking detection | `tests/test_working_extras.py` | 2 |
| E | Loss aversion asymmetry (negative 2.25×) | `tests/test_rl_core.py` | 2 |
| F | Anchoring, availability, representativeness | `tests/test_selector_extras.py` | 3 |
| H | Asymmetric social weighting, reference-dependent SFL | `tests/test_sfl_extras.py` | 2 |
| G | Somatic marker training, somatic biasing | `tests/test_somatic.py` | 3 |
| I | Self-efficacy mastery tracking, 4 sources | `tests/test_efficacy.py` | 3 |
| J | PFC gate probability ∈ [0,1] | `tests/test_metacog_extras.py` | 2 |
| K | FOK, TOT detection | `tests/test_metacog_extras.py` | 3 |
| L | Predictive coding hierarchy bottom-up/top-down | `tests/test_encoder_extras.py` | 3 |
| M | EFE pragmatic vs epistemic terms | `tests/test_selector_extras.py` | 2 |
| N | Degeneracy fallback, reentry bidirectional, developmental noise | `tests/test_diffmemory_extras.py` | 4 |
| O | Spaced repetition interval scheduling | `tests/test_self_play_extras.py` | 2 |

**Total new tests:** ~41

### Architecture Test Updates

Only **Revs G, I** require new architecture test entries (new component entries in `COMPONENT_NAMES`). Every other revision modifies existing components — the architecture test list stays unchanged.

### Baseline Verification

```
PYTHONPATH=src python3 -m pytest tests/test_architecture.py -q  # 57 must pass
PYTHONPATH=src python3 -m pytest tests/ -q --ignore=tests/test_integration.py  # 225+ must pass
```

---

## 5. Implementation Order

```
Phase 1 ─────────────────────────────────────────────────────────────
  Rev A: HebbianPlasticity          │ ~60 LOC  │ 3 new tests
  Rev E: Prospect Theory value fn   │ ~40 LOC  │ 2 new tests
  Rev H: Prospect-theoretic SFL     │ ~20 LOC  │ 2 new tests
  Rev J: PFC WM gating              │ ~40 LOC  │ 2 new tests
  Rev K: Metacognitive calibration  │ ~50 LOC  │ 3 new tests
  └── Total: ~210 LOC, 4 files (1 new), 12 tests
  └── Baseline: 57/57 arch tests, 225/225 full tests

Phase 2 ─────────────────────────────────────────────────────────────
  Rev B: Metric spatial memory      │ ~100 LOC │ 3 new tests
  Rev C: Multi-component WM         │ ~150 LOC │ 4 new tests (refactor)
  Rev D: Chunking in WM             │ ~30 LOC  │ 2 new tests
  Rev F: Heuristic modules          │ ~60 LOC  │ 3 new tests
  └── Total: ~340 LOC, 3 files modified, 12 tests
  └── Baseline: 57/57 arch tests, +12 tests → ~249 full tests

Phase 3 ─────────────────────────────────────────────────────────────
  Rev G: SomaticMarker (new module) │ ~80 LOC  │ 3 new tests
  Rev I: SelfEfficacy (new module)  │ ~90 LOC  │ 3 new tests
  Rev N: Selectionist+Dev selection │ ~100 LOC │ 4 new tests
  └── Total: ~270 LOC, 2 new files, 10 tests
  └── Requires arch test updates: +2 component entries
  └── Baseline: 59/59 arch tests, +10 tests → ~259 full tests

Phase 4 ─────────────────────────────────────────────────────────────
  Rev L: Predictive coding hierarchy│ ~100 LOC │ 3 new tests
  Rev M: Active inference           │ ~60 LOC  │ 2 new tests
  Rev O: Spaced repetition          │ ~40 LOC  │ 2 new tests
  └── Total: ~200 LOC, 3 files modified, 7 tests
  └── Baseline: 59/59 arch tests, +7 tests → ~266 full tests
```

**Grand total:** ~1020 LOC added/modified across 4 phases, 41 new tests.

---

## 6. Risk Assessment

| Phase | Risk | Mitigation |
|-------|------|------------|
| 1 | Low — all additions to existing modules with preserved APIs | Run `test_architecture.py` after each Rev commit |
| 2 | Medium — `working.py` refactor touches core chat loop | Isolate buffer splits behind `WorkingMemory` API; all existing callers  |
| 3 | Medium — new modules need wiring into `agent.py.__init__()` | Follow pattern of existing 20 components; test with `test_architecture.py` |
| 4 | Medium — active inference changes exploration logic, may affect behavior | Compare `explore_rate` before/after on 100-turn interaction test |

---

## 7. Summary

The 17-paper audit reveals that COGNET's current architecture is **strong on memory systems and RL** (DEEP coverage of McClelland, Squire, Schultz, Flavell) but **superficial or absent on decision biases, body-based cognition, social learning theory, predictive coding, and neural selectionism**.

The **16 proposed revisions** (Rev A through Rev O, including the recovered Rev H) close every gap while preserving the architecture's 57 compliance tests and 20-component structure. New revisions also wire somatic markers and self-efficacy into the Persona system, ensuring body-state and efficacy beliefs shape the agent's identity overlay. The phased plan prioritizes high-impact, low-risk changes first (Phase 1: ~210 LOC, 12 tests) and defers framework-level revisions to Phase 4 (~200 LOC, 7 tests).

**Next actionable step:** Implement Phase 1, starting with Rev A (HebbianPlasticity) — the most fundamental gap and the easiest to test.
