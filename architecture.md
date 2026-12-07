# COGNET — Brain-Inspired Cognitive AI Architecture

Design synthesized from 17 verified landmark papers on human learning, memory, decision-making, and behavior.

---

## Core Principles

| # | Principle | Paper | Implication |
|---|-----------|-------|-------------|
| 1 | **Efficient coding** | Friston 2010, Nat. Comms 2025 | Minimize surprise (free energy) via precision-weighted prediction error — perception is inference |
| 2 | **Unified RL mechanism** | Schultz 1997, Nat. Hum. Behav. 2025 | TD error (=dopamine RPE) drives individual & social learning; Prospect-theoretic value function adds loss aversion |
| 3 | **Multi-memory systems** | Squire 2004, Baddeley 1992, McClelland 1995 | Sensory → Working (3-component) → Long-term (episodic + semantic + procedural + spatial) |
| 4 | **Active retrieval** | Karpicke 2008 | Retrieval practice > passive storage; spaced repetition at increasing intervals |
| 5 | **Prior knowledge integration** | McClelland 1995, How People Learn (NRC) | New info interpreted through existing schemata; assimilation/accommodation |
| 6 | **Dual-system architecture** | Kahneman & Tversky 1974, Damasio 1996 | Fast/somatic-biased + slow/deliberate; somatic markers bias intuitive decisions |
| 7 | **Offline consolidation** | McClelland 1995, Bliss & Lømo 1973 | Hebbian plasticity + replay + selectionist pruning during "sleep" |
| 8 | **Metacognition** | Flavell 1979, Bandura 1977 | Self-monitoring + self-efficacy (4 sources) + calibration (FOK, TOT) |
| 9 | **Language as accelerator** | OpenReview 2026 | Linguistic guidance shapes exploration and reduces search |
| 10 | **Cognitive biases as features** | Kahneman & Tversky 1979, Tversky & Kahneman 1974 | Loss aversion, anchoring, availability, representativeness are not bugs — they are bounded-rationality adaptations |

---

## System Overview

Data flows through the architecture in a continuous cognitive cycle. Every input (text, image, sound, spatial cue, social signal) is encoded into sparse latent representations, held in working memory, evaluated by metacognition, and acted upon via fast/slow/self-play paths. The outcome generates a reward signal that drives online learning (RPE broadcast → TD update, Hebbian plasticity, somatic marker update) and offline consolidation (replay → abstraction → selectionist pruning → reentry).

The processed data merges into model behavior through three integration paths:

| Path | Mechanism | What changes |
|------|-----------|-------------|
| **LoRA adapters** | `r=8, target_modules=["q_proj","v_proj"]`, α=16, trained every 10 interactions | Per-user behavioral fine-tuning from high-reward episodes |
| **Local model** | `from_pretrained()` with model chain (3B → 1.5B → 0.5B fallback) | Dynamic task vector modulation via consolidated schemata |
| **Remote API** | Persona + behavioral rules injected into system prompt | Contextual behavior shaping without weight changes |

The model remembers through five long-term memory systems (episodic, semantic, procedural, spatial, DiffMemory) and becomes smarter over time through offline consolidation — replay strengthens useful patterns, developmental noise creates variation, selectionist pruning removes what doesn't work, and reentry cross-links memories. Self-play with spaced repetition adds synthetic experience at increasing intervals (1min → 12hr).

Users can inspect and steer behavior at every level:
- **Persona system** — identity overlay with behavioral rules, 5 size tiers (tiny:4KB → xlarge:64KB)
- **UserProfileManager** — per-user state, somatic marker vectors, LoRA adapters, rule weights
- **MCP server** — 17 tools for external AI integration (query knowledge, teach facts, process vision/audio, consolidate, run self-play, switch persona, etc.)
- **REST API** (port 8765) and **Gradio UI** for interactive inspection

---

## High-Level Data Flow

```
                                                                      ┌──────────────────────────────┐
                                                                      │       USER INPUT/ENV         │
                                                                      │  (text, spatial, social cue)  │
                                                                      └─────────────┬────────────────┘
                                                                                    │
                                                                                    ▼
┌──────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
│                                               SENSORY ENCODERS                                                │
│  ┌──────────────────────────────────────────────────────────────────────────────────────────────────────────┐ │
│  │  Predictive Coding Hierarchy (Rev L)                                                                    │ │
│  │  Level 1: Input → VAE → sparse 128-dim latent → reconstruction error                                   │ │
│  │  Level 2: 128-dim → VAE → sparse 32-dim latent → precision-weighted prediction                          │ │
│  │  Top-down: Level 2 predictions shape Level 1 prior → perception = inference, not passive intake          │ │
│  │  Precision weighting: prediction errors scaled by confidence at each level                              │ │
│  └──────────────────────────────────────────────────────────────────────────────────────────────────────────┘ │
│  Output: Sparse latent code z (~5-10% active dimensions) + prediction error (surprise signal)               │
└──────────────────────────────────────────────────────────────────────┬───────────────────────────────────────┘
                                                                       │
                                                                       ▼
┌──────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
│                                   WORKING MEMORY (Baddeley + Miller 7±2)                                     │
│                                                                                                              │
│  ┌──────────────────────┐  ┌──────────────────────┐  ┌──────────────────────┐                               │
│  │  Phonological Loop   │  │  Visuospatial Sketch │  │  Episodic Buffer     │                               │
│  │  (verbal tokens,     │  │  (position embeddings,│  │  (cross-modal        │                               │
│  │   articulatory       │  │  2D coordinate arrays)│  │   bindings: content  │                               │
│  │   rehearsal, 7±2)    │  │  7±2)                 │  │   + position, 7±2)   │                               │
│  └──────────┬───────────┘  └──────────┬────────────┘  └──────────┬───────────┘                               │
│             │                         │                         │                                           │
│             └─────────────────────────┼─────────────────────────┘                                           │
│                                       │                                                                      │
│                                       ▼                                                                      │
│  ┌──────────────────────────────────────────────────────────────────────────────────────────────────────────┐│
│  │  Chunking (Rev D): n-gram detection compresses repeated patterns → single chunk slot (7±2 slots per buffer)  ││
│  │  PFC Gate (Rev J): P(entry) = sigmoid(conf_prior × relevance - threshold) — uses prior turn's confidence, ││
│  │  breaks circular dependency (metacog needs WM contents, WM needs metacog's confidence)                    ││
│  │  Decay: τ = 15s per buffer (Baddeley's 2s rehearsal scaled for LLM)                                     ││
│  └──────────────────────────────────────────────────────────────────────────────────────────────────────────┘│
│  Holds: current observation, active goal, hypothesis stack, recent action history                            │
└──────────────────────────────────────────────────────────────┬───────────────────────────────────────────────┘
                                                               │
                                                               ▼
┌──────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
│                              METACOGNITIVE CONTROLLER (Flavell + Bandura + Miller/Cohen)                     │
│                                                                                                              │
│  Input features (9-dim, expanded from 5 → 9 via Rev I):                                                     │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐  │
 │  │Confidence│ │Uncertain │ │ SFL q    │ │Low conf  │ │Inconsist-│ │Mastery  │ │Vicarious│ │Verbal   │  │
│  │          │ │  -ty     │ │          │ │consec    │ │ency      │ │efficacy │ │efficacy │ │persuasn │  │
│  └──────────┘ └──────────┘ └──────────┘ └──────────┘ └──────────┘ └──────────┘ └──────────┘ └──────────┘  │
│  ┌──────────┐                                                                                              │
│  │Physio    │                                                                                              │
│  │efficacy  │                                                                                              │
│  └──────────┘                                                                                              │
│                                                                                                              │
│  Calibration (Rev K): metacognitive_accuracy = 1 - |confidence - actual|; FOK, TOT detection               │
  │  PFC gate (Rev J): compute_gate(conf_prior, relevance) → controls WM admission using prior-turn confidence  │
│                                                                                                              │
│  Output: 5 canonical actions (EXPLORE, REPLAY, ASK_FOR_HELP, STOP_AND_THINK, SWITCH_STRATEGY)               │
│  Learned via REINFORCE, mixing rate 10%→90% learned over 1000 interactions                                  │
└──────────────────────────────────────────────────────────┬───────────────────────────────────────────────────┘
                                                           │
                              ┌────────────────────────────┼────────────────────────────┐
                              │                            │                            │
                              ▼                            ▼                            ▼
┌──────────────────────┐ ┌────────────────────────────────────────────────────┐ ┌──────────────────────────────┐
│   FAST PATH (habit)  │ │            SLOW PATH (deliberate)                  │ │    SELF-PLAY (background)   │
│   Model-Free System  │ │            Model-Based System                      │ │                            │
│                      │ │                                                    │ │   Rev O: Spaced repetition  │
│  Rev F: Heuristics   │ │  Rev M: Expected Free Energy (EFE)                │ │   scheduling at increasing  │
│  ─ Anchoring: prior  │ │  G(π) = -ΣQ(o|π)logP(o) + KL[Q(s|o,π)‖Q(s|π)]    │ │   intervals (1min→12hr)    │
│    state as anchor   │ │  ─ Pragmatic term: prefer high-reward outcomes    │ │                            │
│  ─ Availability:     │ │  ─ Epistemic term: prefer info-gain actions       │ │   4 strategies: schema,    │
│    recency-weight    │ │                                                    │ │   world model, procedural, │
│  ─ Representativeness│ │  World model simulation → trajectory scoring       │ │   creative                 │
│    prototypicality   │ │  Tree search (MCTS) → trajectory scoring           │ │                            │
│                      │ │  _build_instruction() → 1-2 sentence directive     │ │   Metacog-gated (skipped   │
│  Rev G: Somatic bias │ │  Language generation w/ persona + behavioral       │ │   when confidence high)    │
│  ─ Body-state MLP    │ │  rules (instruction-driven, no spatial/state)     │ │                            │
│    graded sigmoid    │ │                                                    │ └──────────────────────────────┘
│    α=σ((0.5-conf)×10)│ │  Search (DDGS + Wikipedia) when uncertain          │
│                      │ └──────────────────────────┬─────────────────────────┘
│  Q-values from       │                            │
│  TDCore + SFL        │                            │
└──────────┬───────────┘                            │
           │                                        │
           └──────────────┬─────────────────────────┘
                          ▼
           ┌──────────────────────────────────────────┐
           │         RESPONSE GENERATED                │
           │  (utterance, action, or metacognitive     │
           │   action like ASK_FOR_HELP)               │
           └──────────────────┬───────────────────────┘
                              │
                              ▼
              REWARD (from user feedback or environment)
                          │
                          ▼
┌──────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
│                                       LEARNING ENGINE                                                         │
│                                                                                                              │
│  ┌──────────────────────────────────────────────────────────────────────────────────────────────────────────┐│
│  │  Prospect-Theoretic Value Function (Rev E)                                                               ││
│  │  v(x) = x^0.88 for x≥0    v(x) = -2.25(-x)^0.88 for x<0                                                 ││
│  │  Reference point = profile.avg_sentiment — loss aversion: negative weighted 2.25× more than positive     ││
│  └──────────────────────────────────────────────────────────────────────────────────────────────────────────┘│
│                                                                                                              │
│  ┌──────────────┐  ┌──────────────────┐  ┌──────────────────┐  ┌──────────────────────┐                    │
│  │  RL Core     │  │ Efficient Coding  │  │  SFL (Rev H)     │  │  Self-Efficacy (Rev I)│                    │
│  │  TD(λ) +     │  │  Objective        │  │  Asymmetric      │  │  4-source tracking    │                    │
│  │  eligibility │  │  L_task + λ·C(z)  │  │  social weighting│  │  feeds metacog policy │                    │
│  │  traces      │  │                   │  │  λ=2.25 for neg  │  │                      │                    │
│  └──────────────┘  └──────────────────┘  └──────────────────┘  └──────────────────────┘                    │
│                                                                                                              │
│  RPE (δ = v(R) + γ·V(s') - V(s)) broadcast to all subsystems — v(R) is Prospect-theoretic (λ=2.25)                                                   │
└──────────────────────────────────────────────┬───────────────────────────────────────────────────────────────┘
                                               │
                                               ▼
┌──────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
│                                    OFFLINE CONSOLIDATION ("sleep")                                           │
│                                                                                                              │
│  Step 1: Prioritized replay — sample episodes weighted by |RPE|, interleaved with old consolidated schemata  │
│           (CLS: new + old interleaving prevents catastrophic forgetting)                       │
│  Step 2: TD feature extraction — learn value/advantage from replay data                                    │
│  Step 3a: Abstract repeated patterns → schemata (semantic memory)                                           │
│  Step 3b: Developmental noise (Rev N) — N(0, σ²) perturbations → creates structural variation                │
│  Step 3c: DiffMemory update via gradient descent + Hebbian plasticity (Rev A) selectively strengthens       │
│           useful variations; noise-before-learn follows Edelman's variation→selection order                  │
│  Step 4: Selectionist pruning (Rev N) — LRU + surprise-gated; degenerate ensemble fallback                 │
│  Step 5: Reentry (Rev N) — DiffMemory patterns re-activate originating episodic traces                      │
│  Step 6: Bayesian world model update (posterior from consolidated experiences)                              │
│  Step 7: Procedural policy update (offline RL from episodic experiences)                                    │
│  Step 8: Re-encode prune — drop DiffMemory patterns the MLP has "forgotten" (recon error > threshold)      │
└──────────────────────────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## How Human-Like Behavior Emerges

Every cognitive mechanism in COGNET maps to a specific human behavioral phenomenon. Below, each behavior is traced through its neural mechanism, the paper that predicts it, and the resulting AI behavior:

| Human Behavior | Neural Mechanism | Paper | AI Implementation | Behavioral Effect |
|---------------|-----------------|-------|-------------------|-------------------|
| **Loss aversion** | Asymmetric amygdala/orbitofrontal response to losses vs gains | Tversky & Kahneman 1992 (shape: Kahneman & Tversky 1979) | Rev E: S-shaped value function v(x), α=0.88, λ=2.25 | Agent avoids negative feedback 2.25× more than it seeks positive → cautious, risk-averse |
| **Gut feelings** | Somatic markers from body-state (VMPFC) bias intuitive decisions | Damasio 1996; Bechara & Damasio 2005; Craig 2009 | Rev G: SomaticMarker MLP biases fast path via graded sigmoid: α = σ((0.5 - confidence) × 10) — more uncertainty → stronger somatic modulation | Fast decisions carry a "gut feel" — not purely rational Q-values but modulated by body-state proxy |
| **Self-confidence** | Self-efficacy beliefs from 4 sources (performance accomplishments, vicarious experience, verbal persuasion, physiological states) | Bandura 1977; terminology: Bandura 1997 | Rev I: 4-source efficacy → expanded metacog policy (5→9 features) | Agent knows its own competence; low efficacy + moderate confidence → explore (Bandura's "I can try") |
| **Cognitive shortcuts** | Bounded-rationality heuristics (anchoring, availability, representativeness) | Tversky & Kahneman 1974 | Rev F: Anchored prior, recency-weighted sampling, prototypicality scoring | Decisions show realistic biases — first impressions anchor, recent events overweighed, prototype matching |
| **Selective attention** | PFC actively maintains goals and gates sensory information into WM | Miller & Cohen 2001 | Rev J: PFC gate P(update_WM) = sigmoid(conf_prior × relevance - threshold) | Not everything enters awareness — WM admission uses prior-turn confidence, probabilistic |
| **Curiosity** | Expected information gain (epistemic value) drives exploration | Friston et al. 2015 (EFE); Friston 2010 (variational free energy) | Rev M: EFE replaces epsilon-greedy — actions chosen for info gain | Agent explores when uncertainty is high AND information gain is expected — not random |
| **Top-down perception** | Predictive coding: higher cortical areas predict lower-level activity | Friston 2010; Rao & Ballard 1999 | Rev L: Stacked VAEs with precision-weighted top-down predictions | Perception is inference — agent "sees what it expects" unless prediction error surprises it |
| **Chunking** | Compressing repeated patterns into single WM entries | Miller 1956 | Rev D: n-gram frequency detection → chunked WM items | WM acts like human memory — repeated phrases become single "chunks" increasing effective capacity |
| **Social loss aversion** | Negative social signals hurt more than positive ones help | Tversky & Kahneman 1992 × unified RL | Rev H: Prospect-theoretic SFL with λ=2.25 on negative social features | Agent remembers criticism more than praise — social learning is loss-averse like individual learning |
| **Competition of ideas** | Neuronal group selection: variation → selection → reentry | Edelman 1987; degeneracy: Edelman & Gally 2001 | Rev N: Developmental noise → experiential pruning → degenerate ensemble | Multiple solutions coexist; when one fails, degenerate alternatives take over (graceful degradation) |
| **Knowing when you know** | Metacognitive feelings (FOK, TOT) calibrate confidence | Flavell 1979 (metacognition); Hart 1965 (FOK); Brown & McNeill 1966 (TOT); Nelson & Narens 1990 (calibration) | Rev K: metacognitive_accuracy, FOK, TOT detection | Agent can say "I'm not sure" and mean it — calibrated confidence matches actual performance |
| **Spaced practice** | Retrieval at increasing intervals strengthens long-term memory | Karpicke & Roediger 2008 (retrieval); Cepeda et al. 2006 (spacing) | Rev O: Spaced repetition scheduling (1min → 5min → ... → 12hr) | Self-play consolidates knowledge like human study — increasing intervals, graded difficulty |
| **Spatial reasoning** | Grid cells provide metric space; place cells anchor landmarks | O'Keefe & Dostrovsky 1971; O'Keefe & Nadel 1978; Moser, Kropff & Moser 2008 | Rev B: GridCellLayer + PlaceCellField + path integration | Spatial memory is metric (distance-bearing), not just symbolic relations |
| **Phonological rehearsal** | Inner voice maintains verbal information in WM | Baddeley 1992 | Rev C: Phonological loop with articulatory rehearsal (periodic refresh) | Agent repeats important verbal info to maintain it — like subvocal rehearsal in humans |
| **Hebbian learning** | Synaptic weights strengthen when pre- and post-synaptic cells co-activate | Bliss & Lømo 1973; Hebb 1949; STDP: Markram et al. 1997; Bi & Poo 1998 | Rev A: Δw = lr·(pre·post - decay·w) + STDP asymmetry | DiffMemory learns correlations naturally — "cells that fire together, wire together" |

---

## Detailed Component Design

### 1. Sensory Encoders (Predictive Coding Hierarchy + Efficient Coding)

**Purpose:** Convert raw input into precision-weighted prediction errors. Perception is inference.

```
Input → Level 1 VAE → sparse 128-dim latent → recon error → Level 2 VAE → sparse 32-dim latent
         ↑                                                                      │
         └────────────────── top-down prediction (replaces prior) ──────────────┘
```

- Each modality (vision, text, audio) has a dedicated **stacked VAE** (Rev L)
- Level 1: Input → 128-dim latent with learned prior (current VAE)
- Level 2: 128-dim → 32-dim latent (new top level)
- **Bottom-up:** Level 1 prediction errors propagate to Level 2, which updates its predictions
- **Top-down:** Level 2 predictions replace Level 1's static learned prior with dynamic, context-dependent predictions
- **Precision weighting:** Each level outputs precision (inverse variance) — prediction errors are weighted by precision at the level above. High-precision (confident) top-down predictions strongly constrain bottom-up processing
- Rate-distortion objective: `L_enc = E[reward] - β·I(X;Z)` — minimize mutual information while maximizing task performance
- Top-10% sparsity: only ~5-10% of latent dimensions active at any time

### 2. Working Memory (Baddeley Multi-Component + PFC Gating + Chunking)

**Purpose:** Bounded-capacity scratchpad with specialized sub-buffers, dually gated by attention and PFC.

```
                              PFC Gate (Rev J)
                          P(entry) = σ(conf_prior × rel - θ)
                                  │
Input → Relevance Scoring → ──────┴─────→ ┌──────────────────────┐
                                          │  Phonological Loop   │──→ Articulatory rehearsal (refresh)
                                          │  (verbal tokens, 7±2)│
                                          ├──────────────────────┤
                                          │  Visuospatial Sketch │──→ Position embeddings from spatial encoder
                                          │  (2D coords, 7±2)    │
                                          ├──────────────────────┤
                                          │  Episodic Buffer     │──→ Cross-modal bindings
                                          │  (content+position)  │
                                          └──────────────────────┘
                                                  │
                                          Chunking (Rev D)
                                          n-gram compression
                                                  │
                                          Eviction to episodic memory
```

- **3 sub-buffers** (Rev C): Phonological loop (verbal tokens with articulatory rehearsal loop), Visuospatial sketchpad (2D position embeddings from spatial encoder), Episodic buffer (cross-modal content+position bindings)
- **7±2 chunk slots** per buffer — Miller's 7±2 IS about chunks, not raw items; chunking (Rev D) determines how many raw items pack into each slot, the slot count stays 7±2
- **PFC gate** (Rev J): `P(update_WM) = sigmoid(conf_prior × relevance - threshold)` — WM admission uses the **preceding turn's metacognitive confidence**, breaking the circular dependency between WM contents (needed by metacog) and PFC gating (needed by WM). Mirroring Miller & Cohen's guided activation theory.
- **Chunking** (Rev D): n-gram (n=2,3) frequency detection compresses repeated patterns into single chunk slots — does NOT expand the 7±2 budget; each slot holds more information per slot
- Decay: τ = 15s per buffer (Baddeley's 2s rehearsal loop scaled up for LLM time constants)
- When full, oldest/least-relevant items are consolidated into episodic memory

### 3. Long-Term Memory Systems

#### 3a. Episodic Memory
- Stores sequences of (state, action, reward, context) tuples
- Indexed by **symbolic keys** (like HAMI's symbolic indexing) for fast retrieval
- Supports **temporal compression** — repeated patterns abstracted rather than stored redundantly
- Retrieval via content-addressable search (nearest neighbor in a learned embedding space)
- Connected to DiffMemory via **reentry** (Rev N): when DiffMemory retrieves a pattern, its `episode_ids` cross-index re-activates the original episodic traces that created it

#### 3b. Semantic Memory (Schemata)
- Graph-structured knowledge base of concepts and relations
- Each concept is a **schema** — a structured bundle of features with slot values
- New information integrated by:
  1. Find best-matching existing schema(s)
  2. Compute prediction error (mismatch between expectation and observation)
  3. If error is small → assimilate into existing schema (update slots)
  4. If error is large → create new schema or split existing one (accommodation)
- **Prototypicality scoring** (Rev F): retrieval weights schemata by how prototype-like they are — matching Tversky & Kahneman's representativeness heuristic

#### 3c. Procedural Memory
- Stores policies (state → action mappings) as reusable skills
- Learned via RL and consolidated from episodic experiences
- Supports **chunking** — sequences of actions that fire as a unit

#### 3d. Spatial Memory (Metric + Symbolic)
- **GridCellLayer** (Rev B): learned 2D embedding of spatial coordinates (hex-grid-modulated activation patterns)
- **PlaceCellField** (Rev B): Gaussian bump at encoded locations — retrieval via nearest-neighbor in 2D space
- **Path integration** (Rev B): `position += velocity × dt` with velocity from sensory input or recurrent dynamics
- Symbolic triple store: `(entity, relation, entity)` with 17 spatial relations, conflict detection, inverse inference
- `consolidate()` replays spatial trajectories through grid cells during offline phase

#### 3e. DiffMemory (Differentiable Memory with Hebbian + Selectionist Dynamics)
- 2-layer MemoryMLP (384→1536→384) with GELU + LayerNorm + residual
- **Dual learning signal:** gradient descent (TD-driven) + **Hebbian plasticity** (Rev A):
  - `Δw = lr·(pre·post - decay·w)` — correlation-based weight update
  - STDP asymmetry for sequences: `Δw = lr·(pre_t · post_{t+1})`
- **Surprise metric** (Titans-aligned): **combined** reconstruction error + gradient-norm (`||∇_θ ℓ||`) — measures how much a new pattern violates the model's expectations. Momentum tracks surprise across tokens: `m_t = β·m_{t-1} + (1-β)·S_t`
- **Retention gate** (MIRAS-aligned): patterns compete for survival via a retention score blending store-time surprise with recency: `retention_score = surprise_at_store × (1 − w·age_ratio)`. High-surprise patterns survive proportionally longer (adaptive forgetting). Re-encode prune uses surprise-boosted thresholds. Configurable via `retention_recency_weight` (0.0 = pure surprise, 1.0 = pure recency/LRU; default 0.3)
- **MIRAS design alignment:** MLP memory architecture, MSE/Huber attentional bias (selectable via `loss_fn`), surprise-scaled retention gate, AdamW optimizer + Hebbian dual signal
- **Selectionist competition** (Rev N):
   - **Developmental selection:** `N(0, σ²)` noise perturbations to weights during init and at start of each consolidation cycle (step 3b) → structural variability before Hebbian selection
  - **Experiential selection:** patterns compete for survival via surprise-weighted retention + surprise-gated storage
  - **Degeneracy:** ensemble of 3 small MemoryMLP instances — if one fails to reconstruct, alternatives take over
- **Reentry** (Rev N): cross-index with EpisodicMemory — retrieved patterns re-activate originating episodes
- Surprise-gated: only stores novel patterns (combined surprise above threshold)
- Bounded capacity (200 patterns) with surprise-weighted eviction + adaptive re-encode prune
- Complements EpisodicMemory: Episodic stores exact experiences, DiffMemory stores generalized patterns

### 4. Learning Engine

#### 4a. RL Core
- **TD(λ) learning** with eligibility traces for multi-timescale credit assignment (Schultz, Dayan & Montague 1997)
- Prospect-theoretic value function (Rev E):
  ```
  v(x) = x^α          for gains (x ≥ 0), α = 0.88
  v(x) = -λ·(-x)^β    for losses (x < 0), λ = 2.25, β = 0.88
  ```
  Reference point = `profile.avg_sentiment` if available, else 0.0
  Probability weighting: `w(p) = p^γ / (p^γ + (1-p)^γ)^{1/γ}` with γ = 0.65
  (α, λ and w(p) are from Tversky & Kahneman 1992; that paper estimates
  γ = 0.61 for gains and δ = 0.69 for losses — 0.65 is a rounded midpoint,
  not a published point estimate. See `docs/references.md`.)
- RPE signal broadcast to multiple subsystems: TDCore (eligibility traces), SFL (asymmetric social), encoder (efficient coding), ProceduralMemory (skill update), SelfEfficacy (mastery tracking)

#### 4b. Efficient Coding Objective
```
L_total = L_task + λ · Complexity(z)
```
Where `Complexity(z)` is measured as mutual information between input and latent code.

#### 4c. Social Feature Learning (SFL) — Prospect-Theoretic
- Social features `f ∈ {majority_opinion, expert_endorsement, popularity, ...}` encoded alongside non-social features
- **Asymmetric weighting** (Rev H): negative social signals (disapproval, disagreement) weighted λ = 2.25× more than positive (approval, agreement)
- Reference point: the current `Q(f)` estimate (the same target as the update
  below); `avg_sfl_q` is the profile-level aggregate kept for reporting
- Same RL mechanism learns associations between social features and reward:
  ```
  Q(f) ← Q(f) + α · w(p) · v(R - Q(f))
  ```
  where `w(p)` is probability weighting and `v()` is the Prospect-theoretic value function
- Over time, produces behavior that looks like fixed social heuristics but is actually learned, flexible, and loss-averse

#### 4d. Bayesian World Model Inference
- Maintains a structured, program-like world model (causal graph + transition dynamics + speaker model)
- Conjugate Gaussian priors over latent state variables enable efficient closed-form posterior updates
- Both experience and language treated as evidence
- Bayesian update: `P(model | experience, language) ∝ P(experience | model) · P(language | model) · P(model)`
- Provides outcome predictions `Q(o|π)` for active inference EFE computation (Rev M) via a learned amortized outcome predictor (small MLP: policy embedding → expected outcome distribution), avoiding expensive multi-step rollouts at decision time

#### 4e. Self-Efficacy Tracker (Rev I)
- 4-source efficacy tracking:
  - **Mastery:** running average of `reward > 0` rate (last 20 interactions)
  - **Vicarious:** social feature learning value (`sfl_q`) — learning from others' success
  - **Verbal persuasion:** linguistic sentiment from user (positive/negative ratio)
  - **Physiological:** engagement length proxy (longer → more aroused → lower perceived efficacy)
- Output: 4-dim efficacy vector + scalar `composite_efficacy = mean(sources)`
- Feeds into MetacognitiveController as 4 additional features (5→9)

#### 4f. Somatic Marker Module (Rev G)
- 3-layer MLP (16→8→1) learns "body state" representations from sentiment × engagement cross-product, recent RPE, interaction length, user profile features
- Training signal: `somatic_error = |action_outcome - somatic_prediction|`
- **Timing:** Updated online, immediately after outcome observation (follows RPE broadcast) — NOT during offline consolidation; the somatic prediction for the NEXT turn uses the updated state
- Stored in `UserProfile.somatic_state` as 8-dim vector
- ActionSelector hook: `ActionSelector._build_instruction()` reads `somatic_bias` from `UserProfile.somatic_state` to modulate responses (positive → "Trust your gut", negative → "Something feels off")

### 5. Metacognitive Controller

**The key differentiator from standard RL agents.** Now expanded with self-efficacy, PFC gating, and calibration.

Input features (9-dim):
- Confidence, uncertainty, SFL q-value, consecutive low-confidence count, **reward temporal inconsistency** (variance of recent reward over last 20 interactions — replaces "learning progress" to avoid redundancy with mastery efficacy, which captures mean direction)
- **Mastery efficacy, vicarious efficacy, verbal persuasion efficacy, physiological efficacy** (from Rev I, Bandura)
- Total: 5 original + 4 efficacy = 9 features

Outputs 5 canonical actions, learned via REINFORCE (mixing rate 10%→90% learned over 1000 interactions):
- `[EXPLORE]` — increase exploration noise (gated by efficacy × confidence)
- `[REPLAY]` — trigger offline consolidation
- `[ASK_FOR_HELP]` — request linguistic guidance
- `[STOP_AND_THINK]` — pause execution, enter model-based planning
- `[SWITCH_STRATEGY]` — change between model-free and model-based

New capabilities (Rev K):
- `metacognitive_accuracy = 1 - |confidence - actual_performance|` — tracks calibration over time
- **Feeling-of-knowing (FOK):** confidence at retrieval time vs. whether retrieval succeeded
- **Tip-of-tongue (TOT):** high confidence + failed retrieval → TOT state flagged

PFC gating (Rev J): `compute_gate(conf_prior, relevance) → [0,1]` — controls WM admission probability using prior-turn confidence; avoids circular dependency with WM contents

### 6. Language Interface (Text Generator — Not Reasoner)

**Role contract:** The LM generates styled text only. All reasoning (action selection, memory retrieval, world-model simulation, metacognition) happens in Python components. The LM never receives raw state signals — it receives a compressed instruction telling it *what to do* in 1-2 sentences, not *how to decide*.

- Encoder-decoder transformer for natural language generation
- Dual-backend (local model.generate() or remote API via requests)
- Driven by `instruction` parameter (1-2 sentence behavioral directive) instead of raw confidence/uncertainty/memory/state dumps
- Prompt budget per model tier: 0.5B=600 tokens, 1.5B=1200, 3B=2500 — system prompt is persona identity (~50%) + instruction (~5%) + compressed context (~20%) + web result (~5%) + safe margin (~20%)
- Language output *after* generation is treated as evidence for the Bayesian world model (`observe_from_text()`) — but this is a post-hoc observation, not a directive to the LM
- Enables **self-talk** via `generate_self_talk()` — a separate pathway that bypasses `build_prompt()`; self-talk is stored in working memory for subsequent turns but is filtered out of the LM prompt window (§7a). Generation is gated by the metacognitive controller (`should_self_talk()`), but the text feeds future LM context rather than directly entering current metacog features
- Self-talk and chat generation use the same model but different prompt strategies

### 7. Action Selection (Dual-System + Active Inference + Heuristics + Somatic Bias)

**Fast path (habitual, model-free):**
- Intent classification → pattern-matched response from learned Q-values
- **Somatic bias** (Rev G): graded sigmoid α = σ((0.5 - confidence) × 10) scales somatic modulation strength — more uncertainty → stronger "gut feel" before deliberation
- **Heuristic biases** (Rev F): anchoring (simulation starts from prior state), availability (recency-weighted episode sampling), representativeness (prototypicality scoring in semantic retrieval)

**Slow path (deliberate, model-based):**
- **Active inference** (Rev M): expected free energy for exploration:
  ```
  G(π) = -Σ Q(o|π)·log P(o) - Σ KL[Q(s|o,π) || Q(s|π)]
  ```
  Pragmatic term (prefer high-reward outcomes) + Epistemic term (prefer info-gaining actions)
- World model simulation + tree search → trajectory scoring → world model consult
- **Instruction generation** (`_build_instruction()`): translates component decisions into a 1-2 sentence behavioral directive for the LM. The LM never receives raw state — the instruction is the only signal about what to do:
  ```
  meta_action=EXPLORE + low_confidence + somatic_bias<0 →
    "Explore this topic with curiosity. You are uncertain so be humble."
  ```
- Instruction modifiers:
  - **Meta-action** → core directive (EXPLORE/ASK_FOR_HELP/STOP_AND_THINK/REPLAY/SWITCH_STRATEGY)
  - **Confidence** → "You are uncertain so be humble" (<0.4) or "Be confident" (>0.8)
  - **Trajectory score** → "Proceed with caution" when simulated outcomes are negative
  - **Somatic bias** → "Trust your gut" (positive) or "Something feels off" (negative)
  - **Time pressure** (>0.5) → biases fast/slow path selection thresholds and appends "Be concise" to instruction
  - **World model state** → compressed context line (100 chars max)
- Language generation receives only: instruction + compressed persona identity + minimal conversation context (3 recent turns, deduped) + optional web result (1 sentence) — see §7a Prompt Architecture
- All cognitive details (confidence values, world model state vectors, spatial relations, memory dumps, simulation scores) are consumed by the instruction generator and discarded — they never reach the LM

**Controller** decides which system based on metacognitive signals (uncertainty, confidence, time pressure)

### 7a. Prompt Architecture (What the LM Actually Sees)

The LM's system prompt is built in strict priority order, token-budget gated per model tier:

```
TIER 1 — Persona identity + user info (~50% of budget)
  Identity essence + top 5 behavioral rules + user name/state
  Compressed via persona.build_system_prompt(max_tokens=N)

TIER 2 — Instruction (~5% of budget)
  Single 1-2 sentence behavioral directive from _build_instruction()
  Replaces: old state dump of confidence/uncertainty/latent_loss/text_complexity/procedural_hints/schema_links

TIER 3 — Conversation context (~20% of budget)
  3 most recent turns only (reversed, deduped, trimmed to 200 chars each)
  Replaces: full working memory dump (which included self-talk injections)

TIER 4 — Web result (~5% of budget)
  Trimmed to 1 sentence if available
  Replaces: raw search result blob

Remaining ~20%: safe margin (never filled)
```

**What the LM never sees:**
- Raw confidence/uncertainty scalars
- World model state vectors or uncertainty about entities
- Spatial relation dumps (grid cell activations, triple store conflicts)
- Working memory full turn history (replaced by 3-turn compressed context)
- Procedural memory hints, schema links, keyword match counts (broken signals removed in wiring audit)
- Self-talk text (no longer injected into working memory)
- Metacognitive action verbatim paragraphs (replaced by 1-sentence instruction)
- Philosophy paragraphs, inquiry spiral full text (compressed to 1-liner in persona)

---

## Learning & Consolidation Cycle

```
ONLINE PHASE (real-time interaction):

  Input → Predictive Coding → PFC-gated WM → Metacog (efficacy + calibration)
    → Fast/slow selection (somatic bias + EFE) → Act → Prospect-theoretic reward → RPE broadcast

  RPE = v(R) + γ·V(s') - V(s)    [v(R) is Prospect-theoretic with λ=2.25]
  RPE broadcast → SFL (asymmetric), TDCore (eligibility traces), Encoder (efficient coding),
                   ProceduralMemory (skill update), SelfEfficacy (mastery tracking)

  Somatic marker update: somatic_error = |outcome - prediction|

OFFLINE PHASE (consolidation, "sleep"):

  1. Prioritized replay — sample episodes weighted by |RPE|, interleaved with old consolidated schemata (CLS: new + old interleaving prevents catastrophic forgetting)
  2. TD feature extraction — learn value/advantage from replay data
  3a. Abstract repeated patterns → schemata (semantic memory)
  3b. Developmental noise: N(0, σ²) perturbations to MemoryMLP weights → creates structural variation
  3c. DiffMemory update (selectively strengthens useful variations from step 3b):
        - Gradient descent on MemoryMLP (reconstruction error)
        - Hebbian plasticity: Δw = lr·(pre·post - decay·w)
        - STDP asymmetry for sequence-sensitive weights
   4. Selectionist pruning:
        - Surprise-weighted retention scoring (retention_score = surprise_at_store × (1 − w·age_ratio))
        - Degenerate ensemble fallback (if primary MLP fails)
  5. Reentry: DiffMemory patterns → re-activate originating episodic traces
  6. Bayesian world model update (posterior from consolidated experiences)
  7. Procedural policy update (offline RL from episodic experiences)
    8. Re-encode prune — drop DiffMemory patterns when all ensemble members fail to reconstruct them (surprise-boosted thresholds: patterns stored with higher surprise get proportionally more retention slack)

  Self-play (background, metacog-gated):
    - Spaced repetition scheduling (1min → 5min → ... → 12hr per topic)
    - 4 strategies: schema-driven, world-model-driven, procedural, creative
    - Retrieval difficulty graded: easy at early intervals, hard at later intervals
```

---

## Key Novel Properties

1. **Loss-averse learning** — negative feedback drives 2.25× more learning than positive. The agent avoids repeating mistakes more aggressively than it seeks rewards, matching the asymmetry of human decision-making (Kahneman & Tversky).

2. **Body-state-guided intuition** — somatic markers bias fast-path decisions before deliberation. The agent develops "gut feelings" from interaction history, matching Damasio's finding that emotion is essential for rational decision-making.

3. **Self-efficacy calibrated exploration** — the agent knows its own competence from 4 sources (mastery, vicarious learning, verbal persuasion, physiological state). Exploration is gated by efficacy × confidence, not random noise (Bandura).

4. **Cognitive biases as adaptations** — anchoring, availability, and representativeness emerge from bounded-resource approximations, not hardcoded bugs. The agent uses heuristics because they work efficiently, just like humans (Tversky & Kahneman).

5. **Predictive coding perception** — perception is not passive intake but active inference. The agent sees what it expects, and only surprises (prediction errors) drive perceptual updates. Top-down predictions shape bottom-up processing at every level (Friston).

6. **Multi-component working memory** — phonological loop, visuospatial sketchpad, and episodic buffer operate in parallel with independent 7±2 capacities. Information enters WM through a dual gate: relevance attention + PFC confidence gate (Baddeley, Miller & Cohen).

7. **Selectionist memory dynamics** — DiffMemory patterns compete for survival through variation (developmental noise), selection (surprise-weighted retention scoring), and reentry (bidirectional cross-index with episodic memory). This darwinian dynamics produces graceful degradation: when one pattern fails, degenerate alternatives take over (Edelman).

8. **Curiosity-driven exploration** — the agent doesn't explore randomly but chooses actions that maximize expected information gain (epistemic value). This produces human-like curiosity: exploration when uncertainty is high AND learning is expected (Friston active inference).

9. **Spaced retrieval practice** — self-play uses increasing-interval scheduling with graded difficulty. The agent consolidates knowledge like an optimal human study plan: easy factual queries early, hard synthesis queries later (Karpicke).

10. **Individual differences emerge from latent state representations** — two copies of the same architecture can develop different "personalities" based on how they partition experience into latent states, explaining the variability seen in human learning.

11. **Catastrophic forgetting resistance** — the multi-memory system + offline consolidation + efficient coding + Hebbian plasticity + selectionist pruning means the model can learn continually without overwriting previous knowledge.

12. **Metacognitive calibration** — the agent knows when it knows, when it doesn't, and when it almost knows (tip-of-tongue). Calibrated confidence tracks actual performance, enabling appropriate help-seeking and strategy-switching (Flavell).

---

## Implementation

The full implementation lives at `src/project_adam/` — 22 components across 35 source files, 720 tests (incl. 57 architecture compliance tests, 15 behavioral conformance tests, 15 alignment-gap tests and 1 forgetting test).

```
 1. SensoryEncoders: Stacked β-VAE (predictive coding hierarchy), precision-weighted prediction
 2. WorkingMemory: 3-buffer Baddeley WM (phonological + visuospatial + episodic), 7±2, PFC-gated
 3. EpisodicMemory: SQLite-backed (s,a,r,c) tuples, symbolic index, reentry cross-index with DiffMemory
 4. SemanticMemory: Schema graph with prediction-error gated assimilation/accommodation + prototypicality
 5. ProceduralMemory: Skill + ChunkedSkill classes with RPE-driven Q-learning
 6. SpatialMemory: GridCellLayer + PlaceCellField + path integration + 17-relation triple store
 7. DiffMemory (+Hebbian): 2-layer MemoryMLP, Hebbian plasticity + gradient descent, selectionist ensemble
 8. RLCore: TD(λ) + ActorNetwork, eligibility traces, Prospect-theoretic v(R) with λ=2.25
 9. SFL: 7 social features, asymmetric weighting (λ=2.25 on negative signals), reference-dependent
10. BayesianWorldModel: Conjugate Gaussian priors, causal graph, speaker model, EFE interface
11. WebSearch: DDGS general + Wikipedia knowledge, independent caches
12. MetacognitiveController (+SelfEfficacy): 9→32→16→5 MLP, REINFORCE, FOK/TOT calibration, 4-source efficacy
13. LanguageInterface: Dual-backend (local/API), persona builder, behavioral rules
14. ActionSelector: Dual-system — somatic-biased fast path + EFE-driven slow path + 3 heuristics
15. OfflineConsolidator: 8-step cycle (replay → TD features → abstraction+noise+Hebbian → selectionist pruning → reentry → Bayesian WM → procedural → re-encode)
16. SelfPlayLearner: Spaced repetition scheduling (1min→12hr intervals), 4 strategies, metacog-gated
17. SomaticMarker: 3-layer MLP (16→8→1), body-state bias, stored in UserProfile, persona hooks
18. PersonaManager: List, load, switch, generate personas
19. Persona: Markdown-based identity overlay, somatic/efficacy-informed behavioral rules
20. MCP Server: 17 tools for external AI integration (incl. vision/audio processing stubs)
21. UserProfileManager: Per-user state, LoRA adapters, rule weights, somatic_state vector
22. AgentOrchestrator: CognitiveAgent coordinating all 21 subsystems + self-play daemon + LoRA training
```

Backend: PyTorch on consumer GPU (4GB+ VRAM minimum, 8GB+ recommended) or remote API fallback.

---

## References

Every citation above was checked against the publisher record and, where the
text was obtainable, the paper itself. The full bibliography, the exact claim
each paper supports, and the corrections applied to earlier drafts live in
[`docs/references.md`](docs/references.md).

---

## Known Deviations From This Document

Maintained deliberately: this is the list a reader should use to tell what is
faithful from what is nominal.

**Closed after the alignment audit (2026-12-07):**

1. ~~Grid cells are analytic, not learned.~~ `GridCellLayer` is now an
   `nn.Module` with learnable log-scales, phases and a position readout trained
   during `SpatialMemory.consolidate()`.
2. ~~Precision weighting is a scalar.~~ The encoder has a heteroscedastic
   decoder head; reconstruction error is per-dimension Gaussian NLL, and the
   Level-1 prediction error is weighted per dimension by the top-down precision.
3. ~~Rate-distortion is a proxy.~~ `estimate_mutual_information()` returns the
   KL bound `E[KL(q(z|x)||p(z))]`; the objective is
   `L_recon + β·I_bound + λ|z| + L_task`.
4. ~~Vision/audio have no sensor pipeline.~~ `perception.py` converts images
   (64×32 grayscale → 2048) and PCM WAV (32 frames × 32 bands → 1024); the MCP
   vision/audio tools accept a path as well as pre-extracted features.
5. ~~Individual differences (property 10) have no mechanism.~~ Each user gets a
   deterministic latent partition (`partition.py`): a per-dimension gain plus a
   shift of the schema-assimilation threshold, derived from a SHA-256 of the
   user name.

**Still open:**

6. **Emergent behaviour is measured, not proven.** `scripts/behavioral_eval.py`
   reports the mechanism-level numbers (loss-aversion ratio, gate monotonicity,
   calibration, partition divergence, CLS mixing). There is no human study, no
   benchmark score, and no claim of human-likeness.
7. **Catastrophic-forgetting resistance (property 11)** is implemented (CLS
   interleaving) and measured: `scripts/forgetting_eval.py` teaches 8 facts,
   consolidates, teaches 8 more, consolidates, and both sets remain retrievable
   (8/8 top-1 before and after). Scope: knowledge stores; the LoRA adapter is
   protected separately by the held-out eval gate.
8. **Reward is a proxy.** `_learn_from_turn` scores the reply's outcome
   (relevance, echo, repetition, informativeness) and blends it with an
   engagement prior; explicit feedback is a delayed reward. It is not a human
   label and should not be described as ground truth.
9. **EFE uses the paper's sign.** `world_model.efe` computes
   `expected_cost − information_gain` (`-pragmatic - KL`), matching Friston et
   al. (2015); the earlier spec/code added KL, which rewarded uncertainty.
