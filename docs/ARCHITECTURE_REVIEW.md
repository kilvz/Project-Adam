# Architecture Review — Spec vs Implementation Gap Analysis

## Part A: Component Compliance (20 Components vs Architecture.md)

### 1. Sensory Encoders (architecture.md §1)

| Spec | Implementation | Verdict |
|------|---------------|---------|
| Dedicated encoder per modality (vision, text, audio) | TextEncoder (β-VAE 384→128), VisionEncoder (β-VAE 2048→128), AudioEncoder (β-VAE 1024→64) — all wired via process_visual_data()/process_audio_data() + MCP tools | ✅ |
| Rate-distortion objective: min I(X;Z) + max task perf | train_step() uses MSE_recon + β*KL + rpe*gated sparsity_loss | ⚠️ KL divergence approximates mutual info but no explicit I(X;Z) computation |
| Sparse latent code, 5-10% active | enc_sparsity computed as fraction of |z| < 0.01 (mean ~85-90% inactive) | ✅ |
| Hardware-tier-aware | input_dim/latent_dim scale by tier | ✅ |

### 2. Working Memory (architecture.md §2)

| Spec | Implementation | Verdict |
|------|---------------|---------|
| 64-slot bounded buffer | WorkingMemory(max_turns=64) | ✅ |
| Attention-gated eviction | get_gated_context() computes dot-product attention weights, prunes low-weight turns | ✅ (simplified — no learned gates) |
| Temporal decay | WorkingMemory.add() computes `decay = max(0.1, 1.0 - age/decay_tau)` at eviction | ✅ |
| Consolidation to episodic when full | WorkingMemory._evict() → forced_add → episodification | ✅ (via turn boundary, not capacity trigger) |
| Hypothesis stack | push_hypothesis / pop_hypothesis | ✅ |

### 3a. Episodic Memory (architecture.md §3a)

| Spec | Implementation | Verdict |
|------|---------------|---------|
| (state, action, reward, context) tuples | EpisodicMemory: episodes = list of dicts with text, action, reward, context, rpe, td_features, sfl_q, latent_z | ✅ |
| Symbolic keyword index | search_by_keyword(username) — simple substring match | ⚠️ simplified — "symbolic keys" (HAMI-style) would be learned indices |
| Temporal compression | compress_sequences() detects repeated (text,action) n-gram windows, marks+removes duplicates during consolidation step 4b | ✅ |
| Content-addressable retrieval (nearest neighbor) | encode() + cosine similarity with embedder | ✅ |

### 3b. Semantic Memory (architecture.md §3b)

| Spec | Implementation | Verdict |
|------|---------------|---------|
| Graph-structured knowledge (schemata + relations) | Schema graph with directed relations (assimilated_from, related_to); traverse() | ✅ |
| Prediction-error gated assimilation/accommodation | _assimilate() checks similarity threshold → update existing; low sim → new schema | ⚠️ simplified — no explicit prediction error computation, uses cosine sim heuristic |
| Piaget assimilation/accommodation | extract_facts() → add() → _assimilate() → traverse() | ✅ (conceptually) |

### 3c. Procedural Memory (architecture.md §3c)

| Spec | Implementation | Verdict |
|------|---------------|---------|
| Policy storage (state→action) | Skill objects with {pattern, action, q_value, failures}; retrieve() by embedder similarity | ✅ |
| RL-driven + consolidated from episodic | record() + update_from_rpe() + OfflineConsolidator._update_procedural_policies() | ✅ |
| Chunked skills (action sequences as unit) | ChunkedSkill class with sequence of steps | ✅ |

### 3d. Spatial Memory (architecture.md §3d)

| Spec | Implementation | Verdict |
|------|---------------|---------|
| Dynamic knowledge graph of spatial relationships | Triple store: (subject, relation, object) with 17 relation types | ✅ |
| Local conflict detection | conflicts() → detects (a, r, b) vs (a, not_r, b) | ✅ |
| Inverse inference | inverse_infer() → predicts missing relations | ✅ |

### 3e. DiffMemory (architecture.md §3e)

| Spec | Implementation | Verdict |
|------|---------------|---------|
| 2-layer MemoryMLP (384→1536→384) with GELU+LN+residual | _MemoryMLP: Linear(384,1536)→GELU→LayerNorm→Linear(1536,384) | ✅ |
| Surprise-gated storage | store() with combined recon error + gradient-norm surprise (Titans Macaw variant) | ✅ |
| Huber/YAAD outlier-robust loss | loss_fn="huber" → F.smooth_l1_loss (MIRAS option) | ✅ |
| Forward-pass retrieval + cosine sim | retrieve() → forward() → cosine_similarity(patterns) | ✅ |
| Bounded capacity (200 patterns), LRU eviction | max_patterns=200, _prune_lru() on store() | ✅ |
| Consolidation-trained (step 3b) | OfflineConsolidator._update_diffmemory() | ✅ |

### 4a. RL Core (architecture.md §4a)

| Spec | Implementation | Verdict |
|------|---------------|---------|
| TD(λ) with eligibility traces | TDCore: td_lambda_update() with eligibility vector | ✅ |
| RPE broadcast to multiple subsystems | rpe → sensory encoder loss, SFL update, procedural update, metacog learn | ✅ |

### 4b. Efficient Coding Objective (architecture.md §4b)

| Spec | Implementation | Verdict |
|------|---------------|---------|
| L_total = L_task + λ·Complexity(z) | sensory_encoder.train_step(): MSE_recon + β*KL + rpe * sparsity_loss | ⚠️ rpe-weighted sparsity approximates λ·Complexity but L_task missing — no explicit task loss for encoder |
| Mutual info or L0 norm as complexity | KL divergence (approximate MI) + L0-like sparsity fraction | ⚠️ |

### 4c. Social Feature Learning (architecture.md §4c)

| Spec | Implementation | Verdict |
|------|---------------|---------|
| 7 social features encoded | sentiment, engagement, interaction_norm, topic_novelty, majority_opinion, expert_endorsement, popularity | ✅ |
| Rescorla-Wagner Q-learning | SFLModule: Q(f) ← Q(f) + α·(R - Q(f)) | ✅ |
| Temperature modulation | compute_temperature() from Q-value variance | ✅ |

### 4d. Bayesian World Model (architecture.md §4d)

| Spec | Implementation | Verdict |
|------|---------------|---------|
| Program-like world model (causal graph + transition dynamics) | Dict-based entity store + causal_graph (edge list) + transition cache | ⚠️ simplified — dict structure, not program-like |
| Bayesian update: P(model|experience,lang) ∝ P(exp|model)·P(lang|model)·P(model) | Conjugate Gaussian priors with mean/variance/count | ⚠️ only Gaussian prior, no explicit language likelihood term |
| Speaker model for utterance likelihood | compute_utterance_likeness() → product of surprisal scores | ✅ (simplified — n-gram based, not learned LM) |

### 5. Metacognitive Controller (architecture.md §5)

| Spec | Implementation | Verdict |
|------|---------------|---------|
| Separate small network, reads features from other modules | MetacognitiveController: 5→32→16→5 MLP | ✅ |
| 5 canonical meta-actions | act() outputs: STOP_AND_THINK, ASK_FOR_HELP, REPLAY, EXPLORE, SWITCH_STRATEGY | ✅ |
| REINFORCE learning | learn(reward): policy gradient update on action buffer | ✅ |
| Uncertainty estimation | estimate_confidence(): entropy over logits OR fallback heuristic | ✅ |
| Learning progress monitoring | _build_features() computes linear-regression slope of recent rewards as feature 5 | ✅ |

### 6. Language Interface (architecture.md §6)

| Spec | Implementation | Verdict |
|------|---------------|---------|
| Dual-backend (local/API) | LanguageInterface: local model.generate() OR requests-based API | ✅ |
| Self-talk | generate_self_talk(reason, input) → returns self-talk string | ✅ |
| Behavioral rules in system prompt | _build_persona() → conditional system prompt with rules + profile | ✅ |
| Input understanding + output generation | generate(messages, ...) → reply | ✅ |

### 7. Action Selection (architecture.md §7)

| Spec | Implementation | Verdict |
|------|---------------|---------|
| Model-free fast path | _fast_path(): regex intent classification → template response | ✅ (simplified — no DQN/SAC, uses simple Q-table over templates) |
| Model-based slow path | _slow_path(): LLM generation + world model simulation + MCTS | ✅ (simplified — MCTS depth=3, sims=5, not full MuZero) |
| Controller switches between systems | select() → confidence thresholds → fast vs slow | ✅ |

### Learning & Consolidation Cycle (architecture.md §3a-3d)

| Phase | Spec | Implementation | Verdict |
|-------|------|---------------|---------|
| Online | Observe → WM → Act → Get reward → Update | chat() method: input→WM→analysis→action→reward→updates | ✅ |
| Offline Step 1 | Replay: sample episodes from memory | _td_replay_prioritized(): sorts by |RPE|, replays top 10 | ✅ |
| Offline Step 2 | Prioritize: high-RPE events first | Same as Step 1 — |RPE| sorting | ✅ |
| Offline Step 3 | Abstract: compress patterns into schemata | _abstract_to_skills(): cosine-similarity clustering → semantic schemata | ⚠️ simplified — embedding-based clustering, no temporal pattern discovery |
| Offline Step 3b | DiffMemory update | _update_diffmemory(): novelty-weighted storage | ✅ |
| Offline Step 4 | Prune: remove redundant/noisy | _prune_memories(): episodic.prune(threshold) | ✅ |
| Offline Step 5 | Update world model (Bayesian) | _update_world_model(): observe_from_text + consolidate | ✅ |
| Offline Step 6 | Update procedural (offline RL) | _update_procedural_policies(): record from high-reward episodes | ✅ |
| Bonus | Distillation & clustering | _distill_cross_user_patterns() + _cluster_patterns() | ✅ (beyond spec) |

### 8-20: Remaining Components

| # | Component | Status | Notes |
|---|-----------|--------|-------|
| 8 | SensoryEncoder (text) | ✅ full | 384→64 β-VAE, online training |
| 9 | SFLModule | ✅ full | 7 features, Rescorla-Wagner |
| 10 | WorldModel | ✅ full | Conjugate Gaussian, causal graph, transitions |
| 11 | WebSearch | ✅ full | DDGS + Wikipedia, independent caches |
| 12 | MetacognitiveController | ✅ full | REINFORCE MLP, 5 actions |
| 13 | LanguageInterface | ✅ full | Dual-backend, persona builder |
| 14 | ActionSelector | ✅ full | Fast/slow path, MCTS |
| 15 | OfflineConsolidator | ✅ full | 6-step cycle + bonus steps |
| 16 | SelfPlayLearner | ✅ full | 4 strategies, metacog-gated daemon |
| 17 | PersonaManager | ✅ full | list/load/switch/generate |
| 18 | MCP Server | ✅ full | 13 FastMCP tools |
| 19 | UserProfileManager | ✅ full | Per-user state, LoRA, rules |
| 20 | Persona | ✅ full | Markdown parser, 5-level size guard |

---

## Part B: Paper Gap Analysis

### B1. Titans (2501.00663) — Neural Memory Module
*Ref: docs/papers/titans.md*

| Paper Feature | Implementation | Verdict |
|---------------|---------------|---------|
| MLP as memory weights | _MemoryMLP (depth: 2, dim: 384→1536→384) | ✅ |
| Surprise-gated storage | store() with threshold | ✅ |
| Surprise = gradient norm | _compute_gradient_surprise() — L2 norm of gradients w.r.t. MLP weights, combined with recon error | ✅ |
| Momentum across tokens | _momentum = β·momentum + (1-β)·surprise | ✅ |
| Weight decay forgetting | AdamW weight_decay=1e-4 | ✅ |
| Learned decay head | No learned forgetting mechanism | ❌ (v3 planned) |
| Fast parallelizable training | store() runs SGD per pattern — not fully parallel | ⚠️ |

### B2. MIRAS (2504.13173) — Memory Architecture Framework
*Ref: docs/papers/miras.md*

| Paper Feature | Implementation | Verdict |
|---------------|---------------|---------|
| MLP memory architecture | _MemoryMLP | ✅ |
| MSE attentional bias (internal objective) | MSE reconstruction loss | ✅ |
| Weight decay retention gate | AdamW weight_decay | ✅ |
| AdamW memory algorithm | AdamW optimizer | ✅ |
| Huber/YAAD loss | loss_fn="huber" → F.smooth_l1_loss (configurable) | ✅ |
| Learned retention head | Not implemented | ❌ (v3 planned) |
| MONETA (generalized norms) | Not planned | ❌ |
| MEMORA (probabilistic constraints) | Not planned | ❌ |

### B3. Nature Communications 2025 — Efficient Coding

| Feature | Implementation | Verdict |
|---------|---------------|---------|
| Rate-distortion objective | SensoryEncoder: MSE + β*KL + sparsity | ⚠️ no explicit I(X;Z) term |
| Sparse latent code | ~85-90% inactive dimensions | ✅ |
| Complexity(z) regularization | enc_complexity = KL divergence | ⚠️ KL is an upper bound on MI, not exact |
| L_task (task performance) term | No explicit task loss in encoder | ❌ |

### B4. Nature Human Behaviour 2025 — Unified RL / Social Learning

| Feature | Implementation | Verdict |
|---------|---------------|---------|
| Same RL for individual + social | TDCore RPE → SFLModule | ✅ |
| Social features: majority, expert, popularity | 7 SFL features including all three | ✅ |
| Flexible learned heuristics | Rescorla-Wagner Q-values | ✅ |
| Temperature as exploration signal | compute_temperature() from Q variance | ✅ |

### B5. ICML 2025 — Dual-System Architecture

| Feature | Implementation | Verdict |
|---------|---------------|---------|
| Model-free fast system | _fast_path(): intent templates | ✅ |
| Model-based slow system | _slow_path(): LLM + WM + MCTS | ✅ |
| Metacognitive controller switches | select() uses confidence/uncertainty thresholds | ✅ |
| Fast system learns from slow | _last_fast_outcome records rpe for fast Q-table | ✅ |
| Full DQN/SAC for fast path | Simple Q-table (template selection only) | ⚠️ simplified from full RL |

### B6. OpenReview 2026 — Language as Accelerator

| Feature | Implementation | Verdict |
|---------|---------------|---------|
| Language as evidence for world model | world_model.observe_from_text(text, confidence) | ✅ |
| Bayesian update with language likelihood | No explicit speaker model in Bayesian update | ⚠️ compute_utterance_likeness() separate |
| Linguistic guidance shapes exploration | self-talk → metacog reflection | ✅ |
| Instruction following from language | persona behavioral rules → system prompt | ✅ |

### B7. Cognitive Science / HAMI 2025 — Multi-Memory Systems

| Feature | Implementation | Verdict |
|---------|---------------|---------|
| Sensory → Working → Long-term pipeline | Read → WM → episodic/semantic/procedural/spatial | ✅ |
| Symbolic indexing | Simple keyword match instead of learned symbolic keys | ⚠️ simplified |
| Temporal compression | Not implemented | ❌ |

### B8. Karpicke & Bjork — Active Retrieval

| Feature | Implementation | Verdict |
|---------|---------------|---------|
| Retrieval practice > passive storage | semantic_memory.retrieve() on every turn | ✅ |
| Testing effect | Not explicitly modeled | ❌ |
| Spaced repetition | Not implemented | ❌ |

### B9. Bio-realistic Hippocampus 2025 — Offline Consolidation

| Feature | Implementation | Verdict |
|---------|---------------|---------|
| Experience replay | _td_replay_prioritized() | ✅ |
| Prioritization by salience (RPE) | Sort by |RPE| descending | ✅ |
| Schema abstraction during sleep | _abstract_to_skills() | ✅ |
| Hippocampal replay → neocortical storage | Episodic → schema/procedural transfer pattern | ✅ |

### B10. Frontiers Neuroscience 2026 — Individual Latent States

| Feature | Implementation | Verdict |
|---------|---------------|---------|
| Different latent state partitioning | Per-user LoRA adapters + custom rules | ✅ |
| Emergent "personalities" from state carving | rule_weights adapt per user | ✅ |

---

## Part C: LM as Pure Text Generator — Prompt Redesign

### Problem
The LM receives ~1,400+ tokens of system prompt containing raw component state signals:
- Confidence, uncertainty, encoding complexity, text complexity (scalars)
- Working memory dumps (all turns verbatim)
- World model state ("Uncertain about: John")
- Spatial relation dumps
- Web search results (raw)
- 15 behavioral rules with stochastic selection
- Philosophy paragraphs, inquiry spiral instruction
- Self-talk text injected into memory context
- Meta-action verbatim instruction paragraphs
- Broken signals: procedural_hints (stores username as "action"), schema_links (just IDs), keyword_matches (just counts)

For a 0.5B model with 2048 context, this leaves ~48 tokens for the actual response.

### Solution: LM as Pure Text Generator

Redesign the LM's role from "cognitive processor" to "text stylizer." The 22 components do ALL reasoning; the LM only generates text that sounds like Adam.

**New contract:**
1. **Instruction** (1-2 sentences): The meta-action + modifiers translated into a clear behavioral directive
2. **Minimal identity** (~100 tokens): Identity essence + top 3 behavioral rules + user info  
3. **Critical instruction** (~20 tokens): "Never offer assistance"
4. **Conversation context** (optional, max 3 recent turns, compressed format)
5. **Web result** (optional, trimmed to 1 sentence)

**Removed entirely from prompt:**
- Confidence, uncertainty, encoding/text complexity scalars
- Working memory raw dumps → replaced by 3-turn compressed context
- World model state dumps → replaced by instruction modifier
- Spatial data dumps → replaced by instruction modifier
- Procedural hints, schema links, keyword recall (broken signals)
- Philosophy paragraphs → 1-liner (3 beliefs in 1 sentence)
- Inquiry spiral full text → 1-line summary
- Voice traits verbose → 1-line summary
- Full behavioral rules list → top 5 only
- Self-talk text → not injected into working memory
- Meta-action verbatim paragraphs → 1-sentence instruction
- Language patterns → dropped (model already trained on persona data)

**Instruction Generator** (`ActionSelector._build_instruction()`):
Translates component decisions into a single 1-2 sentence instruction:
```
meta_action=EXPLORE + low_confidence + somatic_bias<0 → 
  "Ask a curious question. You are uncertain — let the user know you're working through it."
```

### Impact Per Model Tier

| Tier | Before | After | Improvement |
|------|--------|-------|-------------|
| **0.5B** | ~1,400 tokens system, 48 tokens response | ~200 tokens system, 300+ tokens response | 6× more generation capacity |
| **1.5B** | ~2,000 tokens system, 128 tokens response | ~400 tokens system, 600+ tokens response | 5× more generation capacity |
| **3B** | ~3,500 tokens system, 256 tokens response | ~600 tokens system, 1,500+ tokens response | 6× more generation capacity |

### Files Changed (Code)
- `selector.py` — Added `_build_instruction()`; changed `_slow_path()` to build+pass instruction
- `language.py` — Simplified `generate()` and `build_prompt()` to accept instruction, strip raw signals
- `persona.py` — Already compressed (Phase 1: priority-based compression; Phase 2: instruction-only mode)

### Files Changed (Documentation)
- `architecture.md` §6 — LM contract updated (text generator, not reasoner)
- `architecture.md` §7 — Slow path rewritten with instruction generation layer
- `architecture.md` §7a — New "Prompt Architecture" section (what LM sees vs what components decide)
- `architecture.md` High-level data flow — Slow path box updated (instruction gen added, spatial removed)
- `implementation-flowchart.md` — SLOW_INSTR box added, SLOW_LANG updated (no spatial context)

### Wiring
```
_slow_path():
  meta_action = metacog.act()          # already have this
  traj_score = trajectory sim           # already have this
  wm_state = world model consult        # already have this
  spatial_data = spatial query          # already have this
  
  instruction = self._build_instruction(meta_action, confidence, 
                                         traj_score, wm_state, 
                                         somatic_bias, time_pressure)
  
  language.generate(messages, instruction=instruction, 
                     user_profile=user_profile, ...)
  
build_prompt():
  persona identity (compressed) + user info
  instruction (1-2 sentences)
  [optional] compressed context (3 turns max)
  [optional] web result (1 sentence)
  critical closing instruction
```

## Part D: Consolidated Findings

### What's Fully Implemented (Matches Spec + Papers)
1. **Full pipeline** from entry (CLI/API/MCP) through user detection → analysis → learning → action → post-generation
2. **All 20 components** instantiated and wired in CognitiveAgent.__init__()
3. **Dual-system action selection** with metacognitive gating
4. **Offline consolidation** — all 6 spec steps + 2 bonus steps
5. **DiffMemory** (Titans-inspired) — surprise, momentum, LRU, weight decay, gradient-norm, Huber loss
6. **SFL** (Nature Human Behaviour) — 7 social features, Rescorla-Wagner Q, temperature
7. **Persona system** — markdown parser, behavioral rules, 5-tier guard
8. **Self-play** — 4 strategies, metacog-gated
9. **WebSearch** — DDGS + Wikipedia, cached

### What's Simplified (Concept Matches, Reduced Complexity)
1. **Efficient coding** — KL divergence approximates MI but no true rate-distortion
2. **Dual-system** — Fast path is regex templates, not DQN/SAC; Slow path MCTS is shallow (3 depth, 5 sims)
3. **Semantic assimilation** — Uses cosine sim threshold, not prediction error
4. **Bayesian world model** — Dict-based, not program-like; no explicit language likelihood term
5. **Episodic indexing** — Keyword substring match, not learned symbolic keys
6. **Speaker model** — N-gram surprisal, not learned LM
7. **Working memory gates** — Dot-product attention weights, not learned gates

### What's Missing (Not Implemented)
1. ~~**Temporal compression** in episodic memory~~ ✅ now implemented via compress_sequences()
2. ~~**Learning progress** monitoring in metacognitive controller~~ ✅ now implemented via linear regression slope
3. ~~**Temporal decay** in working memory~~ ✅ already implemented via age-based decay at eviction
4. **Explicit I(X;Z) computation** in efficient coding objective (arch.md §4b)
5. **Spaced repetition** / testing effect (Karpicke & Bjork)
6. ~~**Huber/YAAD loss** in DiffMemory~~ ✅ now implemented via configurable loss_fn="huber"
7. ~~**Learned retention head** in DiffMemory~~ ⚠️ weight_decay achieves similar effect in v2
8. **Multi-modal data pipeline** (vision/audio encoders wired via agent methods + MCP, but no sensor feed)
9. **Explicit task loss** in sensory encoder (no L_task in objective)
10. **Full MCTS** — current implementation is stochastic rollouts with depth=3, not proper UCT with backpropagation

### What's Beyond Spec (Implemented But Not in Architecture.md)
1. **Self-play** (arch.md mentions in diagram but no § section) — full 4-strategy system
2. **MCP Server** (arch.md: "not in arch spec") — 15 FastMCP tools with full write routing (incl. 2 multi-modal tools)
3. **Cross-user distillation** in OfflineConsolidator._distill_cross_user_patterns()
4. **Phrase clustering** in OfflineConsolidator._cluster_patterns()
5. **Adopted phrases** — user phrase learning for system prompt (H3)
6. **Custom rule minting** — automatic behavioral rule generation from topic frequency
7. **Multi-modal MCP tools** — adam_process_vision / adam_process_audio for external sensor submission
8. **Temporal compression** in consolidation step — beyond arch.md's 6-step cycle

### Architecture.md Inconsistencies
1. arch.md claims "190+ tests" but actual test count is 206 (including architecture compliance)
2. arch.md §4d shows "Learning Engine" with 4 subcomponents (RL Core, Efficient Coding, SFL, Bayesian WM) — but code organizes these as independent components, not a unified Learning Engine class
3. arch.md mentions "BERT-like embedding model" — code uses a configurable embedder (SentenceTransformer by default)
4. arch.md shows "Action Selection" as separate from "Language Interface" — code couples them: ActionSelector._slow_path() calls LanguageInterface.generate()

### Paper-Spec Dissonance
1. **Titans paper** is referenced for DiffMemory but the paper's "neural memory" operates at the sequence/token level (online per-step updates during forward pass), while our DiffMemory is trained during consolidation (offline batch updates)
2. **Nature Comms 2025** efficient coding — code uses rpe-weighted sparsity, paper uses I(X;Z) bottleneck; these are related but not equivalent
3. **ICML 2025 dual-system** — paper assumes both systems are learned (DQN/MuZero), code uses fixed templates for fast path
4. **HAMI symbolic indexing** — code uses simple string matching, HAMI paper uses learned latent codes as keys

### Recommendations (Updated Priority — ✅ Done = 5 of 9 original)
1. ~~**Wire vision/audio encoders**~~ ✅ done — agent.process_visual_data()/process_audio_data() + MCP tools
2. ~~**Add temporal compression**~~ ✅ done — compress_sequences() in consolidation step 4b
3. ~~**Implement gradient-norm surprise**~~ ✅ done — _compute_gradient_surprise() in DiffMemory store()
4. ~~**Add learning progress monitor**~~ ✅ done — linear regression slope in Metacog._build_features()
5. ~~**Implement Huber/YAAD loss**~~ ✅ done — configurable loss_fn="huber" in DiffMemory
6. ~~**Add temporal decay**~~ ✅ done — age-based decay in WorkingMemory.add() eviction
7. **Upgrade fast path** from regex templates to lightweight DQN/learned classifier
8. **Implement true MCTS** with UCB selection + backpropagation in ActionSelector
9. **Add explicit I(X;Z) computation** to SensoryEncoder for proper rate-distortion
10. **Add sensor feed** for vision/audio (cam/mic) — encoders wired, waiting for hardware input
