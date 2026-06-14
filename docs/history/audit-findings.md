# Code-vs-Architecture Audit Findings

Audit of 14 source files (5,240+ lines) against `architecture.md` (561 lines) and `docs/implementation-flowchart.md` (207 lines).

| Severity | Count |
|----------|-------|
| CRITICAL | 2 |
| MAJOR    | 10 |
| MINOR    | 13 |
| FIXED    | 1 |
| **Total** | **26** |

---

## CRITICAL (wrong behavior, architectural violation)

### [C1] Self-talk leaks into LM system prompt
- **File:** `agent.py:416`, `language.py:274-295`
- **Symptom:** Self-talk added to working memory (`agent.py:416`) before `get_gated_context()` is called (`agent.py:458`). TIER 3 of `build_prompt()` displays 3 most recent WM turns — including self-talk.
- **Architecture:** §7a "What the LM never sees: Self-talk text (no longer injected into working memory)"
- **Fix:** Move self-talk WM injection to after `select()`, or filter self-talk from gated context.

### [C2] UserProfileManager never persists after creation
- **File:** `profiles.py:52-64`, `agent.py`
- **Symptom:** `update_after_turn()` modifies the profile dict but never calls `save()`. Only `cli.py:18/92` calls `save()` — never from agent.py/api/mcp routes.
- **Impact:** ALL per-user state (avg_sentiment, interaction_count, topics, rule_weights, custom_rules, somatic_state, q_history, reward_history, rpe_history) lost on restart.
- **Fix:** Add `self.user_profiles.save()` to `chat()` or `update_after_turn()`.

---

## MAJOR (architectural inconsistency, causes learning gaps)

### [M1] Six learned components never persisted
- **Files:** `agent.py:774-785`
- **Components:** TDCore (value + actor nets, eligibility traces), SFL (q-history, feature weights), MetacogPolicy (9→32→16→5 MLP), SomaticMarker (16→8→1 MLP), SensoryEncoder (VAE), TextEncoder (VAE)
- **Impact:** All learning in these components lost on restart. Only world_model + diffmemory saved.
- **Fix:** Extend `_save_cognitive_state()` to state_dict all modules.

### [M2] EFE outcome predictor trained on placeholder 0.0
- **File:** `selector.py:450`, `world_model.py:202-217`
- **Symptom:** `record_outcome(state, policy, 0.0)` records zero for every action. The amortized outcome predictor trains on a buffer of zeros → predicts zero → meaningless EFE values.
- **Impact:** Active inference (Rev M) uses garbage EFE values to select policies.
- **Fix:** Store (state, policy) at selection time; backfill with actual outcome after reward is known.

### [M3] Raw world model state leaks into LM instruction
- **File:** `selector.py:416`, `selector.py:322-343`
- **Symptom:** `_build_instruction()` appends `"Context: {wm_state}"` where wm_state contains uncertainty scalars ("σ=0.8") and causal graph edges. This is raw state info in natural language disguise.
- **Architecture:** §7 "All cognitive details consumed by the instruction generator and discarded — they never reach the LM"; §7a "What the LM never sees: World model state vectors or uncertainty about entities."
- **Fix:** Remove raw wm_state from instruction. World model consult should influence meta_action selection only.

### [M4] teacher_generate() bypasses persona + instruction contract
- **File:** `self_play.py:450-456`, `agent.py:787-821`
- **Symptom:** Self-play uses `teacher_generate()` which calls raw `model.generate()` — no persona, no instruction, no `build_prompt()`. Self-play episodes teach the LM to produce raw-chat responses, not Adam-character responses.
- **Architecture:** §6 LM contract: "styled text only." Self-play should produce in-character training data.
- **Fix:** `teacher_generate()` should inject persona identity + minimal behavioral instruction.

### [M5] Procedural memory stores username as "action"
- **File:** `agent.py:407`
- **Symptom:** `self.procedural_memory.record(user_input, self.current_profile.get("name", ""), reward)` — the second parameter (intended as action/response) receives the username string.
- **Impact:** Skills are learned from "Stranger"/"Bob" text patterns instead of actual AI response text.
- **Fix:** Pass the generated reply as action after `select()` returns.

### [M6] Negative-reward episodes excluded from LoRA training
- **File:** `agent.py:627`
- **Symptom:** `candidates = [e for e in episodes[-30:] if e.get("reward", 0) > -0.3]` — all episodes with reward <= -0.3 are filtered out.
- **Impact:** LM never trains on its mistakes — never learns to avoid bad responses.
- **Fix:** Include all episodes; weight positive high, negative low (not zero).

### [M7] LoRA training uses global RPE, not per-example scoring
- **File:** `agent.py:651`
- **Symptom:** `weight = max(0.1, min(2.0, candidates[i].get("reward", 0) + 1.0)) * rpe_scale` — `rpe_scale` is from current turn, applied uniformly to ALL examples in batch.
- **Impact:** All training examples get same RPE multiplier regardless of their individual outcome.
- **Fix:** Use per-example |RPE| or reward-based scoring independently.

### [M8] Consolidation Step 4 pruning only targets episodic memory
- **File:** `consolidator.py:301-311`
- **Symptom:** `_prune_memories()` only calls `self.episodic.prune()`. DiffMemory's LRU/surprise-gated retention only triggers on individual `store()` calls.
- **Architecture:** §4 Step 4: "Selectionist pruning (LRU eviction + surprise-gated retention + Degenerate ensemble fallback)" applies to DiffMemory.
- **Fix:** Add explicit `self.diffmemory.prune()` during consolidation.

### [M9] Vision/Audio stubs inject raw encoder metrics into working memory
- **File:** `agent.py:695, 733`
- **Symptom:** `self.working_memory.add("adam", f"[vision-encoded] loss={result['loss']} sparsity={result['sparsity']}")`
- **Architecture:** §7a: "What the LM never sees: Working memory full turn history (replaced by 3-turn compressed context)" — but these raw metric strings are still injected.
- **Fix:** Remove or route through the instruction generation layer.

### [M10] Private method `_reencode_prune()` accessed cross-component
- **File:** `consolidator.py:459`
- **Symptom:** `self.diffmemory._reencode_prune()` — accessing private method from consolidator.
- **Fix:** Make `_reencode_prune()` a public method.

---

## MINOR (inefficiency, code smell, no wrong behavior)

| # | File | Line | Issue |
|---|------|------|-------|
| m1 | `selector.py` | 518 | Redundant `estimate_confidence(None)` call — already computed in `agent.py:412` |
| m2 | `selector.py` | 89-91 | Fast path anchoring reuses exact response index — too sticky, repeats same variant |
| m3 | `selector.py` | 416 | `wm_state[:100]` can cut mid-word |
| m4 | `language.py` | 285 | Dedup uses content prefix (50 chars) — conflates different entries sharing prefix |
| m5 | `language.py` | 270-271 | Instruction has no explicit % budget cap |
| m6 | `agent.py` | 426-435 | DiffMemory patterns stored in profile but never used in `build_prompt()` — dead data |
| m7 | `agent.py` | 772 | `_save_cognitive_state()` called twice on adapter switch (in `_switch_adapter` + next `chat()`) |
| m8 | `consolidator.py` | 5-14 | Consolidation weights inconsistently applied — some cancel out mathematically |
| m9 | `docs/implementation-flowchart.md` | 153 | "task vector modulation" in flowchart not implemented in code |
| m10 | `consolidator.py` | 465-468 | Outcome predictor training in code but not in flowchart |
| m11 | `episodic.py` | 100-105 | `update_last_action()` modifies episode dict but doesn't call `save()` |
| m12 | `episodic.py` | 184-193 | `prune()` removes episodes but doesn't call `save()` |
| m13 | `semantic.py` | 261-270 | `consolidate()` prunes low-count schemas but doesn't call `save()` |

---

## FIXED (prior session, commit 041b064)

| # | Issue | Commit |
|---|-------|--------|
| F1 | `_lora_format_examples()` hardcoded "I see." instead of using `ep["action"]` | `041b064` |
