# DATA_FLOW — Complete Pipeline Trace

## Legend
```
[COMPONENT]         = subsystem (20 total)
{data store}        = persistent/volatile data
───> data flow      = primary path
- - > data flow     = secondary/conditional path
===> trigger        = event-driven activation
│                   = branch
▼                   = continuation
★                   = entry/exit point
```

## Phase 0: Entry Points

```
★ CLI (python3 -m project_adam)
  ───> __main__.py:main()
         │
         ├──> CLI mode:  run_cli(agent) ──> agent.chat(input)
         ├──> Web mode:  run_web_ui(agent) ──> agent.chat(input)
         ├──> MCP mode:  run_stdio() ──> mcp_server.py: 13 FastMCP tools
         │                                  ├──> agent.chat()
         │                                  ├──> agent.toggle_self_play()
         │                                  ├──> agent.switch_persona()
         │                                  ├──> agent.teacher_generate()
         │                                  └──> agent._save_cognitive_state()
         └──> Voice:  VoiceMode().chat_voice_loop(agent) ──> STT → agent.chat()
★ REST API (uvicorn project_adam.api:app --port 8765)
  ───> api.py endpoints ──> CognitiveAgent.chat()
```

## Phase 1: User Detection & Profile

```
agent.chat(user_input)
  │
  ├──> working_memory.add("user", user_input)            {WorkingMemory: 64-slot buffer}
  ├──> working_memory.set_goal(...)                       {working_memory.goal}
  │
  ├──> language.detect_user(input, known_names)           [LanguageInterface]
  │     ├──> known match ──> user_profiles.set_current(detected)  {UserProfileManager}
  │     │                      └──> _switch_adapter(detected)     [LoRA]
  │     │                             ├──> save current adapter    {adapter_dir/name/}
  │     │                             └──> load user adapter       {adapter_dir/name/}
  │     └──> no match  ──> user_profiles.get_or_create("Stranger")
  │
  ├──> current_profile set to {name, topics, custom_rules, rule_weights, ...}
  │
  ▼
```

## Phase 2: Input Analysis

```
  ┌─> semantic_memory.extract_facts(input)               [SemanticMemory]
  │     facts: [(category, fact), ...]  ──> add to semantic memory
  │                                  ──> add to episodic memory
  │
  ├─> language.compute_utterance_likeness(input)          [LanguageInterface]
  │     └──> speaker_conf ──> world_model.observe_from_text()  [WorldModel]
  │
  ├─> spatial_memory.extract_from_text(input)             [SpatialMemory]
  │     └──> spatial rels ──> episodic_memory.add()
  │
  ├─> working_memory.push_hypothesis(hypothesis)          {WorkingMemory}
  │
  ├─> episodic_memory.add(input, context, backend, user)  {EpisodicMemory: SQLite}
  │
  ├─> semantic_memory.compute_reward(input, profile)      [→ reward signal]
  │
  ▼
```

## Phase 3: Search Integration (Conditional)

```
  detect question?
  │
  ├─> YES ──> semantic_memory.retrieve(input, k=3)
  │               └──> max confidence < 0.25?
  │                     ├─> web_search.search(input)      [WebSearch: DDGS]
  │                     │     └──> result ──> semantic_memory.add("web_knowledge", ...)
  │                     │                 ──> episodic_memory.add("[auto-search]", ...)
  │                     └─> web_search.search_knowledge(input)  [WebSearch: Wikipedia]
  │                           └──> knowledge ──> semantic_memory.add("knowledge", ...)
  │                                           ──> episodic_memory.add("[knowledge]", ...)
  │
  └─> NO  ──> skip search
  ▼
```

## Phase 4: Core Learning (Memory & TD Update)

```
  reward = TDCore.compute_reward(input, profile, embedder)  [→ scalar reward]

  _build_td_features(input, reward)
    ├── sentiment, engagement, interaction_norm, topic_count  (from profile)
    ├── sfl_q  (from SFLModule.q_history)
    ├── enc_sparsity, enc_complexity  (from SensoryEncoder.train_step)
    ├── text_complexity  (from TextEncoder.forward)
    └── sem_confidence  (from SemanticMemory.retrieve)

  td_core.update(reward, td_features)             [TDCore: TD(λ)]
    └──> rpe = reward prediction error

  store rpe, td_features in latest episodic entry   {EpisodicMemory}

  ┌─> SensoryEncoder.train_step(emb, rpe * enc_conf)  [SensoryEncoder]
  │     └──> latent_z, latent_loss ──> stored in episode
  │                               ──> stored in profile
  │
  ├─> SFLModule.update(features, rpe)               [SFLModule: Rescorla-Wagner]
  │     └──> q_value = SFLModule(features)
  │
  ├─> semantic_memory.extract_topics(input, embedder)  [SemanticMemory]
  │     └──> profile updates
  │
  ├─> semantic_memory.traverse(sid, "assimilated_from")  [Schema Graph traversal]
  │     └──> profile.schema_connections
  │
  ├─> _update_user_profile(input, reward, topics)     [UserProfileManager]
  │
  ├─> episodic_memory.search_by_keyword(input, user)  [EpisodicMemory]
  │     └──> profile.keyword_matches
  │
  ├─> _mint_custom_rules(input)                      [Profile: rule generation]
  │     └──> custom_rules, adopted_phrases
  │
  ├─> procedural_memory.record(input, user, reward)  [ProceduralMemory]
  │     └──> procedural_memory.update_from_rpe(rpe)
  │     └──> if reward<0: record_failure(input)
  │
  ▼
```

## Phase 5: Action Selection (Dual-System)

```
  metacognitive.estimate_confidence(None)            [MetacognitiveController]
    └──> confidence, uncertainty

  time_pressure = min(1.0, turn_count / 64.0)

  ActionSelector.select(input, context, profile, sfl_q, temp, time_pressure)
  │
  ├─ FAST PATH (if confidence≥thresh AND uncertainty<thresh AND len<50)
  │     _classify_intent(input)                      [Regex pattern match]
  │       ├── greeting  ──> template response        {_fast_q Q-table}
  │       ├── farewell  ──> persona.get_closing()
  │       ├── name_ask  ──> template response
  │       ├── status_ask ──> template response
  │       ├── thanks    ──> template response
  │       └── none      ──> fall through to slow path
  │     returns: reply, False, None, "proceed"
  │
  └─ SLOW PATH (LLM generation + world model + metacognition)
        ┌─ TD Core policy modulation (if available)
        │     policy_probs → temperature adjustment
        │     td_value → temperature adjustment
        │
        ├─ metacognitive.act(confidence, uncertainty, sfl_q)   [Metacog: REINFORCE]
        │     └──> meta_action ∈ {proceed, STOP_AND_THINK, ASK_FOR_HELP, REPLAY, EXPLORE, SWITCH_STRATEGY}
        │
        ├─ _simulate_trajectories(input)              [WorldModel simulation]
        │     entities ← regex noun capture
        │     for each entity:
        │       query("sentiment") → simulate("sentiment", 0.0)
        │       predict_transition("sentiment")
        │     returns: {score, uncertainty, n}
        │
        ├─ _tree_search(input, depth=3, sims=5)      [MCTS via WorldModel]
        │     random entity sampling → rollout valuation
        │     returns: {best, worst, score, uncertainty, spread}
        │
        ├─ trajectory/tree scores → meta_action override
        │     score < -0.1  → STOP_AND_THINK
        │     score < 0.0   → EXPLORE
        │     spread > 0.5  → EXPLORE
        │
        ├─ _consult_world_model(input)                [WorldModel: causal graph]
        │     high-uncertainty entities → context injection
        │     relevant causal edges → context injection
        │
        ├─ SpatialMemory query → spatial context      [SpatialMemory]
        │     query(entity) → traverse(entity) → conflicts()
        │
        └─ language.generate(messages, meta_action, temp,
        │       user_profile, memory_context, confidence)      [LanguageInterface]
        │     ├── builds system prompt: persona + behavioral rules + profile data
        │     ├── persona builder: essence → behavioral rules → examples
        │     ├── memory patterns from DiffMemory
        │     └── local model.generate() OR _api_generate()
        │     returns: reply, used_search, web_context
        │
        returns: reply, used_search, web_context, meta_action
  │
  ▼
```

## Phase 6: Post-Generation

```
  ┌─ meta_action == "REPLAY"?
  │     └──> consolidator.merge_episodes()           [OfflineConsolidator]
  │     └──> spatial_memory.consolidate()
  │
  ├─ meta_action == "proceed" AND NOT used_search?
  │     └──> action_selector.record_fast_outcome(rpe) [Fast-path Q-learning]
  │
  ├─ working_memory.pop_hypothesis()
  │
  ├─ meta_action == "EXPLORE" AND self_play enabled?
  │     └──> self_play._run_immediately.set()
  │
  ├─ language._last_logits → metacognitive.estimate_confidence()
  │
  ├─ language.apply_behavioral_rules(input, reply, reward, persona, profile)
  │     └──> modify reply per behavioral rules + custom rules
  │
  ├─ episodic_memory.update_last_action(reply, backend)
  │
  ├─ working_memory.turns[-1]["content"] = reply
  │
  ├─ _update_rule_weights(reward)                    [Behavioral rule adaptation]
  │     └──> per-rule weight *= 1.05 (reward>0.3) or *= 0.95 (reward<-0.3)
  │
  ├─ metacognitive.record_outcome(used_search, reward)
  │     └──> metacognitive.learn(reward)  ← REINFORCE update
  │
  ├─ profile updates: last_q, q_history, reward_history, rpe_history
  │
  ├─ count % 10 == 0?
  │     └──> _lora_train_step(rpe)                   [LoRA training]
  │     │     └──> _save_adapter()                    {adapter_dir/name/}
  │     └──> _save_cognitive_state()                  {world_model.pkl, diffmemory.pt}
  │
  ▼ return reply
```

## Phase 7: Background Processes (Daemon Threads)

```
★ DAEMON THREAD: _idle_consolidation_loop()
    Threading.Event().wait(300)  ← every 5 minutes
      └──> if working_memory.turns:
              consolidator.merge_episodes()
                │
                ├── STEP 1-2: REPLAY + PRIORITIZE
                │     └──> _td_replay_prioritized(episodes)
                │           │ top 10 by |RPE|
                │           └──> td_core.update(reward * 0.3, features)  ← offline RL
                │
                ├── STEP 3: ABSTRACT (3a) + NOISE (3b) + DIFFMEMORY (3c)
                │     ├── 3a: _abstract_to_skills(episodes)
                │     │     │ find high-reward clusters (cosine sim > 0.7)
                │     │     └──> semantic_memory.add("pattern_{id}", ...)
                │     ├── 3b: diffmemory._add_developmental_noise()
                │     │     └──> N(0, σ²) perturbations → structural variation
                │     └── 3c: _update_diffmemory(episodes)
                │           │ score by novelty (recon + gradient surprise, momentum)
                │           │ top 10 → diffmemory.store()
                │           └──> diffmemory.consolidate()
                │
                ├── STEP 4: PRUNE
                │     ├──> diffmemory.prune()  ← surprise-weighted retention scoring
                │     ├──> diffmemory.reencode_prune()  ← adaptive thresholds
                │     └──> episodic_memory.prune(threshold)
                │     └──> episodes = list(episodic.episodes)  ← refresh
                │
                ├── STEP 5: UPDATE WORLD MODEL
                │     └──> world_model.observe_from_text(text, confidence)
                │     └──> world_model.consolidate()
                │
                ├── STEP 6: UPDATE PROCEDURAL
                │     └──> procedural_memory.record(text, action, reward)
                │
                ├── BONUS: DISTILLATION & CLUSTERING
                │     ├── _distill_cross_user_patterns()
                │     │     └──> semantic.cross_user_distill(profiles)
                │     └──> _cluster_patterns(episodes)
                │           └──> semantic.phrase_cluster(texts)
                │
                └── td_core.reset()
                    semantic.consolidate()

★ DAEMON THREAD: SelfPlayLearner (if enabled)
    Threading.Event().wait(interval=120)
      │ metacognitive gating: only runs when confidence > threshold
      │
      ├── strategy: SCHEMA  → generate from schema graph
      ├── strategy: WORLD_MODEL → generate from world model state
      ├── strategy: PROCEDURAL → generate from procedural skills
      └── strategy: CREATIVE → teacher_generate(query)
            │     └──> agent.teacher_generate()  ← raw model (no persona)
            │
            store (query, answer) pairs
      NEVER calls training — only data generation
```

## Component Architecture Map

```
                              [CognitiveAgent]
                                    │
        ┌───────────────────────────┼───────────────────────────┐
        │                           │                           │
   [LanguageInterface]        [Metacognitive]             [ActionSelector]
   • local/API generation    Controller                 • fast path (intent)
   • persona builder         • REINFORCE MLP            • slow path (LLM+WM)
   • behavioral rules        • 5 meta-actions           • MCTS tree search
   • utterance-likeness      • confidence estimation    • trajectory sim
   • self-talk
        │                           │                           │
        │              ┌────────────┼────────────┐              │
        │              │            │            │              │
   [TextEncoder]  [SensoryEncoder] [SFLModule]  [TDCore]    [WorldModel]
   β-VAE 384→128   β-VAE 384→64    Rescorla-    TD(λ)       • Bayesian
   (complexity)    (sparsity,      Wagner       RPE          • causal graph
                   complexity)    7 features    broadcast    • transition pred
                                                              • speaker model
        │              │            │            │              │
        └──────────────┴────────────┴────────────┴──────────────┘
                                    │
               ┌────────────────────┼────────────────────┐
               │                    │                    │
          [EpisodicMemory]     [SemanticMemory]     [ProceduralMemory]
          • SQLite-backed      • schema graph       • skill/chunk storage
          • (s,a,r,c) tuples   • assimilation/      • RPE-driven Q
          • keyword index        accommodation      • state→action
          • embedder encode    • extract_facts( )
                                • extract_topics( )
                    │                    │
               [SpatialMemory]     [DiffMemory]
               • 17-relation KG    • 2-layer MLP
               • conflict detect   • surprise-gated
                • inverse inference • surprise-weighted retention scoring
                                    • momentum buffer
                    │                    │
               [OfflineConsolidator]
                • 8-step cycle (replay→TD→abstract+noise+Hebbian→prune→reentry→WM→procedural→re-encode)
               • DiffMemory update (step 3b)
               • cross-user distillation
               • phrase clustering
                    │
               [OfflineConsolidator]
                • 8-step cycle
                    │
               [UserProfileManager]
               • per-user LoRA
               • custom rules
               • reward/Q history
               • adopted phrases
                    │
               [Persona + PersonaManager]
               • identity overlay
               • behavioral rules
               • 5-level size guard
                    │
               [SelfPlayLearner]      [WebSearch]
               • 4 strategies         • DDGS + Wikipedia
               • metacog-gated        • independent caches
               • daemon thread        • search/knowledge

[MCP Server: 13 FastMCP tools] ──> all route through CognitiveAgent methods
```

## Data Store Summary

| Store | Type | Location | Contents |
|-------|------|----------|----------|
| WorkingMemory | RAM (dict) | agent.py | 64 turns, goal, hypothesis stack, gated context |
| EpisodicMemory | SQLite (list) | memory/episodic.py | (text, action, reward, context, rpe, td_features, latent_z, ...) |
| SemanticMemory | Graph (dict) | memory/semantic.py | {schema_id: {category, slots, assimilations, ...}} |
| ProceduralMemory | List | memory/procedural.py | skills: {pattern, action, q_value, failures}, chunks |
| SpatialMemory | List of triples | memory/spatial.py | (subject, relation, object) 17 relations |
| DiffMemory | MLP weights | memory/diffmemory.py | 2-layer MemoryMLP (ensemble ×3), 200 pattern buffer, momentum buffer, retention scores |
| WorldModel | Dict of dicts | world_model.py | {entity: {property: (mean, variance, count)}}, causal_graph, transitions |
| UserProfileManager | Dict of dicts | profiles.py | {name: {topics, custom_rules, rule_weights, q_history, ...}} |
| Persona | Markdown parsed | persona.py | essence, behavioral_rules, tone_phrases, identity |
| SFLModule | MLP weights | sfl.py | 7-dim feature Q network, q_history, temperature |
| TDCore | Vectors | rl_core.py | weights, eligibility traces, reward history |
| Metacognitive | MLP (REINFORCE) | metacog.py | 5→32→16→5, policy buffer, outcome history |
| SensoryEncoder | β-VAE weights | encoder.py | 384→64 latent, sparsity, complexity |
| TextEncoder | β-VAE weights | encoder.py | 384→128 latent |
| VisionEncoder | β-VAE (stub) | encoder.py | 2048→128 (multi-modal future) |
| AudioEncoder | β-VAE (stub) | encoder.py | 1024→64 (multi-modal future) |
| LoRA adapters | safetensors | agent_memory/adapters/{user}/ | q_proj, v_proj LoRA weights |
| Self-Play data | No storage | self_play.py | Generated query→answer pairs (transient) |
