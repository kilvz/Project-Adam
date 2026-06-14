# COGNET Implementation Flowchart

Exact mirror of `architecture.md` — each box shows the component, its function, and the data it generates.

```mermaid
flowchart TB
    subgraph IFACE["INTERFACES / ENTRY POINTS"]
        IN["USER INPUT / ENV<br/>text, spatial cues, social signals"]
        CLI["ui/cli.py<br/>CLI chat loop"]
        API["api.py<br/>REST API (port 8765)"]
        MCP["mcp_server.py<br/>13 FastMCP tools"]
        WEBUI["ui/webui.py<br/>Gradio UI"]
        VOICE["ui/voice.py<br/>Voice mode"]
    end

    subgraph ORCH["CHAT / ORCHESTRATOR"]
        AGENT["CognitiveAgent (agent.py)<br/>chat() → encode → select → respond → learn<br/>All write tools route through here"]
    end

    IN --> AGENT
    CLI --> AGENT
    API --> AGENT
    MCP --> AGENT
    WEBUI --> AGENT
    VOICE --> AGENT

    AGENT --> SE

    subgraph SE["1. SENSORY ENCODERS (Rev L)"]
        direction TB
        SE_L1["Level 1: Input → VAE → sparse 128-dim latent → recon error"]
        SE_L2["Level 2: 128-dim → VAE → sparse 32-dim latent"]
        SE_TD["Top-down: L2 predictions shape L1 prior<br/>Precision-weighted prediction error"]
        SE_OUT["Output: sparse latent code z<br/>(5-10% active dimensions)<br/>+ prediction error (surprise signal)"]
        SE_L1 --> SE_L2 --> SE_TD --> SE_OUT
    end

    SE_OUT --> WM

    subgraph WM["2. WORKING MEMORY (Baddeley + Miller 7±2)"]
        direction TB
        WM_PFC["PFC Gate (Rev J):<br/>P(entry) = σ(conf_prior × relevance - θ)<br/>Uses prior-turn confidence"]
        WM_BUF["3 buffers (Rev C):<br/>Phonological Loop | Visuospatial Sketch | Episodic Buffer<br/>Each 7±2 chunk slots"]
        WM_CHUNK["Chunking (Rev D): n-gram compression<br/>packs more info per slot (slot count stays 7±2)"]
        WM_DECAY["Decay: τ = 15s per buffer"]
        WM_OUT["Holds: current observation, active goal,<br/>hypothesis stack, recent action history"]
        WM_PFC --> WM_BUF --> WM_CHUNK --> WM_DECAY --> WM_OUT
    end

    WM_OUT --> MC

    subgraph MC["3. METACOGNITIVE CONTROLLER (Flavell + Bandura)"]
        direction TB
        MC_IN["Input features (9-dim):<br/>confidence, uncertainty, SFL_q, low_conf_consec,<br/>reward_inconsist, + 4 source efficacy (Rev I)"]
        MC_POL["Policy: 9→32→16→5 MLP<br/>Learned via REINFORCE (10%→90% over 1000 turns)"]
        MC_CAL["Calibration (Rev K):<br/>metacog_accuracy = 1 − |conf − actual|<br/>FOK, TOT detection"]
        MC_OUT["Output: 5 canonical actions<br/>EXPLORE | REPLAY | ASK_FOR_HELP<br/>STOP_AND_THINK | SWITCH_STRATEGY<br/>+ confidence estimate + PFC gate signal"]
        MC_IN --> MC_POL --> MC_CAL --> MC_OUT
    end

    MC_OUT --> FAST
    MC_OUT --> SLOW
    MC_OUT -.-> SP

    subgraph FAST["4a. FAST PATH — habitual, model-free (Rev F)"]
        direction TB
        FAST_H["Heuristics:<br/>Anchoring (prior state as anchor)<br/>Availability (recency-weighted sampling)<br/>Representativeness (prototypicality scoring)"]
        FAST_SOM["Somatic bias (Rev G):<br/>α = σ((0.5 − confidence) × 10)<br/>graded sigmoid — more uncertainty →<br/>stronger gut feel"]
        FAST_Q["Q-values from TDCore + SFL"]
        FAST_OUT["Output: intent-matched reply<br/>+ somatic-modulated decision"]
        FAST_H --> FAST_SOM --> FAST_Q --> FAST_OUT
    end

    subgraph SLOW["4b. SLOW PATH — deliberate, model-based (Rev M)"]
        direction TB
        SLOW_EFE["Expected Free Energy:<br/>G(π) = −ΣQ(o|π)logP(o) + KL[Q(s|o,π)‖Q(s|π)]<br/>Pragmatic term + Epistemic term"]
        SLOW_WM["World model simulation → trajectory scoring<br/>Tree search (MCTS) → trajectory scoring"]
        SLOW_INSTR["Instruction generation (selector._build_instruction):<br/>meta_action + confidence + trajectory + world model<br/>→ 1-2 sentence behavioral directive"]
        SLOW_SEARCH["Web search (DDGS + Wikipedia) when uncertain"]
        SLOW_LANG["Language generation (instruction-driven):<br/>persona + behavioral rules + compressed context<br/>No raw state signals — LM styles text only"]
        SLOW_OUT["Output: instruction-driven response<br/>+ trajectory scores + exploration signal"]
        SLOW_EFE --> SLOW_WM --> SLOW_INSTR --> SLOW_SEARCH --> SLOW_LANG --> SLOW_OUT
    end

    subgraph SP["4c. SELF-PLAY — background parallel (Rev O)"]
        direction TB
        SP_STRAT["4 strategies:<br/>schema-driven | world-model-driven<br/>procedural | creative"]
        SP_SR["Spaced repetition:<br/>1min → 5min → ... → 12hr intervals<br/>Graded difficulty"]
        SP_GATE["Metacog-gated:<br/>skipped when confidence high"]
        SP_OUT["Output: synthetic experiences<br/>+ consolidation training data"]
        SP_STRAT --> SP_SR --> SP_GATE --> SP_OUT
    end

    FAST_OUT --> MERGE
    SLOW_OUT --> MERGE

    MERGE["Controller selects path based on<br/>metacognitive signals (confidence,<br/>uncertainty, time pressure)"]

    MERGE --> RESP

    RESP["5. RESPONSE GENERATED<br/>utterance, action,<br/>or metacognitive action"]

    RESP --> REW

    REW["6. REWARD<br/>from user feedback or environment"]

    REW --> LE

    subgraph LE["7. LEARNING ENGINE"]
        direction TB
        LE_V["Prospect-theoretic value fn (Rev E):<br/>v(x) = x^0.88 for x ≥ 0<br/>v(x) = −2.25·(−x)^0.88 for x < 0<br/>Reference: profile.avg_sentiment<br/>Prob weighting: w(p) = p^γ / (p^γ + (1-p)^γ)^(1/γ), γ=0.65"]
        LE_RPE["RPE = v(R) + γ·V(s') − V(s)<br/>Broadcast to:<br/>RL Core (TDλ + eligibility traces)<br/>SFL (asymmetric social learning)<br/>Encoder (efficient coding)<br/>ProceduralMemory (skill update)<br/>SelfEfficacy (mastery tracking)"]
        LE_EC["Efficient Coding Objective:<br/>L_total = L_task + λ·Complexity(z)<br/>Complexity = I(X;Z)"]
        LE_SOM["Somatic marker update (Rev G):<br/>somatic_error = |outcome − prediction|<br/>Updated online post-RPE<br/>→ stored in UserProfile.somatic_state"]
        LE_V --> LE_RPE --> LE_EC --> LE_SOM
    end

    LE_SOM --> CONSOL

    subgraph CONSOL["8. OFFLINE CONSOLIDATION — 8-step cycle"]
        direction TB
        C1["1. Prioritized replay<br/>|RPE|-weighted sampling<br/>CLS: interleave new + old schemata"]
        C2["2. TD feature extraction<br/>learn value/advantage from replay"]
        C3a["3a. Abstract patterns → schemata<br/>(semantic memory)"]
        C3b["3b. Developmental noise N(0, σ²)<br/>structural variation (Rev N)"]
        C3c["3c. DiffMemory update<br/>gradient descent + Hebbian plasticity<br/>Δw = lr(pre·post − decay·w) + STDP"]
        C4["4. Selectionist pruning<br/>Surprise-weighted retention scoring<br/>Degenerate ensemble fallback (×3)"]
        C5["5. Reentry<br/>patterns → re-activate episodic traces"]
        C6["6. Bayesian world model update<br/>posterior from consolidated experiences"]
        C7["7. Procedural policy update<br/>offline RL from episodic experiences"]
        C8["8. Re-encode prune<br/>drop patterns all ensemble members<br/>failed to reconstruct (surprise-boosted thresholds)"]
        C1 --> C2 --> C3a --> C3b --> C3c --> C4 --> C5 --> C6 --> C7 --> C8
    end

    C8 --> MEM

    subgraph MEM["9. LONG-TERM MEMORY SYSTEMS"]
        direction TB
        MEM_EP["EpisodicMemory<br/>SQLite (s,a,r,c) tuples<br/>Symbolic index + reentry cross-index"]
        MEM_SEM["SemanticMemory<br/>Schema graph<br/>Assimilation/accommodation"]
        MEM_PROC["ProceduralMemory<br/>Skills + ChunkedSkills<br/>RPE-driven Q-learning"]
        MEM_SPA["SpatialMemory<br/>GridCells + PlaceCells<br/>Metric + 17 symbolic relations"]
        MEM_DIFF["DiffMemory<br/>2-layer MLP 384→1536→384<br/>Hebbian + gradient + ensemble"]
    end

    SP -.->|"feeds training data"| CONSOL
    MEM -.->|"retrieved on next turn"| WM_OUT

    subgraph INTEGRATE["MODEL BEHAVIOR INTEGRATION"]
        direction TB
        INT_LO["LoRA Adapters<br/>r=8, q_proj+v_proj<br/>trained @ 10 interactions<br/>RPE-scaled loss weights"]
        INT_LOCAL["Local Model<br/>3B→1.5B→0.5B fallback<br/>task vector modulation"]
        INT_REMOTE["Remote API<br/>persona + rules<br/>injected in system prompt"]
        INT_OUT["Model behaves based on:<br/>• consolidated memories<br/>• per-user profile state<br/>• somatic markers<br/>• behavioral rules"]
        INT_LO --> INT_OUT
        INT_LOCAL --> INT_OUT
        INT_REMOTE --> INT_OUT
    end

    MEM -.->|"feeds adapter training"| INT_LO
    SP -.->|"feeds adapter training"| INT_LO
    MEM -.->|"shapes model output"| INT_LOCAL
    MEM -.->|"shapes model output"| INT_REMOTE

    INT_OUT -.->|"next turn context"| WM_OUT
```

## Architecture Pipeline (from architecture.md §Learning & Consolidation Cycle)

| Phase | Steps |
|-------|-------|
| **Online** | Input → Predictive Coding → PFC-gated WM → Metacog (efficacy + calibration) → Fast/slow selection (somatic bias + EFE) → Act → Prospect-theoretic reward → RPE broadcast → Somatic marker update |
| **Offline** | 1. Prioritized replay → 2. TD extraction → 3a. Schema abstraction → 3b. Developmental noise → 3c. DiffMemory update → 4. Selectionist pruning → 5. Reentry → 6. World model update → 7. Procedural policy → 8. Re-encode prune |
| **Background** | Self-play (spaced repetition, 4 strategies, metacog-gated) |

## Key File Locations

| # | Component | File |
|---|-----------|------|
| 1 | SensoryEncoders | `src/project_adam/encoder.py` |
| 2 | WorkingMemory | `src/project_adam/memory/working.py` |
| 3 | EpisodicMemory | `src/project_adam/memory/episodic.py` |
| 4 | SemanticMemory | `src/project_adam/memory/semantic.py` |
| 5 | ProceduralMemory | `src/project_adam/memory/procedural.py` |
| 6 | SpatialMemory | `src/project_adam/memory/spatial.py` |
| 7 | DiffMemory | `src/project_adam/memory/diffmemory.py` |
| 8 | RLCore (TDλ + Actor) | `src/project_adam/rl_core.py` |
| 9 | SFL | `src/project_adam/sfl.py` |
| 10 | BayesianWorldModel | `src/project_adam/world_model.py` |
| 11 | WebSearch | `src/project_adam/search.py` |
| 12 | MetacognitiveController | `src/project_adam/metacog.py` |
| 13 | LanguageInterface | `src/project_adam/language.py` |
| 14 | ActionSelector | `src/project_adam/selector.py` |
| 15 | OfflineConsolidator | `src/project_adam/consolidator.py` |
| 16 | SelfPlayLearner | `src/project_adam/self_play.py` |
| 17 | SomaticMarker | `src/project_adam/somatic.py` |
| 18 | PersonaManager | `src/project_adam/persona_manager.py` |
| 19 | Persona | `src/project_adam/persona.py` |
| 20 | MCP Server | `src/project_adam/mcp_server.py` |
| 21 | UserProfileManager | `src/project_adam/profiles.py` |
| 22 | AgentOrchestrator | `src/project_adam/agent.py` |
| — | REST API | `src/project_adam/api.py` |
| — | CLI | `src/project_adam/ui/cli.py` |
| — | Gradio UI | `src/project_adam/ui/webui.py` |
| — | Voice Mode | `src/project_adam/ui/voice.py` |
| — | Config | `src/project_adam/config.py` |
| — | SQLite store | `src/project_adam/memory/store.py` |
