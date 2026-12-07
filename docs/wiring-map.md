# COGNET Wiring Map

> Runtime producer→consumer audit, including dead links that were found and
> fixed: [`WIRING_AUDIT.md`](WIRING_AUDIT.md).

File-to-file connections matching the architecture pipeline (stages 1-9 from flowchart).

## Legend

| Arrow | Meaning |
|-------|---------|
| `──>` | Data flow (architecture pipeline direction) |
| `.->` | Python import (`from .x import Y`) |
| `==>` | Runtime object reference (via agent constructor injection) |
| `x──x` | Object ownership (agent constructs & wires) |

## 1. Architecture Pipeline (Data Flow)

```mermaid
flowchart LR
    subgraph S1["STAGE 1 — SensoryEncoders"]
        ENC["encoder.py<br/>SensoryEncoder<br/>TextEncoder"]
    end

    subgraph S2["STAGE 2 — WorkingMemory"]
        WM["memory/working.py<br/>WorkingMemory<br/>3-buffer + PFC gate"]
    end

    subgraph S3["STAGE 3 — MetacognitiveController"]
        META["metacog.py<br/>MetacognitiveController<br/>9→32→16→5 MLP"]
    end

    subgraph S4a["STAGE 4a — Fast Path"]
        FAST["selector.py<br/>ActionSelector._fast_path()<br/>heuristics + somatic bias"]
    end

    subgraph S4b["STAGE 4b — Slow Path"]
        SLOW_LANG["language.py<br/>LanguageInterface<br/>dual-backend"]
        WM_MODEL["world_model.py<br/>WorldModel<br/>causal graph"]
        SEARCH["search.py<br/>WebSearch<br/>DDGS + Wikipedia"]
    end

    subgraph S4c["STAGE 4c — Self-Play"]
        SP["self_play.py<br/>SelfPlayLearner<br/>4 strategies"]
    end

    subgraph S5["STAGE 5 — Response"]
        PERS["persona.py<br/>Persona<br/>behavioral rules"]
        PERS_MGR["persona_manager.py<br/>PersonaManager<br/>switch/generate"]
    end

    subgraph S6_7["STAGES 6-7 — Reward + Learning Engine"]
        RL["rl_core.py<br/>TDCore<br/>TD(λ) + v(R)"]
        SFL["sfl.py<br/>SFLModule<br/>7 features"]
        SOM["somatic.py<br/>SomaticMarker<br/>16→8→1 MLP"]
    end

    subgraph S8["STAGE 8 — Consolidation"]
        CON["consolidator.py<br/>OfflineConsolidator<br/>8-step cycle"]
    end

    subgraph S9["STAGE 9 — Long-Term Memory"]
        EPI["memory/episodic.py<br/>EpisodicMemory<br/>SQLite"]
        SEM["memory/semantic.py<br/>SemanticMemory<br/>schema graph"]
        PROC["memory/procedural.py<br/>ProceduralMemory<br/>Skills"]
        SPA["memory/spatial.py<br/>SpatialMemory<br/>Grid + Place cells"]
        DIFF["memory/diffmemory.py<br/>DiffMemory<br/>Hebbian + gradient"]
    end

    subgraph SUPPORT["Supporting"]
        STORE["memory/store.py<br/>SQLiteStore"]
        PROF["profiles.py<br/>UserProfileManager"]
    end

    subgraph ORCH["Orchestrator"]
        AGENT["agent.py<br/>CognitiveAgent"]
    end

    S1 -- latent code + pred error --> S2
    S2 -- gated context + hypotheses --> S3
    S3 -- 5 actions (exploit) --> S4a
    S3 -- EFE + explore --> S4b
    S3 -.->|metacog-gated| S4c
    S4a -- somatic-biased reply --> S5
    S4b -- EFE-driven response --> S5
    S4c -- synthetic exps -.- S8
    S5 -- persona response --> S6_7
    S6_7 -- RPE broadcast ----> S8
    S8 -- consolidated patterns --> S9
    S9 -- retrieved content --> S2
```

## 2. Python Import Graph

What each file actually imports from `project_adam` at the Python level.

```mermaid
flowchart LR
    subgraph IMPORTS["Python `from .x import Y` connections"]
        AGENT["agent.py"]
        INIT["__init__.py"]
        LANG["language.py"]
        SP["self_play.py"]
        PROF["profiles.py"]
        EPI["memory/episodic.py"]
        SEM["memory/semantic.py"]
        STORE["memory/store.py"]
        SEARCH["search.py"]
        PERS["persona.py"]
        PMGR["persona_manager.py"]
        CFG["config.py"]
        SEL["selector.py<br/>(zero project imports)"]
        CON["consolidator.py<br/>(zero project imports)"]
    end

    AGENT .-> CFG
    AGENT .-> ENC["encoder.py"]
    AGENT .-> WM["memory/working.py"]
    AGENT .-> EPI
    AGENT .-> SEM
    AGENT .-> PROC["memory/procedural.py"]
    AGENT .-> SPA["memory/spatial.py"]
    AGENT .-> LANG
    AGENT .-> SFL["sfl.py"]
    AGENT .-> META["metacog.py"]
    AGENT .-> SEARCH
    AGENT .-> CON
    AGENT .-> SEL
    AGENT .-> RL["rl_core.py"]
    AGENT .-> WM_MODEL["world_model.py"]
    AGENT .-> SOM["somatic.py"]
    AGENT .-> PERS
    AGENT .-> PROF

    INIT .-> CFG
    INIT .-> AGENT
    INIT .-> PERS
    INIT .-> PROF
    INIT .-> ENC
    INIT .-> WM
    INIT .-> EPI
    INIT .-> SEM
    INIT .-> PROC
    INIT .-> SPA
    INIT .-> STORE
    INIT .-> LANG
    INIT .-> SFL
    INIT .-> META
    INIT .-> SEARCH
    INIT .-> CON
    INIT .-> SEL
    INIT .-> RL
    INIT .-> DIFF["memory/diffmemory.py"]
    INIT .-> SP
    INIT .-> PMGR
    INIT .-> SOM
    INIT .-> WM_MODEL

    LANG .-> CFG
    SP .-> CFG
    PROF .-> CFG
    PROF .-> STORE
    EPI .-> CFG
    EPI .-> STORE
    SEM .-> CFG
    SEM .-> STORE
    STORE .-> CFG
    SEARCH .-> CFG
    PERS .-> CFG
    PMGR .-> PERS
```

## 3. Runtime Wiring Graph

How `agent.py` (CognitiveAgent) wires components together at construction. These are **object references passed via constructor injection**, not Python imports.

```mermaid
flowchart LR
    subgraph WIRING["Runtime Object Wiring (via agent.py constructor)"]
        AGENT["CognitiveAgent<br/>(agent.py)"]
        SEL["ActionSelector<br/>(selector.py)"]
        CON["OfflineConsolidator<br/>(consolidator.py)"]
        LANG["LanguageInterface<br/>(language.py)"]
        SP["SelfPlayLearner<br/>(self_play.py)"]
    end

    AGENT ==> ENC["SensoryEncoder"]
    AGENT ==> WM["WorkingMemory"]
    AGENT ==> EPI["EpisodicMemory"]
    AGENT ==> SEM["SemanticMemory"]
    AGENT ==> PROC["ProceduralMemory"]
    AGENT ==> SPA["SpatialMemory"]
    AGENT ==> DIFF["DiffMemory"]
    AGENT ==> META["MetacognitiveController"]
    AGENT ==> WM_MODEL["WorldModel"]
    AGENT ==> RL["TDCore"]
    AGENT ==> SFL["SFLModule"]
    AGENT ==> SOM["SomaticMarker"]
    AGENT ==> PERS["Persona"]
    AGENT ==> SEARCH["WebSearch"]
    AGENT ==> PROF["UserProfileManager"]

    AGENT ==> SEL
    AGENT ==> CON
    AGENT ==> LANG
    AGENT ==> SP

    SEL ==> META
    SEL ==> RL
    SEL ==> WM_MODEL
    SEL ==> LANG
    SEL ==> SPA
    SEL ==> PERS

    CON ==> EPI
    CON ==> SEM
    CON ==> PROC
    CON ==> DIFF
    CON ==> WM_MODEL
    CON ==> RL
    CON ==> PROF

    LANG ==> PERS
    LANG ==> SEARCH
    LANG ==> WM_MODEL
    LANG ==> WM

    SP ==> META
    SP ==> SFL
    SP ==> EPI
    SP ==> SEM
    SP ==> WM_MODEL
    SP ==> PROC
    SP ==> ENC
```

## 4. Wiring Details by Component

### CognitiveAgent (`agent.py`) — the central hub (imports 19 modules)

| Wired to | Via | Mechanism |
|----------|-----|-----------|
| `encoder.py` | `from .encoder import ...` | Instantiate in `__init__` |
| `memory/working.py` | `from .memory.working import ...` | Instantiate, inject embedder + episodic ref |
| `memory/episodic.py` | `from .memory.episodic import ...` | Instantiate, pass to WM/Procedural |
| `memory/semantic.py` | `from .memory.semantic import ...` | Instantiate |
| `memory/procedural.py` | `from .memory.procedural import ...` | Instantiate, inject embedder |
| `memory/spatial.py` | `from .memory.spatial import ...` | Instantiate |
| `memory/diffmemory.py` | `from .memory.diffmemory import ...` | Deferred import, instantiate (if enabled) |
| `language.py` | `from .language import ...` | Instantiate with model, tokenizer, persona, search, wm, backend |
| `sfl.py` | `from .sfl import ...` | Instantiate |
| `metacog.py` | `from .metacog import ...` | Instantiate |
| `search.py` | `from .search import ...` | Instantiate |
| `rl_core.py` | `from .rl_core import ...` | Instantiate |
| `world_model.py` | `from .world_model import ...` | Instantiate |
| `somatic.py` | `from .somatic import ...` | Instantiate |
| `selector.py` | `from .selector import ...` | Instantiate with 7 object refs injected |
| `consolidator.py` | `from .consolidator import ...` | Instantiate with 7 object refs injected |
| `profiles.py` | `from .profiles import ...` | Instantiate |
| `self_play.py` | `from .self_play import ...` | Instantiate with `self` (the agent) for access to all components |
| `persona.py` | `from .persona import ...` | Instantiate |
| `persona_manager.py` | `from .persona_manager import ...` | Instantiate |
| `config.py` | `from .config import ...` | Static import of constants |

### ActionSelector (`selector.py`) — zero project imports, receives objects via constructor

| Uses | Injected by agent.py as | Method calls |
|------|------------------------|--------------|
| `metacog.py` | `self.metacognitive` | `.estimate_confidence()`, `.act()` |
| `rl_core.py` | `self.td_core` | `.get_policy()`, `.predict()` |
| `world_model.py` | `self.world_model` | `.query()`, `.simulate()`, `.predict_transition()`, `.uncertainty()` |
| `spatial.py` | `self.spatial_memory` | `.query()`, `.traverse()`, `.conflicts()` |
| `language.py` | `self.language_interface` | `.generate()` |
| `persona.py` | `self.persona` | `.get_closing()` |

### OfflineConsolidator (`consolidator.py`) — zero project imports, receives objects via constructor

| Uses | Injected by agent.py as | Method calls |
|------|------------------------|--------------|
| `episodic.py` | `self.episodic_memory` | `.episodes`, `.prune()`, `.add()`, `.compress_sequences()` |
| `semantic.py` | `self.semantic_memory` | `.add()`, `.consolidate()`, `.phrase_cluster()`, `.cross_user_distill()` |
| `world_model.py` | `self.world_model` | `.observe_from_text()`, `.consolidate()` |
| `procedural.py` | `self.procedural_memory` | `.record()` |
| `diffmemory.py` | `self.diff_memory` | `.store()`, `.consolidate()` |
| `rl_core.py` | `self.td_core` | `.update()`, `.reset()` |
| `profiles.py` | `self.user_profiles` | `.profiles` |

### LanguageInterface (`language.py`) — imports only config, receives objects via constructor

| Uses | Injected by agent.py as | Method calls |
|------|------------------------|--------------|
| `persona.py` | `self.persona` | `.build_system_prompt()`, `.build_user_prompt()`, `.get_closing()` |
| `search.py` | `self.web_search` | `.search()`, `.search_knowledge()` |
| `world_model.py` | `self.world_model` | `.observe_from_text()` |
| `working.py` | `self.working_memory` | `.add()` |
| `config.py` | Static import | `get_generation_config()`, `build_gen_kwargs()` |

### SelfPlayLearner (`self_play.py`) — imports only config, accesses agent via `self` ref

| Accesses (via `self.agent` ref) | What for |
|--------------------------------|----------|
| `agent.metacognitive` | `.confidence_history`, `.should_explore()` |
| `agent.sfl_module` | `.q_history` |
| `agent.episodic_memory` | `.add()`, `.episodes`, `.encode()` |
| `agent.semantic_memory` | `.schemas`, `.retrieve()` |
| `agent.world_model` | `.entities`, `.uncertainty()` |
| `agent.procedural_memory` | `.skills` |
| `agent.sensory_encoder` | `.encoder`, `.forward()` |
| `agent.text_encoder` | `.encoder`, `.forward()` |
| `agent.teacher_generate()` | Generate expert responses |

### Leaf modules (zero project imports beyond config)

| File | Imports | Exports |
|------|---------|---------|
| `encoder.py` | none | `SensoryEncoder`, `VisionEncoder`, `AudioEncoder`, `TextEncoder` |
| `metacog.py` | none | `MetacogPolicy`, `MetacognitiveController` |
| `rl_core.py` | none | `ValueNetwork`, `ActorNetwork`, `TDCore` |
| `sfl.py` | none | `SFLModule` |
| `somatic.py` | none | `SomaticMarker` |
| `world_model.py` | none | `WorldModel` |
| `memory/working.py` | none | `WorkingMemory` |
| `memory/procedural.py` | none | `Skill`, `ChunkedSkill`, `ProceduralMemory` |
| `memory/spatial.py` | none | `SpatialMemory` |
| `memory/diffmemory.py` | none | `_MemoryMLP`, `DiffMemory` |
| `persona.py` | `from .config` (lazy) | `Persona` |
