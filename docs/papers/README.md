# Papers — Reference Index

Papers referenced by Project Adam's COGNET architecture and DiffMemory implementation.

## Core Memory Papers

| Paper | File | Topic |
|-------|------|-------|
| Titans (2501.00663) | [titans.md](titans.md) | Neural long-term memory module, surprise-gated storage, momentum, adaptive forgetting |
| MIRAS (2504.13173) | [miras.md](miras.md) | Unification of sequence models, attentional bias, retention gates, YAAD/Huber loss |

## How They Map to Our Architecture

```
Titans Neural Memory ──────────→ DiffMemory (memory/diffmemory.py)
  ├─ MLP as memory              ✅ _MemoryMLP (2-layer, depth configurable, ensemble of 3)
  ├─ Surprise metric             ✅ Combined: reconstruction error + gradient-norm (||∇_θ ℓ||)
  ├─ Momentum                    ✅ _momentum buffer (β·m + (1-β)·S)
  └─ Adaptive forgetting         ✅ Surprise-scaled retention gate + re-encode prune

MIRAS Framework ───────────────→ DiffMemory design choices
  ├─ Attentional bias            ✅ MSE (default) + Huber (loss_fn="huber")
  ├─ Retention gate              ✅ Surprise-scaled retention score + AdamW weight_decay
  └─ Memory algorithm            ✅ AdamW + Hebbian plasticity dual signal
```

## Brain & Behavior Foundations (Verified Research)

| Paper | File | Topic |
|-------|------|-------|
| Complementary Learning Systems | [brain-behavior-foundations.md](brain-behavior-foundations.md) | Hippocampus ↔ neocortex memory consolidation |
| Memory Systems of the Brain | ↑ | Multiple dissociable memory systems (Squire) |
| Long-Term Potentiation (LTP) | ↑ | Synaptic basis of memory (Bliss & Lømo) |
| Place Cells & Grid Cells | ↑ | Hippocampal spatial representation (O'Keefe, Mosers) |
| Working Memory Model | ↑ | Multi-component WM (Baddeley) |
| Magical Number 7±2 | ↑ | Capacity limits of WM (Miller) |
| Hebbian Learning | ↑ | Cell assembly theory (Hebb) |
| Dopamine Reward Prediction Error | ↑ | TD error in dopamine neurons (Schultz et al.) |
| Prospect Theory | ↑ | Decision under risk, loss aversion (Kahneman & Tversky) |
| Heuristics & Biases | ↑ | Bounded rationality (Tversky & Kahneman) |
| Somatic Marker Hypothesis | ↑ | Emotion guides decision-making (Damasio) |
| Self-Efficacy | ↑ | Belief in capability drives behavior (Bandura) |
| PFC Cognitive Control | ↑ | Guided activation theory (Miller & Cohen) |
| Metacognition | ↑ | Monitoring and control of cognition (Flavell) |
| Free-Energy Principle | ↑ | Unified brain theory, surprise minimization (Friston) |
| Testing Effect | ↑ | Retrieval practice enhances learning (Karpicke & Roediger) |
| Neural Darwinism | ↑ | Selectionist brain development (Edelman) |

## Architecture Papers (COGNET)

Referenced in `architecture.md` — full details in [brain-behavior-foundations.md](brain-behavior-foundations.md):

| Principle | Paper | DOI / Link |
|-----------|-------|------------|
| Efficient coding | Nature Communications 2025 | [10.1038/s41467-025-58848-6](https://doi.org/10.1038/s41467-025-58848-6) |
| Unified RL mechanism | Nature Human Behaviour 2026 | [10.1038/s41562-025-02324-0](https://doi.org/10.1038/s41562-025-02324-0) |
| Multi-memory systems | Cognitive Science, HAMI 2025 | — |
| Active retrieval | Karpicke & Bjork | — |
| Prior knowledge integration | How People Learn (NRC) | — |
| Dual-system architecture | ICML 2025 | — |
| Offline consolidation | Bio-realistic Hippocampus 2025 | — |
| Metacognition | APA Top 20, Karpicke | — |
| Language as accelerator | OpenReview 2026 (ICLR 2026) | [https://openreview.net/forum?id=UxDu3RFuDV](https://openreview.net/forum?id=UxDu3RFuDV) |
| Individual latent states | Frontiers Neuroscience 2026 | — |

## Architecture Revision Plan

| File | Topic |
|------|-------|
| [architecture-revision-report.md](../history/architecture-revision-report.md) | 17-paper gap analysis → 15 revisions across 4 phases; preserves 57/57 architecture tests |
