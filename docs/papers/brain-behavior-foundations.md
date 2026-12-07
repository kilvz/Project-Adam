# Brain & Behavior — Verified Research Papers

Foundational peer-reviewed papers on human brain function, cognition, learning, memory, decision-making, and behavior. All DOIs verified against publisher databases.

> Canonical, claim-level bibliography: [`../references.md`](../references.md).
> Where this file and `references.md` disagree, `references.md` wins.

---

## 1. Learning & Memory Systems

### Complementary Learning Systems (Hippocampus ↔ Neocortex)

**McClelland, J. L., McNaughton, B. L., & O'Reilly, R. C. (1995).** Why there are complementary learning systems in the hippocampus and neocortex: Insights from the successes and failures of connectionist models of learning and memory. *Psychological Review*, 102(3), 419–457.

- **DOI:** [10.1037/0033-295X.102.3.419](https://doi.org/10.1037/0033-295X.102.3.419)
- **PubMed:** 7624455
- **Core claim:** The hippocampus enables rapid encoding of new experiences without disrupting structured neocortical knowledge. Offline replay interleaves new memories into neocortex slowly. Explains graded retrograde amnesia.
- **Citation count:** >10,000
- **Relevance to Adam:** Architectural basis for EpisodicMemory (rapid storage) + SemanticMemory/WorldModel (slow consolidation). The 6-step consolidator cycle directly implements this theory.

### Memory Systems of the Brain

**Squire, L. R. (2004).** Memory systems of the brain: A brief history and current perspective. *Neurobiology of Learning and Memory*, 82(3), 171–177.

- **DOI:** [10.1016/j.nlm.2004.06.005](https://doi.org/10.1016/j.nlm.2004.06.005)
- **PubMed:** 15464402
- **Core claim:** Memory is not unitary — composed of multiple dissociable systems: declarative (hippocampus-mediated, conscious) vs. nondeclarative (procedural, priming, conditioning — unconscious). Traces the shift from dichotomies to a multiple-systems view grounded in biology.
- **Relevance to Adam:** Justifies Separation of EpisodicMemory, SemanticMemory, ProceduralMemory, and SpatialMemory as distinct components with different neural substrates.

### Long-Term Potentiation — The Synaptic Basis of Memory

**Bliss, T. V. P., & Lømo, T. (1973).** Long-lasting potentiation of synaptic transmission in the dentate area of the anaesthetized rabbit following stimulation of the perforant path. *The Journal of Physiology*, 232(2), 331–356.

- **DOI:** [10.1113/jphysiol.1973.sp010273](https://doi.org/10.1113/jphysiol.1973.sp010273)
- **PubMed:** 4727084
- **Core claim:** High-frequency stimulation of perforant path fibers produces long-lasting (>10 hr) increase in synaptic efficiency in the dentate gyrus. The first demonstration of LTP — the leading cellular model of memory formation.
- **Relevance to Adam:** Biological justification for Hebbian/plasticity-based learning in DiffMemory and TDCore. LTP is the empirical basis for "memories = synaptic weight changes."

### Place Cells, Grid Cells, and Spatial Representation

**O'Keefe, J., & Dostrovsky, J. (1971).** The hippocampus as a spatial map. Preliminary evidence from unit activity in the freely-moving rat. *Brain Research*, 34(1), 171–175.

- **DOI:** [10.1016/0006-8993(71)90358-1](https://doi.org/10.1016/0006-8993(71)90358-1)
- **PubMed:** 5124915
- **Core claim:** Hippocampal neurons ("place cells") fire selectively when the rat occupies specific locations. The hippocampus provides a cognitive (spatial) map of the environment.
- **Nobel Prize:** John O'Keefe (2014, shared with Mosers)

**Moser, E. I., Kropff, E., & Moser, M.-B. (2008).** Place cells, grid cells, and the brain's spatial representation system. *Annual Review of Neuroscience*, 31, 69–89.

- **DOI:** [10.1146/annurev.neuro.31.061307.090723](https://doi.org/10.1146/annurev.neuro.31.061307.090723)
- **PubMed:** 18284371
- **Core claim:** Entorhinal grid cells provide a path-integration-based metric system (triangular tiling of space) that feeds into hippocampal place cells. Together they form the brain's spatial representation circuit.
- **Nobel Prize:** May-Britt Moser, Edvard Moser (2014, shared with O'Keefe)
- **Relevance to Adam:** Neural basis for SpatialMemory component and its relation to EpisodicMemory. Grid cells = path integration (self-motion update), place cells = landmark-anchored map.

### Working Memory

**Baddeley, A. D. (1992).** Working memory. *Science*, 255(5044), 556–559.

- **DOI:** [10.1126/science.1736359](https://doi.org/10.1126/science.1736359)
- **PubMed:** 1736359
- **Core claim:** Working memory is not a unitary short-term store but a multi-component system: central executive + phonological loop + visuospatial sketchpad + episodic buffer. Each component has limited capacity and specialized function.
- **Relevance to Adam:** Justifies WorkingMemory as a bounded buffer with goal/hypothesis tracking, distinct from EpisodicMemory. The central executive maps to MetacognitiveController's gating role.

**Miller, G. A. (1956).** The magical number seven, plus or minus two: Some limits on our capacity for processing information. *Psychological Review*, 63(2), 81–97.

- **DOI:** [10.1037/h0043158](https://doi.org/10.1037/h0043158)
- **PubMed:** (classic, pre-PubMed)
- **Core claim:** Human information processing capacity is limited to ~7 ± 2 chunks. This applies to absolute judgment, immediate memory span, and attention.
- **Relevance to Adam:** Provides the capacity-boundary rationale for WorkingMemory's max_entries limit (typically 7-10) and the need for eviction/pruning.

### Hebbian Learning / Cell Assembly

**Hebb, D. O. (1949).** *The Organization of Behavior: A Neuropsychological Theory*. New York: Wiley. (Chapter 4, "The first stage of perception: growth of the assembly")

- **No DOI** (pre-digital era)
- **Core claim:** "Cells that fire together, wire together." Synaptic efficacy increases when the presynaptic cell repeatedly and persistently takes part in firing the postsynaptic cell. Cell assemblies form the neural basis of concepts and memories.
- **Relevance to Adam:** Foundational principle for all learning algorithms in Adam — DiffMemory (weight updates via surprise-gated Hebbian-like plasticity), SFL (Q-learning adjusts connection weights), TDCore (TD error drives synaptic updates).

---

## 2. Reinforcement Learning & Reward

### Dopamine and Reward Prediction Error

**Schultz, W., Dayan, P., & Montague, P. R. (1997).** A neural substrate of prediction and reward. *Science*, 275(5306), 1593–1599.

- **DOI:** [10.1126/science.275.5306.1593](https://doi.org/10.1126/science.275.5306.1593)
- **PubMed:** 9054347
- **Core claim:** Midbrain dopamine neurons encode a reward prediction error signal — they fire for unexpected rewards, are depressed by omitted expected rewards, and transfer their response to reward-predicting stimuli. This exactly matches the temporal-difference (TD) error from reinforcement learning theory.
- **Citation count:** >14,000
- **Relevance to Adam:** The neurobiological basis for TDCore (TD error = RPE), SFL (Q-learning as dopamine-modulated S-R learning), and the entire reward-processing pipeline. The reason `rpe` is the central learning signal broadcast across all components.

---

## 3. Decision-Making & Behavior

### Prospect Theory

**Kahneman, D., & Tversky, A. (1979).** Prospect theory: An analysis of decision under risk. *Econometrica*, 47(2), 263–291.

- **DOI:** [10.2307/1914185](https://doi.org/10.2307/1914185)
- **JSTOR:** 1914185
- **Core claim:** People do not evaluate outcomes as final wealth states but as gains/losses relative to a reference point. The value function is concave for gains, convex for losses, and steeper for losses (loss aversion). Probabilities are replaced by decision weights that overweight small probabilities.
- **Nobel Prize:** Daniel Kahneman (2002)
- **Citation count:** >40,000
- **Relevance to Adam:** Behavioral foundation for asymmetric reward processing (negative RPEs weighted more heavily than positive), reference-point framing in user modeling (profiles store "avg_sentiment" as anchor), and risk-sensitive exploration in MetacognitiveController.

### Heuristics and Biases

**Tversky, A., & Kahneman, D. (1974).** Judgment under uncertainty: Heuristics and biases. *Science*, 185(4157), 1124–1131.

- **DOI:** [10.1126/science.185.4157.1124](https://doi.org/10.1126/science.185.4157.1124)
- **PubMed:** 17835457
- **Core claim:** People rely on a limited number of heuristic principles (representativeness, availability, anchoring) to reduce complex judgment tasks to simpler operations. These heuristics are efficient but lead to systematic and predictable biases.
- **Citation count:** >35,000
- **Relevance to Adam:** Justifies bounded-rationality modeling — agents should not be perfect Bayesians but use heuristic approximations. ActionSelector's rule weighting, MetacognitiveController's policy (learned + rule mixing), and semantic retrieval's approximation are all "rational" in the bounded sense.

### Somatic Marker Hypothesis

**Damasio, A. R. (1996).** The somatic marker hypothesis and the possible functions of the prefrontal cortex. *Philosophical Transactions of the Royal Society B*, 351(1346), 1413–1420.

- **DOI:** [10.1098/rstb.1996.0125](https://doi.org/10.1098/rstb.1996.0125)
- **PubMed:** 8941953
- **Core claim:** Emotional ("somatic") signals from the body guide decision-making, especially under uncertainty. Ventromedial prefrontal cortex integrates these bioregulatory signals to bias option selection. Damage to this region impairs real-world decisions while sparing cold logic.
- **Relevance to Adam:** Biological basis for using affective/sentiment signals in decision-making. Profiles store `avg_sentiment` as a "somatic marker" proxy; ActionSelector weights rules partially by affective history; `reward` carries hedonic valence.

### Self-Efficacy

**Bandura, A. (1977).** Self-efficacy: Toward a unifying theory of behavioral change. *Psychological Review*, 84(2), 191–215.

- **DOI:** [10.1037/0033-295X.84.2.191](https://doi.org/10.1037/0033-295X.84.2.191)
- **PubMed:** (classic)
- **Core claim:** Expectations of personal efficacy (belief in one's capability to execute required actions) determine whether coping behavior is initiated, how much effort is sustained, and how long it persists in the face of obstacles. Four sources: performance accomplishments, vicarious experience, verbal persuasion, physiological states.
- **Relevance to Adam:** MetacognitiveController's confidence estimation maps directly to self-efficacy. The `should_explore()` gating — low confidence → explore — mirrors Bandura's finding that low self-efficacy increases exploratory/search behavior.

---

## 4. Cognitive Control & Executive Function

### Prefrontal Cortex and Guided Activation

**Miller, E. K., & Cohen, J. D. (2001).** An integrative theory of prefrontal cortex function. *Annual Review of Neuroscience*, 24, 167–202.

- **DOI:** [10.1146/annurev.neuro.24.1.167](https://doi.org/10.1146/annurev.neuro.24.1.167)
- **Core claim:** Cognitive control arises from active maintenance of goal/relevant patterns in PFC. These patterns provide "bias signals" to posterior cortex, guiding the flow of activity along task-appropriate pathways. PFC is not a homunculus but a specialized system for maintaining context-appropriate mappings.
- **Citation count:** >10,000
- **Relevance to Adam:** Directly informs MetacognitiveController's design — the "policy network" that maintains goals/context and biases action selection. ActionSelector's rule gating is a computational analog of PFC bias signals. WorkingMemory.set_goal() is the explicit goal-maintenance operation.

---

## 5. Metacognition

**Flavell, J. H. (1979).** Metacognition and cognitive monitoring: A new area of cognitive-developmental inquiry. *American Psychologist*, 34(10), 906–911.

- **DOI:** [10.1037/0003-066X.34.10.906](https://doi.org/10.1037/0003-066X.34.10.906)
- **PubMed:** 27409075
- **Core claim:** Metacognition consists of (a) metacognitive knowledge — stored beliefs about persons, tasks, and strategies; and (b) metacognitive experiences — conscious feelings about the ongoing cognitive enterprise (e.g., feeling of knowing, feeling of difficulty). Children are limited in both.
- **Citation count:** >20,000
- **Relevance to Adam:** Foundational paper for MetacognitiveController. The five metacognitive actions (EXPLORE, STOP_AND_THINK, ASK_FOR_HELP, REPLAY, SWITCH_STRATEGY) map to Flavell's "metacognitive experiences" — monitoring and regulating cognition. Note: "feeling of knowing" as a named paradigm is Hart (1965); tip-of-the-tongue is Brown & McNeill (1966); calibration is Nelson & Narens (1990). See `docs/references.md`.

---

## 6. Predictive Coding & Free Energy Principle

**Friston, K. (2010).** The free-energy principle: A unified brain theory? *Nature Reviews Neuroscience*, 11(2), 127–138.

- **DOI:** [10.1038/nrn2787](https://doi.org/10.1038/nrn2787)
- **PubMed:** 20068583
- **Core claim:** The brain minimizes free energy (a bound on surprise) through action and perception. Perception = updating internal generative models to better predict sensory input. Action = sampling the environment to make sensations match predictions. Multiple brain theories (neural Darwinism, predictive coding, optimal control) can be unified under this single optimization principle.
- **Citation count:** >10,000
- **Relevance to Adam:** The free-energy framework explains why surprise/RPE is the central learning signal. Expected free energy (the pragmatic + epistemic objective used by the ActionSelector) is formalised in Friston et al. (2015), not in this 2010 review. DiffMemory's surprise-gated storage, SFL's curiosity-driven exploration, WorldModel's prediction-error-driven updates, and MetacognitiveController's `should_explore()` all instantiate free-energy minimization.

---

## 7. Active Retrieval & Testing Effect

**Karpicke, J. D., & Roediger, H. L. (2008).** The critical importance of retrieval for learning. *Science*, 319(5865), 966–968.

- **DOI:** [10.1126/science.1152408](https://doi.org/10.1126/science.1152408)
- **PubMed:** 18276889
- **Core claim:** Repeated retrieval practice (testing) produces superior long-term retention compared to repeated study, even without feedback. Students who repeatedly studied but never retrieved forgot ~50% more than those who retrieved.
- **Relevance to Adam:** Basis for ACTIVE_RETRIEVAL principle. Consolidator's replay step implements retrieval practice — re-exposing the agent to past episodes strengthens the memory trace. The REPLAY metacognitive action operationalizes this.

---

## 8. Neural Darwinism / Selectionist Brain Theory

**Edelman, G. M. (1987).** *Neural Darwinism: The Theory of Neuronal Group Selection*. New York: Basic Books.

- **ISBN:** 978-0465049349
- **Core claim:** Brain development and learning proceed through selection (not instruction). Variability in neuronal groups is generated epigenetically; experience selects the most adaptive groups and strengthens their connections. Three tenets: developmental selection, experiential selection, reentrant mapping.
- **Nobel Prize:** Gerald Edelman (1972, Immunology — theoretical biology implications)
- **Relevance to Adam:** The theoretical basis for competitive learning in DiffMemory (pattern selection via momentum and pruning), SFL (action selection via Q-value competition, temperature parameter controls exploration/exploitation), and the emergent specialization of cognitive modules.

---

## 9. Efficient Coding in Reinforcement Learning

**Fang, Z., & Sims, C. R. (2025).** Humans learn generalizable representations through efficient coding. *Nature Communications*, 16, 3989.

- **DOI:** [10.1038/s41467-025-58848-6](https://doi.org/10.1038/s41467-025-58848-6)
- **Core claim:** Augmenting classical RL with efficient coding (maximizing reward using simplest necessary representations) enables generalization. Agents compress stimuli into compact latent states, forming the basis for transfer learning. Formalized as `max E[reward] - λ·I(S;Z)`.
- **Relevance to Adam:** Directly justifies Principle 1 (Efficient coding) in the architecture. Maps to SensoryEncoders' rate-distortion objective `L_enc = E[reward] - β·I(X;Z)` and the efficient coding loss in the Learning Engine.

## 10. Memory Shapes Reward Learning

**Eckstein, M. K., Summerfield, C., Daw, N. D., & Miller, K. J. (2026).** Hybrid neural–cognitive models reveal how memory shapes human reward learning. *Nature Human Behaviour*, 10, 972–987.

- **DOI:** [10.1038/s41562-025-02324-0](https://doi.org/10.1038/s41562-025-02324-0)
- **Core claim:** Human reward learning requires independent, flexible memory variables beyond scalar Q-values. Hybrid neural–cognitive models show that rich representations of the past — not just incremental TD updates — are necessary. Memory variables modulate both decision and update processes.
- **Relevance to Adam:** Justifies the architecture's multi-memory approach (WM + episodic + semantic + DiffMemory) working in concert with TD learning. The finding that memory variables track complex histories over multiple timescales maps to WorkingMemory's multi-buffer architecture and DiffMemory's surprise-gated pattern storage.

## 11. Language as Social Learning Accelerator

**Colas, C., Mills, T., Prystawski, B., Tessler, M. H., Goodman, N., Andreas, J., & Tenenbaum, J. B. (2026).** Language and Experience: A Computational Model of Social Learning in Complex Tasks. *ICLR 2026*.

- **OpenReview:** [https://openreview.net/forum?id=UxDu3RFuDV](https://openreview.net/forum?id=UxDu3RFuDV)
- **Core claim:** Linguistic guidance from others is integrated with direct experience via joint probabilistic inference over world models. Language shapes exploration, accelerates learning, and enables cross-embodiment knowledge transfer. Demonstrated across 10 video games with human and model participants.
- **Relevance to Adam:** Directly supports Principle 9 (Language as accelerator). Maps to LanguageInterface's dual use of LLM for generation + world model evidence, self-talk for metacognitive reasoning, and the Bayesian world model that treats language as evidence alongside experience.

---

## Index by Adam Component

| Component | Key Papers |
|-----------|-----------|
| **SensoryEncoders** | Edelman (1987) — selectionist development; Friston (2010) — predictive coding of sensory input |
| **WorkingMemory** | Baddeley (1992); Miller (1956); Miller & Cohen (2001) |
| **EpisodicMemory** | McClelland et al. (1995); Squire (2004); O'Keefe & Dostrovsky (1971); Bliss & Lømo (1973) |
| **SemanticMemory** | McClelland et al. (1995) — slow neocortical learning; Squire (2004) — declarative memory |
| **ProceduralMemory** | Squire (2004) — nondeclarative; Schultz et al. (1997) — dopamine-gated skill learning |
| **SpatialMemory** | O'Keefe & Dostrovsky (1971); Moser et al. (2008) |
| **DiffMemory** | Hebb (1949); Bliss & Lømo (1973); Edelman (1987); Friston (2010) |
| **TDCore (RLCore)** | Schultz et al. (1997) — dopamine = TD error; Tversky & Kahneman (1992) — α=0.88, λ=2.25 (shape: Kahneman & Tversky 1979) |
| **SFL** | Schultz et al. (1997) — Q-learning parallels dopamine; Friston (2010) — curiosity as free-energy minimization |
| **WorldModel** | Friston (2010) — generative models; McClelland et al. (1995) — structured neocortical knowledge |
| **MetacognitiveController** | Flavell (1979); Bandura (1977); Miller & Cohen (2001) |
| **ActionSelector** | Miller & Cohen (2001) — PFC bias signals; Damasio (1996) — somatic marker biasing |
| **Consolidator** | McClelland et al. (1995) — offline replay; Karpicke & Roediger (2008) — retrieval practice |
| **Persona** | Bandura (1977) — self-concept; Damasio (1996) — embodied identity |
| **All components** | Friston (2010) — free-energy principle unifies perception, action, and learning |
