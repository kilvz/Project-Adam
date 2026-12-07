# References — verified against the sources

Every citation in `architecture.md` was checked against the publisher record and,
where accessible, the paper's own text. This file records what each reference
actually says, which numeric constants are really in it, and the corrections
that were applied to the spec.

**Checked:** 2026-12-07. Methods: Crossref/DOI metadata, PubMed/Europe PMC
abstracts, and full texts where obtainable.

---

## 1. Corrected citation map

| Spec claim | Was attributed to | Actually in | Status |
|---|---|---|---|
| Value function shape (concave gains, convex losses, steeper losses) | Kahneman & Tversky 1979 | K&T 1979 | ✅ correct |
| α = 0.88, λ = 2.25 | Kahneman & Tversky 1979 | **Tversky & Kahneman 1992** | 🔧 corrected |
| w(p) = p^γ/(p^γ+(1−p)^γ)^(1/γ), γ = 0.65 | Kahneman & Tversky 1979 | **T&K 1992, eq. 6**; estimated γ = 0.61 (gains), δ = 0.69 (losses) | 🔧 corrected |
| Anchoring, availability, representativeness | Tversky & Kahneman 1974 | T&K 1974 | ✅ |
| Somatic markers bias choice; VMPFC; body state | Damasio 1996 | Damasio 1996 | ✅ |
| Somatic markers involve insula | Damasio 1996 | Not in the 1996 paper — see Bechara & Damasio 2005; Craig 2009 | 🔧 corrected |
| Four sources of self-efficacy | Bandura 1977 | Bandura 1977 (performance accomplishments, vicarious experience, verbal persuasion, physiological states) | ✅ (wording) |
| "Mastery experiences", "physiological and affective" | Bandura 1977 | **Bandura 1997** (book) | 🔧 corrected |
| PFC guided activation; bias signals gate task-relevant processing | Miller & Cohen 2001 | Miller & Cohen 2001 | ✅ |
| Explicit input/output gating formalism | Miller & Cohen 2001 | Braver & Cohen 2000; O'Reilly & Frank 2006 | 🔧 corrected |
| Expected free energy = pragmatic + epistemic value | Friston 2010 | **Friston et al. 2015** | 🔧 corrected |
| Variational free energy / surprise minimisation | Friston 2010 | Friston 2010 | ✅ |
| 7±2 capacity is about chunks | Miller 1956 | Miller 1956, pp. 92–93 | ✅ (capacity now ~4: Cowan 2001) |
| Variation / selection / reentry | Edelman 1987 | Edelman 1987 (book, Basic Books) | ✅ |
| Degeneracy | Edelman 1987 | Edelman & Gally 2001 | 🔧 added |
| Feeling of knowing | Flavell 1979 | **Hart 1965/1967** | 🔧 corrected |
| Tip-of-the-tongue | Flavell 1979 | **Brown & McNeill 1966** | 🔧 corrected |
| Metacognitive calibration | Flavell 1979 | **Nelson & Narens 1990**; Lichtenstein et al. 1982 | 🔧 corrected |
| Metacognitive knowledge / experiences / monitoring | Flavell 1979 | Flavell 1979 | ✅ |
| Retrieval practice strengthens learning | Karpicke & Roediger 2008 | Karpicke & Roediger 2008 | ✅ |
| Spaced repetition (expanding intervals) | Karpicke & Roediger 2008 | **Cepeda et al. 2006**; Ebbinghaus 1885 | 🔧 corrected |
| Place fields; hippocampus as a spatial map | O'Keefe & Dostrovsky 1971 | O'Keefe & Dostrovsky 1971 | ✅ |
| Place cells anchor landmarks in metric space | O'Keefe & Dostrovsky 1971 | **O'Keefe & Nadel 1978**; Moser et al. 2008 | 🔧 corrected |
| Grid cells: hexagonal fields, metric map, path integration | Moser et al. 2008 | Moser, Kropff & Moser 2008 | ✅ |
| Phonological loop, visuospatial sketchpad, central executive, rehearsal | Baddeley 1992 | Baddeley 1992 | ✅ |
| Episodic buffer | Baddeley 1992 | **Baddeley 2000** | 🔧 corrected |
| LTP in dentate gyrus / perforant path | Bliss & Lømo 1973 | Bliss & Lømo 1973 | ✅ |
| STDP (spike-timing asymmetry) | Bliss & Lømo 1973 | **Markram et al. 1997; Bi & Poo 1998** | 🔧 corrected |
| Hebbian co-activation rule | Hebb 1949 | Hebb 1949 (book, Wiley) | ✅ |
| "Cells that fire together, wire together" | Hebb 1949 | Not Hebb's wording — Shatz 1992; Löwel & Singer 1992 | 🔧 note |
| Reward prediction error / TD learning | *(uncited)* | **Schultz, Dayan & Montague 1997**; Sutton & Barto 1998 | ➕ added |

---

## 2. Full bibliography

### Prospect theory / decision

- Kahneman, D., & Tversky, A. (1979). Prospect theory: An analysis of decision under risk. *Econometrica, 47*(2), 263–291. doi:10.2307/1914185
- Tversky, A., & Kahneman, D. (1992). Advances in prospect theory: Cumulative representation of uncertainty. *Journal of Risk and Uncertainty, 5*(4), 297–323. doi:10.1007/BF00122574
- Tversky, A., & Kahneman, D. (1991). Loss aversion in riskless choice: A reference-dependent model. *Quarterly Journal of Economics, 106*(4), 1039–1061. doi:10.2307/2937956
- Tversky, A., & Kahneman, D. (1974). Judgment under uncertainty: Heuristics and biases. *Science, 185*(4157), 1124–1131. doi:10.1126/science.185.4157.1124
- Barberis, N. C. (2013). Thirty years of prospect theory in economics: A review and assessment. *Journal of Economic Perspectives, 27*(1), 173–196. doi:10.1257/jep.27.1.173

### Emotion, self-efficacy, prefrontal control

- Damasio, A. R. (1996). The somatic marker hypothesis and the possible functions of the prefrontal cortex. *Philosophical Transactions of the Royal Society B, 351*(1346), 1413–1420. doi:10.1098/rstb.1996.0125
- Bechara, A., & Damasio, A. R. (2005). The somatic marker hypothesis: A neural theory of economic decision. *Games and Economic Behavior, 52*(2), 336–372. doi:10.1016/j.geb.2004.06.010
- Craig, A. D. (2009). How do you feel — now? The anterior insula and human awareness. *Nature Reviews Neuroscience, 10*(1), 59–70. doi:10.1038/nrn2555
- Bandura, A. (1977). Self-efficacy: Toward a unifying theory of behavioral change. *Psychological Review, 84*(2), 191–215. doi:10.1037/0033-295X.84.2.191
- Bandura, A. (1997). *Self-Efficacy: The Exercise of Control.* New York: W. H. Freeman.
- Miller, E. K., & Cohen, J. D. (2001). An integrative theory of prefrontal cortex function. *Annual Review of Neuroscience, 24*, 167–202. doi:10.1146/annurev.neuro.24.1.167
- Braver, T. S., & Cohen, J. D. (2000). On the control of control: The role of dopamine in regulating prefrontal function and working memory. In *Control of Cognitive Processes: Attention and Performance XVIII* (pp. 713–737). MIT Press.

### Active inference / free energy

- Friston, K. (2010). The free-energy principle: A unified brain theory? *Nature Reviews Neuroscience, 11*(2), 127–138. doi:10.1038/nrn2787
- Friston, K., Rigoli, F., Ognibene, D., Mathys, C., Fitzgerald, T., & Pezzulo, G. (2015). Active inference and epistemic value. *Cognitive Neuroscience, 6*(4), 187–214. doi:10.1080/17588928.2015.1020053

### Memory

- Miller, G. A. (1956). The magical number seven, plus or minus two: Some limits on our capacity for processing information. *Psychological Review, 63*(2), 81–97. doi:10.1037/h0043158
- Cowan, N. (2001). The magical number 4 in short-term memory: A reconsideration of mental storage capacity. *Behavioral and Brain Sciences, 24*(1), 87–114. doi:10.1017/S0140525X01003922
- Baddeley, A. (1992). Working memory. *Science, 255*(5044), 556–559. doi:10.1126/science.1736359
- Baddeley, A. (2000). The episodic buffer: A new component of working memory? *Trends in Cognitive Sciences, 4*(11), 417–423. doi:10.1016/S1364-6613(00)01538-2
- Edelman, G. M. (1987). *Neural Darwinism: The Theory of Neuronal Group Selection.* New York: Basic Books. ISBN 0-465-04934-6
- Edelman, G. M., & Gally, J. A. (2001). Degeneracy and complexity in biological systems. *PNAS, 98*(24), 13763–13768. doi:10.1073/pnas.231499798
- Karpicke, J. D., & Roediger, H. L. (2008). The critical importance of retrieval for learning. *Science, 319*(5865), 966–968. doi:10.1126/science.1152408
- Cepeda, N. J., Pashler, H., Vul, E., Wixted, J. T., & Rohrer, D. (2006). Distributed practice in verbal recall tasks: A review and quantitative synthesis. *Psychological Bulletin, 132*(3), 354–380. doi:10.1037/0033-2909.132.3.354
- Roediger, H. L., & Karpicke, J. D. (2006). Test-enhanced learning: Taking memory tests improves long-term retention. *Psychological Science, 17*(3), 249–255. doi:10.1111/j.1467-9280.2006.01693.x

### Metacognition

- Flavell, J. H. (1979). Metacognition and cognitive monitoring: A new area of cognitive–developmental inquiry. *American Psychologist, 34*(10), 906–911. doi:10.1037/0003-066X.34.10.906
- Hart, J. T. (1965). Memory and the memory-monitoring process. *Journal of Verbal Learning and Verbal Behavior, 6*(5), 685–691. doi:10.1016/S0022-5371(67)80072-0
- Brown, R., & McNeill, D. (1966). The "tip of the tongue" phenomenon. *Journal of Verbal Learning and Verbal Behavior, 5*(4), 325–337. doi:10.1016/S0022-5371(66)80040-6
- Nelson, T. O., & Narens, L. (1990). Metamemory: A theoretical framework and new findings. *Psychology of Learning and Motivation, 26*, 125–173. doi:10.1016/S0079-7421(08)60053-5

### Spatial cognition

- O'Keefe, J., & Dostrovsky, J. (1971). The hippocampus as a spatial map. Preliminary evidence from unit activity in the freely-moving rat. *Brain Research, 34*(1), 171–175. doi:10.1016/0006-8993(71)90358-1
- O'Keefe, J., & Nadel, L. (1978). *The Hippocampus as a Cognitive Map.* Oxford: Clarendon Press.
- Moser, E. I., Kropff, E., & Moser, M.-B. (2008). Place cells, grid cells, and the brain's spatial representation system. *Annual Review of Neuroscience, 31*, 69–89. doi:10.1146/annurev.neuro.31.061307.090723

### Plasticity and reward learning

- Hebb, D. O. (1949). *The Organization of Behavior: A Neuropsychological Theory.* New York: Wiley.
- Bliss, T. V. P., & Lømo, T. (1973). Long-lasting potentiation of synaptic transmission in the dentate area of the anaesthetized rabbit following stimulation of the perforant path. *Journal of Physiology, 232*(2), 331–356. doi:10.1113/jphysiol.1973.sp010273
- Markram, H., Lübke, J., Frotscher, M., & Sakmann, B. (1997). Regulation of synaptic efficacy by coincidence of postsynaptic APs and EPSPs. *Science, 275*(5297), 213–215. doi:10.1126/science.275.5297.213
- Bi, G.-Q., & Poo, M.-M. (1998). Synaptic modifications in cultured hippocampal neurons: Dependence on spike timing, synaptic strength, and postsynaptic cell type. *Journal of Neuroscience, 18*(24), 10464–10472. doi:10.1523/JNEUROSCI.18-24-10464.1998
- Schultz, W., Dayan, P., & Montague, P. R. (1997). A neural substrate of prediction and reward. *Science, 275*(5306), 1593–1599. doi:10.1126/science.275.5306.1593
- Sutton, R. S., & Barto, A. G. (1998). *Reinforcement Learning: An Introduction.* MIT Press.

---

## 3. What the implementation uses vs. what the papers support

The spec is a *design document*, not a claim that the model reproduces the
literature. Three distinctions are worth keeping explicit:

1. **Parameters.** α = 0.88 and λ = 2.25 are the medians estimated by
   Tversky & Kahneman (1992). γ = 0.65 in the code is a rounded value between
   their 0.61 (gains) and 0.69 (losses); it is not a published point estimate.
2. **Mechanism.** The code implements the *equations* (prospect value,
   probability weighting, eligibility traces, Hebbian/STDP updates), not the
   biological substrate. "Grid cells" here are an analytic hexagonal code, not
   learned entorhinal cells; "dopamine" is never modelled.
3. **Phenomena.** Claims such as "loss-averse learning" or "calibrated
   confidence" are properties of the equations given a meaningful reward
   signal. They are tested in `tests/test_behavioral_conformance.py` at the
   level of the equations, not against human behavioural data.


---

## 4. Mechanism fidelity (after the wiring audit)

The equation-level comparison between the implemented mechanisms and the papers
is maintained in [`WIRING_AUDIT.md`](WIRING_AUDIT.md#4-journal-fidelity-of-the-repaired-links).
Two items are explicitly contested rather than "done":

- **EFE sign (resolved).** `G = -pragmatic - epistemic` per Friston et al.
  (2015); `world_model.efe` was corrected from `+KL` to `-KL`. The earlier
  version rewarded uncertainty. Covered by a conformance test.
- **STDP.** `diffmemory._stdp_update` now applies an asymmetric window over the
  last `stdp_window` pattern steps (LTP `pre_{t-k}·post_t`, LTD
  `post_{t-k}·pre_t`, both decaying with `exp(-k/τ)`). It is temporal-order
  plasticity, not a spike-train simulation.

Everything else (TD(λ), prospect value and weighting, Hebbian update, somatic
markers, self-efficacy, spacing, calibration, WM buffers) is faithful at the
equation level.
