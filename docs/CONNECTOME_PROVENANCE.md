# Connectome provenance (handcrafted, literature-inspired)

The connectome in `brain_sim/connectome_data.py` is intentionally *compact* and *handcrafted*.
It is **not** a data-derived full connectome; it encodes a small set of **anxiety-relevant circuit motifs**
that are commonly discussed in the human/rodent literature (amygdala–PFC/ACC regulation, BNST sustained anxiety,
HPA/neuromodulator influences, etc.).

## How to interpret the edges

Each directed edge should be read as:

> "When population **A** spikes, it can influence population **B** with some effective weight and delay, and the simulator
> can stochastically instantiate many individual synapses consistent with that motif."

We keep the edge set small so that the simulator stays fast, testable, and pedagogically interpretable.

## Edge groups + motivating sources

The code maintains a machine-readable mapping `CONNECTOME_EDGE_GROUPS`.
Below is the human-readable version.

### 1) Amygdala core microcircuit

**Motif:** LA/BLA interactions and inhibitory gating through a CeA-like inhibitory population.

Edges:
- LA_E → BLA_E
- LA_E → CeA_I
- BLA_E → CeA_I

Motivation:
- Altered amygdala–prefrontal connectivity is widely reported in anxiety disorders, and amygdala subnuclei are often
  modeled as an excitatory "drive" plus inhibitory gating for outputs.

### 2) PFC/ACC regulation of threat processing

**Motif:** vmPFC/mPFC/ACC involvement in threat appraisal and (imperfect) top-down regulation.

Edges (subset):
- Amygdala → PFC/ACC: LA_E → vmPFC_E, BLA_E → mPFC_E, BLA_E → dACC_E
- PFC → limbic: vmPFC_E → LA_E/BLA_E/CeA_I, mPFC_E → BLA_E/CeA_I
- ACC ↔ PFC: dACC_E → vmPFC_E/mPFC_E

### 3) BNST sustained anxiety / anxious anticipation

**Motif:** BNST as a sustained anxiety hub that interacts with amygdala circuitry.

Edges:
- vmPFC_E → aBNST_E
- aBNST_E → CeA_I
- pBNST_E → CeA_I

### 4) Hippocampus contextual modulation

**Motif:** Minimal trisynaptic loop (DG→CA3→CA1) and outputs to PFC and amygdala.

Edges:
- DG_E → CA3_E → CA1_E → Subiculum_E
- CA1_E → mPFC_E
- Subiculum_E → vmPFC_E/BLA_E

### 5) Insula → appraisal

**Motif:** Interoceptive cortex (insula) contributing to appraisal via vmPFC.

Edges:
- AI_E → PI_E
- AI_E → vmPFC_E
- PI_E → vmPFC_E

### 6) PAG defensive output sketch

**Motif:** A tiny defensive-output chain with inhibitory influence on the "amygdala output gate".

Edges:
- dPAG_E → vlPAG_E/lPAG_E
- vlPAG_E/lPAG_E → CeA_I

## Primary references (high-level)

The goal is *motif-level motivation* rather than one-to-one anatomical fidelity.
Below are a few widely-cited anchors you can reference when describing the motifs:

- Shin LM, Rauch SL, Pitman RK (2006). *Amygdala, medial prefrontal cortex, and hippocampal function in PTSD* (review).
- Kim MJ et al. (2011). *Anxiety dissociates dorsal and ventral medial prefrontal cortex functional connectivity with the amygdala at rest*.
- Davis M, Walker DL, Miles L, Grillon C (2010). *Phasic vs sustained fear in rats and humans: role of the extended amygdala (BNST)*.
- Sara SJ (2012). *The locus coeruleus mediates cognition through arousal* (LC–NE).

Additional (used in `brain_sim/connectome_data.py` citation keys):

- Gold AL, Morey RA, McCarthy G (2015). *Amygdala–Prefrontal Cortex Functional Connectivity During Threat-Induced Anxiety and Goal Distraction*. Biological Psychiatry 77(4):394–403. doi:10.1016/j.biopsych.2014.03.030.
- Kredlow MA, Fenster RJ, Laurent ES, Ressler KJ, Phelps EA (2022). *Prefrontal cortex, amygdala, and threat processing: implications for PTSD*. Neuropsychopharmacology 47:247–259. doi:10.1038/s41386-021-01155-7.
- Xie M, Xiong Y, Wang H (2024). *The regulative role and mechanism of BNST in anxiety disorder*. Frontiers in Psychiatry. doi:10.3389/fpsyt.2024.1437476.
- Ross JA, Van Bockstaele EJ (2021). *The Locus Coeruleus–Norepinephrine System in Stress and Arousal: Unraveling Historical, Current, and Future Perspectives*. Frontiers in Psychiatry 12:601519. doi:10.3389/fpsyt.2020.601519.
- Ariño-Braña P, Zareba MR, Ibáñez Montolio M, Visser M, Picó-Pérez M (2025). *Influence of the HPA Axis on Anxiety-Related Processes: An RDoC Overview Considering Their Neural Correlates*. Current Psychiatry Reports 27:593–611. doi:10.1007/s11920-025-01633-5.

> Note: The neuromodulator/HPA references primarily justify the **state variables and modulation hooks**
> in `neuromodulator.py`, not specific anatomical edges.
