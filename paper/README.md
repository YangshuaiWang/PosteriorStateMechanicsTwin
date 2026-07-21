# CMAME Story README

This README records the manuscript's central story and should guide all further polishing in this
conversation. The manuscript is not just another UQ method for mechanics PDEs. It should be presented as a
computational-mechanics digital-twin paper whose core idea is an online posterior-state formulation.

## Core Meaning

For mechanics digital twins, uncertainty quantification should not only report error bars after a
simulation. It should make sparse sensor data actionable for full-field engineering decisions.

The central concept is:

> The field posterior is the computational state through which sparse sensors become full-field
> engineering decisions.

The paper proposes an online posterior-state mechanics twin: a digital twin whose recursive online state is
not a point estimate, sensor state, or low-dimensional filter state, but a propagated PDE/FEM field
posterior.

This is the meaning we must keep visible throughout the paper.

## One-Sentence Claim

The contribution is a posterior-state mechanics twin whose structured interface covariance is selected
from sensor innovations and transported in low-rank form, allowing a calibrated PDE/FEM field posterior to
remain the online state across time blocks.

## Chinese Version Of The Story

本文不是给力学 PDE 简单叠加一个不确定性模块，而是把可传播的 PDE/FEM 场后验定义为
数字孪生的在线状态。其关键机制是利用调试阶段的传感器创新量选择结构化界面协方差，并以
低秩形式在时间块之间传递，使稀疏传感数据能够持续支持全场预测、监测、门控和风险判断。

## What Is New

Do not claim that digital twins, PDE UQ, Kalman filtering, QR updates, Bayesian inverse problems, or
random-feature PDE solvers are new by themselves.

The new point is the covariance-transport mechanism for mechanics digital twins:

- A PDE/FEM field posterior is carried as the online state of the twin.
- A low-rank spatial kernel plus a positive diagonal floor represents interface discrepancy.
- Covariance amplitude, length scale and rank are selected from commissioning sensor innovations.
- An information-equivalent inverse-square-root action avoids dense interface factorisation.
- QR and rank-one Gaussian updates are established implementation tools, not novelty claims.
- Full-field risk, gating and anomaly decisions are read from the propagated posterior.

The contribution is therefore a testable modelling and computational claim: structured uncertainty can be
selected without reference fields, transported between representations and used as the operating state of
the mechanics twin.

## Why It Matters

The engineering and mechanics motivation should always be explicit:

- Engineering sensors are sparse, but decisions are full-field: hot spots, stiffness loss, damage alarms,
  max-temperature risk and unobserved-region uncertainty.
- A point reconstruction is not enough because it cannot tell where the twin is uncertain or when data
  should be distrusted.
- A monitor detached from field uncertainty is not enough because it does not say how an anomaly affects
  the mechanics field.
- A batch UQ calculation is not enough for online twins because streaming data must update the posterior
  cheaply and recursively.

The paper's answer is to make the propagated field posterior the single object used for inference,
calibration, monitoring and decisions.

## Evidence To Emphasize

Numerical experiments should be described as evidence for the central claim, not as a list of independent
benchmarks.

The most important evidence is:

- Mechanism effect: a controlled ten-block study selects covariance candidates from three commissioning
  realisations and evaluates them on 30 independent held-out realisations.
- Statistical effect: structured transport attains 0.949 coverage at nominal 95%, NLPD -3.973, relative
  field error 0.0141 and innovation standard deviation 0.994.
- Computational effect: at 1024 interface nodes, low-rank transport is 18 times faster and stores 32 times
  less interface data than dense whitening while preserving Gaussian information.
- Engineering effect: sparse sensors produce full-field posterior maps, hot-spot and stiffness-loss
  alarms, gating decisions and exceedance-risk maps.
- Scope effect: heat and chip studies establish operation, 3D FEM establishes mechanics relevance, and
  nonlinear continuum profiling remains a separate supplementary extension.

The strongest ablation message is:

> Mean-only handoff can make faults undetectable; covariance propagation is therefore an engineering
> monitoring mechanism, not just a UQ nicety.

## CMAME Positioning

The manuscript should read as a CMAME computational-methods paper, not a generic digital-twin application.

CMAME story:

1. Engineering mechanics twins need online full-field decisions from sparse sensors.
2. This requires the twin to carry a field posterior, not only a state estimate or point field.
3. A structured interface covariance represents correlated field discrepancy between blocks.
4. Sensor innovations select its scale, length and rank without reference fields.
5. Low-rank whitening transports the same Gaussian information without dense factorisation.
6. Thermal and 3D FEM studies test operation; nonlinear extensions are outside the exact claim.

Always connect numerical methods back to mechanics service:

- QR is for stable field posterior computation.
- Rank-one updates are for streaming sensor assimilation.
- Structured interface covariance is for preventing misspecified engineering uncertainty.
- Innovation gating is for protecting the mechanics field from bad data.
- FEM/modal bases are for making the formulation relevant to mechanics, not only heat-equation toys.

## Preferred Key Phrases

Use these phrases consistently:

- online posterior-state mechanics twin
- propagated PDE/FEM field posterior
- innovation-calibrated structured covariance transport
- information-equivalent low-rank handoff
- field posterior as the online twin state
- sparse sensors to full-field engineering decisions
- UQ as an operating state, not a post-processing diagnostic
- one posterior, one innovation, multiple online functions
- covariance propagation as a monitoring mechanism
- ensemble-free and training-free online update

## Phrases To Avoid Or De-Emphasize

Avoid letting the paper sound like:

- a generic digital-twin platform;
- a generic PDE UQ paper;
- a random-feature solver paper;
- a Kalman-filter identity paper;
- a benchmark collection;
- a claim of universal nonlinear mechanics capability.

Do not overclaim:

- The method is not a global closed-form solver for arbitrary nonlinear PDEs.
- The method is not validated as an operational contact or inelastic mechanics twin.
- The generic residual-feature path has limitations and should remain a scope boundary.
- Real field-level structural validation remains future work.

## Section-Level Guidance

### Abstract

Open with the engineering reason: online mechanics twins need field uncertainty, not only point
reconstruction. State the concept: field posterior as online twin state. Then give the computational form
and evidence.

### Introduction

The first page must answer:

> Why does an engineering mechanics twin need a propagated field posterior?

The literature review should locate the unresolved block-interface problem: transferring a calibrated field
distribution between PDE/FEM representations without dense factorisation or reference fields.

### Method

Start from the object being carried online: a Gaussian posterior over a field representation. All algebra
should be read as enabling this object to be updated, propagated and queried.

### Properties

The theory should justify the online posterior-state claim:

- batch-recursive equivalence;
- positive-definite covariance propagation;
- prequential calibration;
- FEM modal interpretation;
- local nonlinear scope.

### Results

Each numerical subsection should answer how the field posterior helps engineering twin operation:

- Does it reconstruct the full field from sparse sensors?
- Does it calibrate parameters?
- Does it maintain calibrated uncertainty?
- Does covariance propagation matter?
- Does the innovation detect bad data or model departure?
- Does the posterior support risk or damage decisions?

### Conclusion

End by returning to the core meaning:

> When mechanics are identifiable through the chosen representation, the propagated field posterior is a
> practical online state: it gives reconstruction, uncertainty, calibration, monitoring and risk assessment
> in one computable object.

## Editing Rule For This Conversation

All further polishing in this conversation should preserve and strengthen this story. If a sentence,
paragraph, figure caption or table does not support the posterior-state mechanics-twin narrative, revise it
or remove it.

## Polishing Standards Learned From Title And Abstract

Use these standards for chapter-by-chapter polishing.

### 1. Start From Engineering Need, Not Method Branding

Open each major section from the engineering mechanics need it serves. Sparse sensors, full-field
uncertainty, hot spots, stiffness loss, damage alarms, gating and model updates should appear as the reason
for the computation. Do not start by advertising QR, Bayesian updates, random features or digital-twin
language before the mechanics need is clear.

### 2. Keep The Core Concept Visible But Not Forced

The core concept is the propagated PDE/FEM field posterior as the online state. Use this idea consistently,
but do not repeat it as a slogan. The concept should be shown through what it does: updates the field,
carries uncertainty, calibrates parameters and screens anomalies.

### 3. Avoid Overclaiming And Avoid Self-Weakening

Do not use overly strong words such as "must" unless logically necessary. Prefer "a central task", "we
formulate", "the method provides", or "the results show". At the same time, do not end abstracts,
introductions or section openings by volunteering weaknesses. Put scope limits in controlled places, after
the positive contribution is clear.

### 4. Prefer Insight Over Metric Lists

Numerical results should not read like a scoreboard. Use representative numbers only when they sharpen the
claim. The main message is not that many benchmarks were run, but that the propagated posterior makes sparse
sensing useful for field-level mechanics decisions.

### 5. Remove Template-Like Phrasing

Avoid AI-sounding lists and generic verbs such as "drives calibration, assimilation, monitoring and
gating" when a more natural sentence is available. Prefer quieter, more specific phrasing, for example:
"a one-step innovation links calibration, assimilation and anomaly screening."

Do not sell administrative virtues such as reproducibility, auditability, traceability, or transparency as
scientific advantages. They can appear only in data/code availability or implementation notes when needed.

Avoid the rhetorical template "not X, but Y" and its variants. If a distinction is needed, state the
positive claim directly.

Avoid long parallel lists. Two coordinated items are usually fine; three or more should be used only when
the list is genuinely technical and cannot be compressed.

### 6. Do Not Make Readers Stop For Local Notation In The Abstract

Avoid symbols such as `O(M^2)` in the abstract unless the variable is immediately meaningful. Use plain
computational consequences instead: no ensemble sampling, no neural-network retraining, no repeated batch
refactorisation.

### 7. CMAME Tone

The tone should be confident but not promotional. CMAME readers should see a computational mechanics method
with a clear object, assumptions, algebra, evidence and limits. Avoid sounding like a digital-twin platform
paper or a marketing-style AI paper.

### 8. Section Openings Should Answer "Why This Section Exists"

Each section and subsection should begin by stating its role in the evidence chain. For example:
representation explains what the twin carries; properties justify why the recursive posterior is valid;
experiments show what the propagated posterior enables under sparse sensing.

### 9. Scope Should Be Precise, Not Defensive

When scope is needed, state it as the operating regime: fixed-basis, locally Gaussian, operator-adapted
PDE/FEM twins under sparse sensing. Avoid defensive endings such as "harder cases remain future work" in
high-visibility places unless required for honesty.

### 10. Final Test For Every Paragraph

Before keeping a paragraph, ask:

> Does this paragraph help a CMAME reader understand how sparse mechanics sensors become propagated field
> uncertainty and engineering decisions?

If not, rewrite, move or delete it.

### 11. Turn Scope Into Engineering Advantage

When discussing numerical evidence, do not let the paper sound defensive. The main story is an engineering
advantage: the propagated PDE/FEM posterior lets sparse sensors support full-field decisions, risk maps,
fault screening and mechanics updates. Scope qualifications should appear only where needed for technical
honesty, and they should be framed through the operating regime rather than as apologies.

Results should therefore be interpreted by what they enable for a mechanics twin:

- field posterior calibration protects decisions away from sensors;
- covariance propagation keeps monitoring meaningful across blocks;
- innovation gating protects the mechanics field from faulty data;
- FEM/modal examples show that the online posterior state is a mechanics object, not only a heat benchmark.

The preferred tone is confident and engineering-facing: explain the capability, name the evidence, and
avoid ending strong results with unnecessary caveats.
