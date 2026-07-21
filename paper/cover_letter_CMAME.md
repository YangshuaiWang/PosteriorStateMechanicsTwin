Dear Editor,

We are pleased to submit our manuscript entitled "Posterior-state mechanics digital twins: sensor-calibrated
interface covariance transport across changing representations" for consideration as an original computational-methods article
in Computer Methods in Applied Mechanics and Engineering.

The manuscript studies posterior-state digital twins, in which the recursive online state is the PDE or
finite-element field posterior itself. When such a twin hands its posterior
to a new representation at a block interface, that handoff must carry two errors of different origin: the
model discrepancy, and the representation error incurred by changing the retained subspace. Standard
practice folds both into one scalar inflation tuned until a coverage or innovation-consistency check passes.
We show that this conflation is consequential and that marginal coverage cannot identify which error it
absorbs. In our three-dimensional finite-element study, as the unrepresentable part of the
discrepancy grows, the calibrated scalar model's coverage improves from 0.957 to 0.994 while its mean
interval widens by 87%: it is not tracking the truth better, it is absorbing an error it never attributed.
A structured interface covariance, selected from commissioning sensor innovations alone, separates the two
contributions and makes the representation error visible.

The supporting machinery is a low-rank spatial kernel with a positive diagonal floor applied to the
interface degrees of freedom before projection onto the new representation, with an
information-equivalent inverse-square-root action that avoids dense interface factorisation. QR and rank-one
Gaussian updates provide the square-root and streaming algebra for prescribed-basis linear--Gaussian
coefficient problems.

We believe the work fits CMAME because the contribution is a computational method for PDE- and
finite-element-based field inference, tested directly on thermal and structural mechanics discretisations.
The main advances are:

1. A posterior-state formulation in which a PDE/FEM field posterior, including its interface covariance, is
   the recursively transported state of the twin, with the discrepancy placed on the interface degrees of
   freedom and applied before the change of representation. We show that this placement matters: restricting
   the discrepancy to the range of the next-block basis changes the transferred Gaussian information by
   about a quarter.

2. A sensor-only prequential rule for selecting a correlated interface covariance, validated under
   well-specified, representation-changing and misspecified conditions.

3. The finding that separates a structured from a scalar interface model, which is specific to mechanics.
   On a three-dimensional finite-element cantilever the transported quantity is a vector displacement field
   whose discrepancy differs between components, and no scalar inflation can represent it. Structured and
   calibrated scalar transport reach comparable near-nominal coverage (0.947 and 0.957), but the structured
   model does so with 48% narrower intervals and 42% lower field error, improving both in all 30 held-out
   realisations. In the one-dimensional thermal counterpart a calibrated scalar inflation is nearly
   sufficient and the margin is correspondingly small; we report both, because the contrast is the result.
   Making the kernel component-aware, with a per-component amplitude selected from the same sensor
   innovations, recovers the generating component scaling (0.55, 1.00, 0.80) as (0.50, 1.00, 0.75) with no
   reference field and closes 36% of the structured model's residual NLPD gap to the dense generating
   covariance, turning the component-blindness of the isotropic kernel into a modelling choice with a
   measured payoff.

4. A sensor-only representation-enrichment rule that closes the failure exposed by sharper transport. In 20
   complete commissioning repetitions, predictive likelihood selects the 40-mode space over the 30- and
   34-mode alternatives every time. Against a fixed-coordinate 30-mode modal Kalman/RLS filter recalibrated
   on the same records, enrichment lowers independent-trajectory field error by 54%, narrows intervals by
   43%, preserves near-nominal mean coverage and improves predictive density in 19 of 20 repetitions. A
   matched control whose discrepancy lies in the common 24-mode subspace retains the smallest candidate in
   all 20 repetitions, showing that the rule does not automatically select the largest model.

5. An interface-scaling study showing a 267-fold speedup and 256-fold storage reduction at 8192 interface
   degrees of freedom, at a relative Gaussian information error below 1e-9, together with thermal and
   three-dimensional FEM demonstrations of field UQ, gating and damage alarms.

Section 4.3 deliberately removes the headline study's band limit so that discrepancy reaches modes absent
from the initial twin. The structured 30-mode model then becomes under-dispersed, whereas a scalar model
maintains coverage only by widening its intervals. The manuscript does not leave this as a caveat: the
sensor-only enrichment rule selects a representation that contains the missing directions and restores
sharp, calibrated field inference. This experiment distinguishes covariance misspecification from modal
truncation and turns the distinction into an operational commissioning decision.

We also report negative and boundary results explicitly rather than omitting them: generic residual features
give a usable mean field but poorly calibrated uncertainty and no inclusion-contrast identifiability; and on
an L-shaped domain with a numerically generated eigenbasis, the discretisation bias of the basis propagates
into the calibrated diffusivity, so that the profile-likelihood interval excludes the reference value and
the fixed-parameter field posterior is badly over-confident.

The code, evaluation settings, generated numerical data and submission PDFs are publicly available at
https://github.com/YangshuaiWang/PosteriorStateMechanicsTwin.

This manuscript is original, has not been published elsewhere, and is not under consideration by another
journal. The authors declare no competing financial interests or personal relationships that could have
influenced the work.

Corresponding author:
Yangshuai Wang
Department of Mathematics, National University of Singapore
Level 4, Block S17, 10 Lower Kent Ridge Road, Singapore 119076, Singapore
Email: yswang@nus.edu.sg
Phone: +65 6516 1955

Sincerely,

Jiale Linghu
School of Mathematics and Statistics, Xidian University
South Campus, 266 Xinglong Section of Xifeng Road, Xi'an, Shaanxi 710126, China

Yangshuai Wang
Department of Mathematics, National University of Singapore
Level 4, Block S17, 10 Lower Kent Ridge Road, Singapore 119076, Singapore
