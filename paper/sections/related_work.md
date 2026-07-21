# Related Work

We organize prior art into six clusters. Each cluster closes with our delta â€?the precise respect in
which our synthesis departs from it. Throughout we are explicit about what is prior art and what is ours.

## 1. Random-feature / ELM methods for PDEs

The random feature method (RFM) represents a PDE solution as a linear combination of fixed random
features, enforces the PDE by collocation and boundary conditions by penalty, and solves a single linear
least-squares problem `chen2022rfm`. Local extreme learning machines with domain decomposition reach the
same end via subdomain-local randomized networks with continuity constraints `dong2021locelm`. The
time-dependent extension introduces a space-time partition of unity and a **block time-marching** strategy
that advances solution blocks sequentially `chen2023rfmtime`. Recent work continues to publish
deterministic RFM solvers `liao2025rfmpde`, addresses ill-conditioning with **rank-revealing QR** for
feature pruning and preconditioning `vanbeek2025localfilter`, and casts random features as function-valued
operator-learning maps trained by convex regression `nelsen2024operatorrf`.

**Our delta.** This cluster is our backbone for the representation (N1) and the block recursion (N3), and
we claim no novelty there. Every method is a deterministic point estimate: no posterior, no covariance,
no calibration, no monitoring. Critically, the QR of `vanbeek2025localfilter` is rank-revealing for
*conditioning*, not a square-root *information filter* producing a Gaussian posterior â€?the same tool used
for an entirely different purpose. Our contribution is the Bayesian/UQ/twin layer bolted onto this
representation.

## 2. Random features / reservoirs with data assimilation

A complementary line couples random features with sequential Bayesian updating. RAFDA learns a
random-feature surrogate propagator inside an ensemble Kalman filter `gottwald2021rafda`, building on an
earlier ELM-with-assimilation precursor `gottwald2020elmda`. The same pattern recurs with echo-state
readouts updated by EnKF `goswami2023kaltesn`, with POD + reservoir reduced-order surrogates assimilated
online `novoa2025daresvoir`, and in a real-time thermoacoustic **digital twin** where a reservoir supplies
a bias-closure term inside an EnKF `novoa2024thermoacoustictwin`.

**Our delta.** This is our nearest neighbor in spirit (random features + sequential Bayesian updating),
so the contrast is load-bearing. The entire line is **ensemble-based (EnKF)** and **physics-agnostic** â€?data-driven propagators or bias-closure terms with no PDE residual/collocation. We are **ensemble-free**
with a **closed-form** Gaussian posterior via QR (N2), **PDE-consistent** (RFM collocation, N1), with
explicit block-to-block covariance propagation (N3), prequential calibration (N4), and a single reused
innovation statistic (N5) at O(MÂ²)/update (N6).

## 3. Bayesian / randomized PINNs and Bayesian last layers

Bayesian PINNs place a prior over all network weights and sample the posterior with HMC or VI for
inverse-PDE UQ `yang2021bpinn`, randomized PINNs draw posterior samples by repeated non-convex
optimization `zong2024rpinn`, ensemble-Kalman-inversion `pensoneault2024ekibpinn` and repulsive ensembles
`pilar2025repinn` provide cheaper but still ensemble/sampling approximations. The closest closed-form
relative places a Gaussian prior on the ELM output weights and enforces the PDE residual, giving a
**closed-form physics-informed posterior** â€?but strictly offline/single-batch `liu2023bpielm`. The
generic machinery comes from Bayesian last layers with evidence calibration `fiedler2023bll`,
`harrison2024vbll`. An application-axis neighbor learns an amortized Bayesian inverse-map twin offline for
online parameter UQ `chen2025dtinvmap`.

**Our delta.** `liu2023bpielm` shares our closed-form physics-informed RFM posterior (N2) but is
single-batch: no time recursion, no block covariance propagation, no prequential calibration, no
innovation monitoring, not a streaming twin. The last-layer line is physics-agnostic static regression.
The BPINN/rPINN family is exactly the **ensemble / non-convex** regime we avoid, and we use it as a UQ
baseline. Our novelty is the recursive square-root-information layer, block propagation, prequential
calibration, and unified-innovation monitoring built on top of the closed-form posterior.

## 4. Physics-based digital twins via Bayesian updating

"Twin = Bayesian state estimation" was formalized as a probabilistic graphical model `kapteyn2021pgm`,
realized over a discrete component-ROM library `kapteyn2022library`, and extended to online conjugate
learning of discrete transition dynamics `varetti2025adaptivedt`. Closed-form Gaussian PDE twins exist
when the problem is **linear and autonomous**, via offline/online operator compression
`henneking2025tsunamitwin`, or via **ensemble-free moment-closure** covariance propagation on a trained
neural Galerkin ROM `berman2026filteredng`. A non-PDE wireless twin reuses **one** predictive-likelihood
statistic for monitoring and control `ruah2023bayesiandt`. Mainstream SHM twins fuse ROMs with EKF/UKF
and Bayesian model updating `torzoni2024learnableshm`.

**Our delta.** We do not claim the first Bayesian-updating twin. But these twins use **discrete** PGM/DBN
states, closed-form **from linearity** (`henneking2025tsunamitwin`), or a **non-convex neural ROM** with
IC-only uncertainty and no measurement-conditioning update (`berman2026filteredng`). None instantiate the
twin with a **PDE-consistent random-feature closed-form posterior via QR** (N1+N2) with block-to-block
covariance marching (N3), prequential physics-parameter calibration (N4), and one innovation reused for
calibration/assimilation/monitoring (N5). `ruah2023bayesiandt` prefigures the unified-statistic idea but
in a non-PDE twin without a closed-form RFM field posterior.

## 5. Square-root / information filters and function-space recursive estimation

The square-root information filter (SRIF) propagates a triangular factor of the information matrix via
orthogonal triangularization `kaminski1971discrete`, `bierman1977factorization`, the entire square-root
Kalman filter can be written using QR alone `tracy2022qrsqkf`. Function-space analogues recast
spatio-temporal GP regression as infinite-dimensional Kalman filtering `sarkka2013infinitedim`, give
closed-form reduced-rank GP posteriors in a fixed eigenfunction basis `solin2020hilbertgp`, run an
information filter over local-support basis functions for online field mapping `viset2022localbasis`, and
deliver a square-root Kalman filter for online basis-function GP regression in tensor-network form
`menzen2025tnsqkf`.

**Our delta.** The SRIF/QR linear algebra is classical prior art we credit and claim no novelty in. The
function-space line is the nearest neighbor on "recursive Bayesian estimation in a basis," but every
method uses a **kernel/GP (data-driven) basis**, the **covariance** (not square-root) form in places, and
none has PDE-residual-consistent features, prequential calibration, or a unified-innovation gating layer
for a twin. Our basis is PDE-collocation-consistent random features and our update is a QR square-root
information filter marched block-to-block.

## 6. Innovation-based calibration, monitoring, and prequential model selection

The prequential principle validates models by cumulative one-step-ahead predictive log-loss, equivalent
to marginal-likelihood maximization `dawid1984prequential`. CUSUM is the canonical sequential
change-detection rule `page1954cusum`, and innovation whiteness tests detect structural damage from
Kalman innovations `bernal2007whitenessshm`. Filter calibration from innovations is mature: chi-squared
NIS/NEES enforced by Bayesian optimization `chen2023kfautotune`, ensemble Desroziers/EM covariance
estimation `tandeo2020innovationcov`, and the adaptive-KF maximum-likelihood/EM lineage
`grewal2015adaptivekf`. A recent result warns that gating biases NIS-based consistency diagnostics
`or2025gatedinnovationbias`.

**Our delta.** These are the statistical primitives we build on (N4, N5), and we claim no novelty for
innovation-based calibration or monitoring in isolation. Existing calibration is iterative/offline (EM),
ensemble (Desroziers), or non-convex black-box (BO) on generic state-space models, existing monitoring
treats calibration and gating as separate residual tests. Our contribution is a **single-pass prequential**
calibration and a **single whitened innovation** reused for calibration, assimilation, and monitoring/gating
â€?all on a closed-form PDE-consistent RFM information filter, with the gate-bias caveat of
`or2025gatedinnovationbias` respected.
