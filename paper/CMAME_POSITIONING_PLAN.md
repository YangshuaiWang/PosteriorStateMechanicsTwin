# CMAME positioning plan (rev. 2)

**Framing decision: keep the posterior-state digital twin identity.** An earlier draft of this plan argued
for dropping "digital twin" in favour of a pure numerical-methods framing. That argument was wrong on the
facts. CMAME has published digital twin papers in consecutive recent years —
`torzoni2024civilframework` (CMAME 2024) and `zhang2025unknowninputsdt` (CMAME 2025) — so the category is
established at this venue, has an editor who handles it, and carries a readership.

There is also a positive reason, stronger than the neutral one. The paper's central finding is that model
discrepancy and representation error get folded into a single inflation term tuned to pass a coverage
check. The people who do that are digital twin practitioners. A pure numerical-analysis framing would lose
precisely the audience the finding is aimed at.

**The operating principle is therefore: digital-twin identity, numerical claims.** The framing supplies
readership and editorial fit; the claims supply irreplaceability. What must be avoided is competing at
*framework* level with the two CMAME papers above, because this work is narrower than both. Narrower and
deeper wins; narrower and framework-shaped loses.

---

## 1. The thesis the paper has but never states

Five results already in the manuscript all point the same way:

| Result | What it shows |
|---|---|
| Calibrated scalar transport passes coverage while structured transport does not (band 30/40) | Scalar inflation absorbs truncation error *incidentally* |
| Structured transport is 48% sharper at matched coverage (band 24) | With truncation excluded, discrepancy structure is what remains |
| L-shaped numerical eigenbasis: CI excludes the reference value, coverage 0.027 | Basis discretisation error masquerades as parameter uncertainty |
| Composite residual features: mean good, coverage 0.51, no identifiability | Representation error dominates; diagonal inflation cannot fix it |
| e6/e7/e8: rms(z) 0.74–1.22, over-confident where truncation is unbudgeted | Truncation without a budget produces over-confidence |

**Thesis: in a posterior-state twin, model discrepancy and representation error are routinely conflated
into one inflation term, and marginal coverage is precisely the diagnostic that cannot detect the
conflation.**

This is the part of the work that is genuinely the authors'. It is currently distributed across five
places and stated in none.

---

## 2. Work packages

### Tier 1 — carries the repositioning (est. 1–2 days of writing, no new experiments)

**T1.1 Title — lead with the concept, keep the identity.**

- *A.* "Posterior-state mechanics digital twins: sensor-calibrated interface covariance transport across
  changing representations"
- *B.* "A posterior-state formulation for mechanics digital twins: interface covariance transport and the
  separation of model discrepancy from representation error"
- *C.* (current) "Sensor-calibrated covariance transport across changing representations for mechanics
  digital twins"

Recommendation: **A**. Leading with "posterior-state" makes a claim with content — the recursive state *is*
the field posterior — rather than announcing another framework. *B* states the thesis too but is long and
front-loads a negative. *C* buries the concept at the end.

**T1.2 Differentiate explicitly against the two CMAME digital twin papers. This is the single
highest-value change under this framing.** At present `torzoni2024civilframework` and
`zhang2025unknowninputsdt` appear only inside citation lists, three and five citations deep, and are never
individually distinguished. A CMAME referee will be one of those authors or will have read them.

Add a short paragraph to the introduction, after the digital-twin literature paragraph, that says
concretely:

- *Torzoni et al. (CMAME 2024)* couples reduced-order models with Bayesian state estimation and learnable
  mappings across an offline–online split; the recursive state is a ROM state together with structural
  health parameters. The block handoff under a change of retained subspace is not part of that
  formulation.
- *Zhang et al. (CMAME 2025)* learns model-form uncertainty from real observations under unknown inputs.
  It is stronger than this work on data — it uses real measurements, this work does not — and addresses a
  different layer: what the model gets wrong, rather than how a conditioned field posterior is carried to a
  new representation.
- **This work** takes the narrower object: the field posterior, including its interface covariance, as the
  transported state, and the numerical step at which a representation change occurs. The claim is depth on
  one step, not breadth of framework, and the honest comparison should say so.

Being explicit that Zhang et al. is stronger on data costs nothing and buys credibility; a referee who
notices the omission on their own will be considerably less generous.

**T1.3 Abstract — reorder to lead with the finding.** Current order: formulation → mechanism → tests →
numbers. Proposed:

1. The posterior-state premise in one sentence.
2. The problem: the handoff must carry both discrepancy and representation error, and current practice
   folds both into one scalar inflation.
3. The observation: that conflation passes coverage checks while mis-attributing the error.
4. The method: structured interface covariance from commissioning innovations; low-rank
   information-equivalent handoff.
5. The mechanics result: 48% sharper at matched coverage, 42% lower field error, 30/30.
6. The diagnostic result: with truncation present the sharper model degrades while the scalar one drifts to
   over-coverage — evidence that the scalar model was inflated, not calibrated.
7. Cost: linear vs cubic in interface size; 267× at 8192 dofs.

**T1.4 Introduction — add the missing paragraph on current practice.** The introduction is presently a
literature survey ending in three contribution bullets. The one paragraph it lacks, and needs most, is
*what practitioners currently do*: tune a scalar process-noise or inflation term until an innovation
consistency or coverage check passes, and why that is under-determined once the retained subspace also
changes between blocks. Without this paragraph the thesis has no antagonist. Also re-order the contribution
bullets so the finding precedes the machinery; the present order is machinery-first, which reads as
incremental.

**T1.5 Reorganise §4 from eight subsections into four questions.** No content is deleted; headings and two
or three linking paragraphs change.

| New section | Question | Absorbs |
|---|---|---|
| 4.1 | Can the interface discrepancy be identified from sensor innovations alone? | current 4.1 (E12 + E14) |
| 4.2 | Does the *structure* of the discrepancy matter in a mechanics discretisation? | current 4.2 (E15 + band study) |
| 4.3 | What does sharper transport reveal about representation error? | band 30/40, reliability table, L-shape, composite — **currently scattered across 4.8 and the appendix** |
| 4.4 | What does the handoff cost? | current 4.3 |
| 4.5 | Twin-level demonstrations | current 4.4–4.7, compressed and explicitly labelled as demonstrations rather than evidence for the thesis |

Section 4.3 is new as a *section* although every number in it already exists. Assembling it is what makes
the thesis visible.

**T1.6 Cover letter, first paragraph.** It currently describes the method. It should state the
posterior-state premise, the thesis, and the one number that proves it. The AE reads this paragraph and
often little else. The proactive disclosure of the band-limiting trade-off, already added, should stay.

### Tier 2 — if time allows (est. 1 day)

**T2.1 One figure that carries the thesis.** Sixteen figures and no single memorable image. Proposed
two-panel figure over the three discrepancy bands: (a) coverage of scalar vs structured vs oracle, (b) mean
interval half-width for the same three. Panel (a) shows the scalar model looking *better* as truncation
grows; panel (b) shows why that is illusory. All data are in
`results/e15_band_sensitivity/metrics.json`; only a plotting script is needed.

**T2.2 Trim §3 from nine formal results to five.** Nine propositions for largely classical algebra invites
a padding judgment. Load-bearing: batch–sequential equivalence, PD rank-one update, PD structured interface
covariance, low-rank whitening with truncation bound, FEM modal projection. Move to an appendix:
prequential consistency and its regularity lemma — the manuscript already states that no reported number
depends on them.

**T2.3 Nonlinear material.** Under this framing §2.8, Prop. 5 and appendices A.4/A.5 are off-thesis: the
manuscript says explicitly that they do not inherit the recursive claims. Either remove them (~6 pages, no
argument lost) or keep them under an explicit heading such as "extensions beyond the recursive scope."
**Authors' decision, not an editorial one.** Note that under the digital-twin framing there is a case for
keeping them that did not exist under the numerical framing: breadth of physics supports a twin claim.

### Tier 3 — pre-emptive, only if the schedule permits

**T3.1 Component-aware interface kernel. Done.** The correlated factor of each interface row is scaled by a
per-component amplitude, selected from the same commissioning sensor innovations as the other
hyperparameters; the all-equal pattern recovers the component-blind model, so the family strictly contains
it. From sensor evidence alone the selected pattern (0.50, 1.00, 0.75) recovers the generating scaling
(0.55, 1.00, 0.80) with no reference field. It improves NLPD over the component-blind model in all 30
held-out realisations, lowers the residual field error by a further 38%, and closes 36% of the residual
NLPD gap to the dense oracle. This converts the "why did you not try the evident fix" question from a
limitation into a result, and is now part of Section 4.2 and the main figure. Implemented as
`ComponentAwareInterfaceCovariance` with three unit tests; `make e15`.

**T3.2 Real experimental data — do not use CWRU.** The bearing study in the repository is an AR(24) model
on a vibration series with no field representation, no interface and no covariance transport. Including it
would invite the objection that the real-data validation does not exercise the method. Recommend leaving it
out, and saying why if asked. Note that `zhang2025unknowninputsdt` does use real data, so this is a known
relative weakness and should be conceded in the limitations rather than defended.

---

## 3. What framing cannot fix

The components — square-root information filtering, Nyström low-rank kernels, prequential covariance tuning
— are standard, and honest framing does not make them novel. The repositioning works by moving the claimed
contribution from the machinery to the finding the machinery enables. That is a legitimate basis for a
CMAME paper, but it depends on the handling editor accepting an empirical and diagnostic contribution. If
the response comes back demanding a new algorithm, T3.1 is the cheapest route to an additional
methodological result.

All reference discrepancies remain synthetic.

---

## 4. Execution status

| Item | Status |
|---|---|
| T1.2 differentiation vs. the two CMAME digital twin papers | **done** — new paragraph in §1 naming Torzoni et al. and Zhang et al., conceding that Zhang et al. is stronger on data |
| T1.3 abstract reordered to lead with the finding | **done** |
| T1.4 introduction: "current practice" paragraph + contributions re-ordered finding-first | **done** — two new paragraphs; contributions now (i) finding, (ii) diagnosis, (iii) machinery |
| T1.5 §4 reorganised into four questions | **done** — new §4.3 "What sharper transport reveals about representation error" assembles the band study, the reliability curves and pointers to the two appendix negative results |
| T1.6 cover letter opening | **done** — now states the thesis and the 0.957→0.994 / +87% pair in the first paragraph |
| T2.1 thesis figure | **done** — Fig. 8, `make e15_band_figure` |
| T2.2 trim §3 from nine formal results to five | **done** — §3 now holds 5 results (3 propositions, 1 lemma, 1 corollary), down from 9; prequential consistency, its regularity lemma and the nonlinear remainder bound moved to a new Appendix B, and the trivial Gaussian push-forward corollary absorbed into prose. §3 word count 1524 → 936 |
| T2.3 nonlinear scope | **done, non-destructively** — the nonlinear material is retained but explicitly fenced: §2.8 renamed "Extensions beyond the recursive scope", appendix subsections retitled "Beyond the recursive scope: …", and the appendix opener now states which subsections bear on the claims and which do not. Deleting the material outright (~6 pages) remains available if the authors prefer it |
| T1.1 title | **done** — "Posterior-state mechanics digital twins: sensor-calibrated interface covariance transport across changing representations" |

Section numbering after the reorganisation: 4.1 identification, 4.2 mechanics structure, 4.3 representation
error, 4.4 cost, 4.5–4.9 demonstrations. All cross-references, the reproducibility manifest and the cover
letter were updated to match.

Remaining before submission: the Zenodo DOI. Optional: T3.1 (component-aware interface kernel) as a
pre-emptive answer to the obvious referee question, and outright deletion of the nonlinear material if a
shorter paper is wanted.
