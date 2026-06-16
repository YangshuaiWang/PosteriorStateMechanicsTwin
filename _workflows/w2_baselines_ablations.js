export const meta = {
  name: 'rfmdt-baselines-ablations',
  description: 'Phase 6 baselines + Phase 7 ablations/UQ + Phase 2 conditioning, run on HPC, results pulled local',
  phases: [
    { title: 'Implement+Run', detail: 'parallel: 4 baselines + ablation suite + conditioning study, each runs on HPC' },
    { title: 'Synthesize', detail: 'master comparison table + ablation table from collected metrics' },
  ],
}

const ROOT = 'D:\\\\pycharm\\\\project\\\\Digital Twin'
const PROTO = `
EXECUTION PROTOCOL (local-author / HPC-execute). In every Bash command first do:
  cd "/d/pycharm/project/Digital Twin" && source _tools/dze_env.sh
Helpers: dze_up <paths...> (upload local->server), dze_py '<cmd>' (run in remote project dir, base conda env
with numpy/scipy/matplotlib/torch), dze_down <paths...> (server->local). Server already has the verified
engine under src/rfmdt/. Write your NEW files locally with the Write tool (absolute paths under ${ROOT}),
then 'dze_up' ONLY your own new paths (never re-upload all of src), then 'dze_py' to run, then 'dze_down'
your results. Make the engine importable by inserting src on sys.path:
  import os,sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..','src'))

FAIRNESS (HANDOFF Phase 6): use the SAME E1 data as our method for an apples-to-apples comparison:
  from rfmdt.pdes import Heat1DProblem, make_blocks
  prob = Heat1DProblem(kappa_true=0.05, ic_coeffs={1:1.0,2:-0.5,3:0.4,4:0.2,5:0.15}, T=0.5)
  seed=20260616; sensors online x=[0.25,0.5,0.75], times=0.05..0.5 step .05, noise=0.01; blocks edges 0..0.5 step .1.
Evaluate on the SAME query grid x=linspace(0.02,0.98,97) at times [0.1,0.25,0.4,0.5]. Report L2, Linf,
95% coverage, NLPD, wall-clock runtime. DO NOT sandbag baselines — tune them reasonably and note where a
baseline legitimately beats us. Our-method reference numbers live in results/e1_heat1d/metrics.json.
`

const RESULT_SCHEMA = {
  type: 'object',
  required: ['method', 'ran', 'metrics', 'files_written', 'notes'],
  properties: {
    method: { type: 'string' },
    ran: { type: 'array', items: { type: 'string' }, description: 'e.g. ["E1"]' },
    metrics: {
      type: 'object',
      description: 'numeric results; keys may include L2, Linf, coverage95, nlpd, runtime_s, kappa_hat, detection_rate',
      additionalProperties: true,
    },
    files_written: { type: 'array', items: { type: 'string' } },
    notes: { type: 'string', description: 'honest notes incl. where this baseline beats or loses to ours' },
  },
}

const TASKS = [
  {
    label: 'ordinary_rfm',
    prompt: `Implement an HONEST ORDINARY-RFM baseline (deterministic random-feature collocation solver, NO Bayesian layer)
for the 1D heat inverse/reconstruction problem on the SAME E1 data. Write
"${ROOT}\\\\src\\\\rfmdt\\\\baselines\\\\ordinary_rfm.py" (a class/function building generic random features with
PDE-residual + BC + IC + sensor collocation rows, solving by least squares for the field; kappa fixed at the
calibrated 0.0508 or estimated by a 1D scan minimizing data misfit) and runner
"${ROOT}\\\\experiments\\\\comparison\\\\run_ordinary_rfm.py" that fits the field and reports L2/Linf vs truth on the
query grid (this baseline has no calibrated UQ, so coverage/nlpd may be omitted or use residual-based variance).
Run on the server, write results/comparison/ordinary_rfm.json, dze_down it. Return the structured result.`,
  },
  {
    label: 'gp',
    prompt: `Implement an HONEST GP-regression baseline (RBF or physics-agnostic Matern kernel; optionally a simple
physics-informed mean) for 1D-heat field reconstruction + UQ on the SAME E1 data. Use the closed-form GP posterior
(you may use scipy; do NOT require sklearn but you may use it if present). Tune lengthscale/noise by marginal
likelihood. Write "${ROOT}\\\\src\\\\rfmdt\\\\baselines\\\\gp.py" + "${ROOT}\\\\experiments\\\\comparison\\\\run_gp.py".
Report L2, Linf, 95% coverage, NLPD, runtime. Run on server -> results/comparison/gp.json -> dze_down. Return structured result.`,
  },
  {
    label: 'enkf',
    prompt: `Implement an HONEST EnKF baseline: a finite-difference 1D heat forward model (method-of-lines, implicit or
explicit with small dt) with an ensemble (e.g. 50-200 members), assimilating the SAME E1 sensor stream; estimate the
field with ensemble spread as UQ; optionally augment the state with kappa for joint estimation. Write
"${ROOT}\\\\src\\\\rfmdt\\\\baselines\\\\enkf.py" + "${ROOT}\\\\experiments\\\\comparison\\\\run_enkf.py". Report L2, Linf,
95% coverage (from ensemble quantiles), NLPD (Gaussian from ensemble mean/var), runtime, kappa_hat if joint.
Also report innovation-gating detection on the E1 fault if easy. Run on server -> results/comparison/enkf.json ->
dze_down. Return structured result. Note honestly the ensemble cost vs our O(M^2) closed form.`,
  },
  {
    label: 'pinn',
    prompt: `Implement an HONEST inverse-PINN baseline in PyTorch (torch is in the base env) for 1D heat with a TRAINABLE
kappa and hard-encoded Dirichlet BC (multiply network by x(1-x)); PDE-residual + IC + sensor losses on the SAME E1 data.
Train to convergence (Adam + maybe LBFGS finish). Write "${ROOT}\\\\src\\\\rfmdt\\\\baselines\\\\pinn.py" +
"${ROOT}\\\\experiments\\\\comparison\\\\run_pinn.py". Report L2, Linf vs truth on the query grid, kappa_hat, and
wall-clock runtime (this is expected to be the slowest). For UQ you may add a lightweight ensemble of a few seeds to
get a coverage/nlpd estimate, or note UQ is not closed-form. Run on the server (CPU is fine; if it is slow keep the net
small ~3x64 and <=20k iters). results/comparison/pinn.json -> dze_down. Return structured result.`,
  },
  {
    label: 'ablations',
    prompt: `Build the Phase-7 ABLATION SUITE on E1 using OUR engine (rfmdt.engine.RecursiveTwin etc., reuse
experiments/e1_heat1d/run_e1.py logic). Write "${ROOT}\\\\experiments\\\\ablations\\\\run_ablations.py" that re-runs the
E1 clean+fault scenario toggling ONE component at a time and records 95% coverage, NLPD, field L2, and gated-vs-ungated
behaviour for each: (1) without sigma_Q (sigma_Q=1e-9), (2) without calibration (use a deliberately wrong kappa e.g.
0.08), (3) without gating (gate=None on the fault run), (4) without PDE-exact features (use rfmdt.features.RandomTanhFeatures
generic features with PDE-residual rows instead), (5) diagonal vs full covariance (zero the off-diagonals of Sigma in
prediction), (6) mean-only handoff (propagation that carries only the mean, sigma_Q huge so covariance is uninformative,
i.e. set propagated covariance ~ identity*large). Compare each to the full method (sigma_Q=5e-3). Write
results/ablations/ablation_table.json and a bar-figure results/ablations/figures/ablation.png. Run on server, dze_down
results/ablations. Return a structured result whose metrics object maps each ablation -> {coverage95, nlpd, L2}.`,
  },
  {
    label: 'conditioning',
    prompt: `Build the Phase-2 H1 CONDITIONING STUDY. Write "${ROOT}\\\\experiments\\\\phase2_verify\\\\conditioning.py" that,
for M in [4,8,12,16,24,32], builds (a) the PDE-exact heat-1D design (rfmdt.features.Heat1DExactFeatures: IC+sensor+Tikhonov
rows, no PDE rows) and (b) a generic-feature design (rfmdt.features.RandomTanhFeatures) that NEEDS PDE-residual collocation
rows, WITHOUT and WITH operator-scale row normalization (use RandomTanhFeatures.operator_scale). Assemble each whitened
system on the E1 commissioning data and report the condition number of the design (cond of R / the whitened matrix) for
each variant vs M. This tests H1: PDE-exact (or row-scaled) features are well-conditioned vs naive PDE rows. Write
results/phase2_verification/conditioning.json and a figure results/phase2_verification/figures/conditioning.png (cond vs M,
log-y). Run on server, dze_down. Return structured result with metrics = {M_list, cond_pde_exact, cond_generic_naive, cond_generic_scaled}.`,
  },
]

phase('Implement+Run')
const results = (await parallel(TASKS.map((t) => () =>
  agent(`${PROTO}\n\nTASK: ${t.prompt}`, { label: t.label, phase: 'Implement+Run', schema: RESULT_SCHEMA })
))).filter(Boolean)

phase('Synthesize')
const summary = await agent(
  `You are the PI assembling Phase-6/7 comparison deliverables. Here are the baseline + ablation + conditioning
results (JSON):\n${JSON.stringify(results)}\n
Also read our method's E1 numbers from "${ROOT}\\\\results\\\\e1_heat1d\\\\metrics.json" (use Read).
Write, with the Write tool:
1. "${ROOT}\\\\results\\\\comparison\\\\master_table.md" — a Markdown comparison table (rows = methods incl. OURS,
   columns = L2, Linf, coverage95, NLPD, runtime_s, kappa_hat, detection) with one honest notes paragraph per method,
   explicitly stating where any baseline beats ours.
2. "${ROOT}\\\\results\\\\ablations\\\\ablation_table.md" — a table of each ablation's effect (coverage/NLPD/L2) vs full method,
   with a one-line takeaway per component (does it earn its place?).
Return a concise PI summary: the headline comparison result, the most important ablation finding, and the H1
conditioning verdict (PDE-exact well-conditioned? generic naive PDE rows ill-conditioned? does row-scaling fix it?).`,
  { label: 'synthesize', phase: 'Synthesize' }
)

return { n_tasks: results.length, summary }
