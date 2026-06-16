export const meta = {
  name: 'rfmdt-redteam-phase9',
  description: 'Phase 9 internal red-team review: skeptical JCP/CMAME referees + point-by-point response',
  phases: [
    { title: 'Critique', detail: 'N skeptical referee personas attack distinct axes of the manuscript' },
    { title: 'Respond', detail: 'synthesize a mock reviewer report + point-by-point response + revision list' },
  ],
}

const ROOT = 'D:\\\\pycharm\\\\project\\\\Digital Twin'
const PAPER = `${ROOT}\\\\paper`
const FILES = `Read these with the Read tool before judging:
- ${PAPER}\\\\main.tex and ${PAPER}\\\\sections\\\\*.tex (introduction, method, properties, results, limitations, conclusion, claims_map)
- ${ROOT}\\\\DIFFERENTIATION.md (prior-art ledger)
- ${ROOT}\\\\results\\\\e1_heat1d\\\\metrics.json, ${ROOT}\\\\results\\\\e2_chip2d\\\\metrics.json, ${ROOT}\\\\results\\\\e3_composite2d\\\\metrics.json
- ${ROOT}\\\\results\\\\comparison\\\\master_table.md and ${ROOT}\\\\results\\\\ablations\\\\ablation_table.md (if present)`

const OBJ_SCHEMA = {
  type: 'object',
  required: ['axis', 'objections'],
  properties: {
    axis: { type: 'string' },
    objections: {
      type: 'array',
      items: {
        type: 'object',
        required: ['severity', 'objection', 'suggested_fix', 'fair'],
        properties: {
          severity: { type: 'string', enum: ['major', 'minor'] },
          objection: { type: 'string' },
          suggested_fix: { type: 'string' },
          fair: { type: 'boolean', description: 'is this a fair objection the authors must address (vs already handled)?' },
        },
      },
    },
    overall: { type: 'string', description: 'accept / minor-revision / major-revision / reject, with one-line reason' },
  },
}

const AXES = [
  'NOVELTY vs prior art. Attack the contribution as incremental: is it really distinct from Chen-E-Luo space-time RFM (the block backbone), RAFDA (random features + assimilation), liu2023bpielm (closed-form Bayesian PI-ELM), koselm2015 (recursive Bayesian RFM), vanbeek2025localfilter (QR in RFM)? Does the paper over-claim? Is the delta defended token by token?',
  'BASELINE FAIRNESS. Are PINN/EnKF/GP/ordinary-RFM implemented and tuned honestly, or sandbagged? Are comparisons apples-to-apples (same data, same metrics)? Where a baseline beats ours, is it reported? Is wall-clock comparison fair?',
  'UQ HONESTY + statistics. Is coverage measured correctly? Is the sigma_Q tuning a form of cheating (tuned to the metric)? Are credible bands genuinely calibrated or cherry-picked seeds? Is NLPD reported consistently? Is one seed enough?',
  'OVER-CLAIM + scope. Does the abstract/intro promise more than the linear-Gaussian fixed-basis core delivers? Is the E3 negative result spun? Are H1-H5 claims supported by the actual numbers, or overstated?',
  'REPRODUCIBILITY + rigor. Are claims traceable to configs/seeds? Could a competent reader reimplement the method from Section 2? Are the 2025-2026 citations real and correctly used, or possibly fabricated? Is the flagship 2D example convincing enough for JCP/CMAME?',
]

phase('Critique')
const critiques = (await parallel(AXES.map((axis, i) => () =>
  agent(
    `You are an EXPERT, SKEPTICAL referee for the Journal of Computational Physics / CMAME reviewing this manuscript.
${FILES}

Adopt this attack axis and be genuinely adversarial (your job is to find the weaknesses a real referee would):
AXIS ${i + 1}: ${axis}

List concrete objections (major/minor), each with a suggested fix and whether it is a FAIR objection the
authors must address. Be specific and cite the manuscript. Do not invent strengths; hunt for holes.
Return ONLY the structured object.`,
    { label: `referee:${i + 1}`, phase: 'Critique', schema: OBJ_SCHEMA }
  )
))).filter(Boolean)

phase('Respond')
const response = await agent(
  `You are the PI preparing the Phase-9 red-team package. Here are ${critiques.length} skeptical referee reports (JSON):
${JSON.stringify(critiques)}

Write, with the Write tool, "${PAPER}\\\\review\\\\redteam.md" containing:
1. A consolidated MOCK REVIEWER REPORT grouping the strongest major objections across axes (dedup).
2. A POINT-BY-POINT RESPONSE: for each major objection, either (a) how the manuscript already addresses it
   (cite section), or (b) the concrete revision needed (specific sentence/table/experiment), or (c) an honest
   acknowledgement as a limitation.
3. A prioritized REVISION CHECKLIST (the concrete edits to make, most important first), flagging any that need
   a new experiment vs a text change.
Be ruthless and honest: if a major objection is valid and unaddressed, say so plainly.
RETURN a concise PI summary: the 3 most important revisions, and an overall verdict (is the paper submission-ready,
or what must change first).`,
  { label: 'respond', phase: 'Respond' }
)

return { n_axes: critiques.length, response }
