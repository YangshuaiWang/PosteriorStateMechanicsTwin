# Notation and mathematical-consistency ledger

> Internal editorial document. Do **not** include, cite, or `\input` this file in the manuscript.
> The manuscript will define notation locally, immediately before or at first use.

## Scope and status

- Manuscript reading order: `main.tex` (Abstract), `sections/introduction.tex`,
  `sections/method.tex`, `sections/properties.tex`, `sections/results.tex`,
  `sections/limitations.tex`, `sections/additional_examples.tex`.
- This ledger records the intended notation before the section-by-section rewrite.
- `LOCKED`: final notation can be applied directly.
- `VERIFY`: mathematical meaning must be checked against the implementation or data before editing.
- `REWRITE`: the present expression is ill-typed, inconsistent, or insufficiently defined.
- `LOCAL`: reuse is acceptable only inside a clearly delimited proposition or appendix subsection.

## Global typesetting convention

| Object type | Convention | Examples |
|---|---|---|
| Scalar | italic Latin or Greek | (t,\theta,\alpha,d_\eta) |
| Vector | bold lower-case | (\mathbf c_n,\boldsymbol\mu_n,\mathbf a_i) |
| Matrix | bold upper-case | (\boldsymbol\Phi_n^\theta,\boldsymbol\Sigma_n,\mathbf K_h) |
| Set or information collection | calligraphic upper-case | (\mathcal D_n,\mathcal X_{\mathrm I}) |
| Linear/nonlinear operator | calligraphic upper-case | (\mathcal L_\theta,\mathcal H) |
| Probability law | roman/calligraphic named law | (\mathcal N(\boldsymbol\mu,\boldsymbol\Sigma)) |
| Standard normal CDF | explicit named function | (F_{\mathrm N}), never (\Phi) |
| Physical FE matrices | bold with subscript (h) | (\mathbf M_h,\mathbf K_h(\theta)) |
| Covariance matrices | bold (\mathbf C) or (\boldsymbol\Sigma) | (\mathbf C_{\mathrm I,n},\boldsymbol\Sigma_n) |
| Matrix norm | named subscript | (\lVert\cdot\rVert_2,\lVert\cdot\rVert_{\mathrm F}) |
| Asymptotic cost | (\mathcal O(\cdot)) | (\mathcal O(M^2)) |

## Locked conflict resolutions

| Present notation | Present meanings | Final notation | Status | Editorial action |
|---|---|---|---|---|
| (\Phi) | basis matrix; standard-normal CDF | (\boldsymbol\Phi_n^\theta) for the basis; (F_{\mathrm N}) for the CDF | LOCKED | Replace the CDF in coverage and exceedance formulas. |
| (\ell_i) | sensor functional; predictive log score | (\ell_i) for the sensor functional; (L_i(\vartheta)) for log score | LOCKED | Use (\bar{\mathcal L}_N=N^{-1}\mathcal L_N) in the asymptotic proposition. |
| (M) | number of retained modes; FE mass matrix in Appendix | (M) for retained dimension; (\mathbf M_h) for FE mass | LOCKED | The method assumes a common retained dimension; experiments may state their own (M). |
| (\eta) | interface-covariance parameter vector; nonlinear coupling | (\boldsymbol\eta) for covariance parameters; (\beta_{\mathrm c}) for nonlinear coupling | LOCKED | No unscoped reuse of (\eta). |
| (\nu) | innovation; Poisson ratio | (\nu_i) for innovation; (\nu_{\mathrm P}) for Poisson ratio | LOCKED | Define both at first use. |
| (q_j) | query degree of freedom; modal coordinate | (\mathbf x_j^{\mathrm q}) for query locations/DOFs; (q_j(t)) for modal coordinates | LOCKED | Source intensity becomes (\beta_m). |
| (q_m) | heat-source intensity | (\beta_m) | LOCKED | Avoid collision with modal coordinates and scalar QoIs. |
| (h_0,h,h(c)) | information vector; linear-query vector; nonlinear map | (\boldsymbol\xi_0); (\mathbf r); (\mathcal H(\mathbf c)) | LOCKED | Retain (h) nowhere as a generic multi-purpose symbol. |
| (K(\theta),K_{\mathrm int},K) | stiffness; interface covariance; generic covariance | (\mathbf K_h(\theta)); (\mathbf C_{\mathrm I,n}); (\mathbf C) | LOCKED | Reserve bold (\mathbf K_h) for stiffness. |
| (D_n,D_t,\mathcal D) | block information; observations through time; generic data | (\mathcal D_n), (\mathcal D_{\le t}), and (\mathcal D) in local theorem scope | LOCKED | Use one calligraphic family and define its temporal scope. |
| (\mathcal I_n) | unspecified interface information | (\mathbf A_{\mathrm I,n},\mathbf b_{\mathrm I,n}) | LOCKED | Algorithm will carry the actual whitened design block and right-hand side. |
| (\mathcal G) | unspecified screening policy | (g_{z_*}(z)=\mathbf1\{|z|\le z_*\}) | LOCKED | For the reported experiments set (z_*=3). |
| (k\le M+r_\eta) | incorrectly called column count of (W) | (r_W) for the numerically retained SVD rank, with algebraic rank (r) kept separate | LOCKED | Kernel summation indices remain (k,l) locally. |
| (Q(\theta)) | limiting objective; conflicts with (Q_\eta) | (\mathcal L(\vartheta)) for the limiting predictive criterion | LOCKED | (\mathbf Q_{\boldsymbol\eta}) remains model-error covariance. |
| (C) | unspecified nonlinear remainder constant | (C_{\mathcal H}>0) | LOCKED | State neighbourhood and norm with the bound. |
| (E) | described as Young's modulus but implemented as multiplier | (\theta_E=E/E_0) | LOCKED | Local code constructs stiffness at (E_0=1); manuscript should call (\theta_E) a dimensionless modulus multiplier. |
| (L_2) | RMS absolute error; relative Euclidean error | `RMSE` and (e_{\mathrm rel,2}) | LOCKED | Never label both metrics (L_2). |
| (\sigma_Q) | scalar interface standard deviation; incorrectly called Tikhonov regularisation | (\sigma_{\mathrm I}) for scalar interface floor; (\lambda) for ridge precision | LOCKED | Remove every identification of these two quantities. |
| `NLPD` | field negative log predictive density | (\operatorname{NLPD}) | LOCKED | Define once as a marginal pointwise score before first result. |
| `coverage` | marginal pointwise interval coverage | (\widehat C_p^{\mathrm{marg}}) | LOCKED | Do not call it simultaneous full-field coverage. |

## Core formulation: domains, indices, and field representation

| Final notation | Meaning | Type/dimension | First definition target | Status |
|---|---|---|---|---|
| (\Omega) | spatial domain | subset of (\mathbb R^{d_x}) | Method opening | LOCKED |
| (d_x) | spatial dimension | positive integer | Method opening | LOCKED |
| (d_u) | number of field components | positive integer; (d_u=1) for thermal cases | Method opening | LOCKED |
| (T) | terminal time | positive scalar | Method opening | LOCKED |
| (N_b) | number of time blocks | positive integer | Method opening | LOCKED |
| (t_n) | block boundary time | (0=t_0<\cdots<t_{N_b}=T) | Method opening | LOCKED |
| (I_n) | (n)-th time block | ([t_{n-1},t_n)), with final block closed at (T) | Method opening | LOCKED |
| (n) | block index | (n\in\{1,\ldots,N_b\}) | Method opening | LOCKED |
| (\mathbf x,t) | spatial position and time | (\mathbf x\in\Omega), (t\in I_n) | Field representation | LOCKED |
| (\mathbf u_n(\mathbf x,t)) | represented field on block (n) | vector in (\mathbb R^{d_u}) | Field representation | LOCKED |
| (M) | retained coefficient dimension | positive integer, common across blocks in the stated formulation | Field representation | LOCKED |
| (\boldsymbol\phi_{n,j}^\theta(\mathbf x,t)) | (j)-th blockwise basis field | vector in (\mathbb R^{d_u}) | Field representation | LOCKED |
| (\boldsymbol\Phi_n^\theta(\mathbf x,t)) | basis evaluation matrix | (d_u\times M) | Field representation | LOCKED |
| (\mathbf c_n) | block coefficient vector | vector in (\mathbb R^M) | Field representation | LOCKED |
| (\theta) | physical parameter or parameter vector | (\theta\in\Theta\subset\mathbb R^{d_\theta}) | Before posterior state | LOCKED |
| (\Theta) | admissible physical-parameter set | subset of (\mathbb R^{d_\theta}) | Before posterior state | LOCKED |
| (\boldsymbol\mu_{0,n}) | prior coefficient mean | vector in (\mathbb R^M) | Prior definition | LOCKED |
| (\boldsymbol\Sigma_{0,n}) | prior coefficient covariance | SPD (M\times M) matrix | Prior definition | LOCKED |
| (\boldsymbol\mu_n) | posterior coefficient mean | vector in (\mathbb R^M) | Posterior definition | LOCKED |
| (\boldsymbol\Sigma_n) | posterior coefficient covariance | SPD (M\times M) matrix | Posterior definition | LOCKED |
| (\mathcal S_n) | posterior state | ordered tuple of representation, posterior moments and calibrated parameters | After all tuple components are defined | LOCKED |

## Observation model and recursive Gaussian update

| Final notation | Meaning | Type/dimension | First definition target | Status |
|---|---|---|---|---|
| (i) | scalar observation index in reading order | positive integer | Observation model | LOCKED |
| (t_i) | sampling time of observation (i) | scalar | Observation model | LOCKED |
| (y_i) | scalar sensor observation | scalar | Observation model | LOCKED |
| (\ell_i) | linear sensor functional | map from field space to (\mathbb R) | Observation model | LOCKED |
| (\varepsilon_i) | sensor noise | scalar Gaussian variable | Observation model | LOCKED |
| (\sigma_i^2) | sensor-noise variance | positive scalar | Observation model | LOCKED |
| (\mathbf a_i) | coefficient-space observation vector | vector in (\mathbb R^M) | Observation model | LOCKED |
| (\nu_i) | predictive innovation (y_i-\mathbf a_i^\top\boldsymbol\mu) | scalar | Streaming update | LOCKED |
| (s_i^2) | innovation variance | positive scalar | Streaming update | LOCKED |
| (z_i) | standardised innovation (\nu_i/s_i) | scalar | Streaming update | LOCKED |
| (z_*) | symmetric innovation threshold | positive scalar; (z_*=3) in reported tests | Monitoring rule | LOCKED |
| (g_{z_*}) | observation-acceptance rule | map (\mathbb R\to\{0,1\}) | Monitoring rule | LOCKED |
| (\mathcal D_n) | accepted Gaussian information assigned to block (n) | set/collection | QR posterior | LOCKED |
| (\mathcal D_{\le t}) | accepted observations up to time (t) | set/filtration-indexed collection | Risk formula | LOCKED |

## Operator-adapted heat representations

| Final notation | Meaning | Type/dimension | First definition target | Status |
|---|---|---|---|---|
| (\alpha) | thermal diffusivity | positive scalar | 1D heat example in Method | LOCKED |
| (\kappa_j) | 1D spatial wave number | (\kappa_j=j\pi) or explicitly selected value | 1D basis formula | VERIFY |
| (\lambda_{kl}) | 2D Laplace eigenvalue | positive scalar | 2D heat basis | LOCKED |
| (\beta_m) | intensity of source (m) | scalar | 2D source model | LOCKED |
| (g_m(\mathbf x)) | spatial profile of source (m) | scalar field | 2D source model | LOCKED |
| (\psi_m(\mathbf x,t)) | Duhamel response to unit source (m) | scalar field | Duhamel formula | LOCKED |
| (G_{kl}^{(m)}) | spectral coefficient of source profile (g_m) | scalar | Duhamel formula | LOCKED |
| (k,l) | local spectral indices | positive integers | 2D heat basis | LOCAL |

## Generic residual-feature construction

| Final notation | Meaning | Type/dimension | First definition target | Status |
|---|---|---|---|---|
| (\mathcal L_\theta) | PDE residual operator | linear differential operator in the stated construction | Residual-feature paragraph | LOCKED |
| (f) | forcing term in (\mathcal L_\theta u=f) | scalar or vector field matching the residual | Residual-feature paragraph | LOCKED |
| ((\mathbf x_r,t_r)) | residual collocation point | point in (\Omega\times I_n) | Residual-feature paragraph | LOCKED |
| (r) | residual-row index | positive integer | Residual-feature paragraph | LOCKED |
| (\mathbf R_{\theta,n}) | raw residual design with row (r) equal to ([\mathcal L_\theta\boldsymbol\Phi_n^\theta](\mathbf x_r,t_r)) | (N_{\mathrm R}\times M) matrix | Residual-feature paragraph | LOCKED |
| (\mathbf f_{\mathrm R,n}) | forcing values at the residual points | vector in (\mathbb R^{N_{\mathrm R}}) | Residual-feature paragraph | LOCKED |
| (\tau_{\mathrm R}) | prescribed residual-penalty scale | positive scalar | Residual-feature paragraph | LOCKED |
| (\mathbf D_{\mathrm op,n}) | feature-wise operator scale | positive diagonal (M\times M) matrix | Residual-feature paragraph | LOCKED |
| (\widetilde{\mathbf R}_{\theta,n}=\mathbf R_{\theta,n}\mathbf D_{\mathrm op,n}^{-1}) | operator-normalised residual design | (N_{\mathrm R}\times M) matrix | Residual-feature paragraph | LOCKED |
| (d_r) | present row norm | scalar | Delete from the manuscript | REMOVE |

The generic residual penalty is now fixed as

\[
  J_{\mathrm R}(\mathbf c_n)
  =\tau_{\mathrm R}^{-2}
    \left\lVert
      \widetilde{\mathbf R}_{\theta,n}\mathbf c_n-\mathbf f_{\mathrm R,n}
    \right\rVert_2^2,
  \qquad
  \widetilde{\mathbf R}_{\theta,n}
  =\mathbf R_{\theta,n}\mathbf D_{\mathrm op,n}^{-1}.
\]

For the composite example, the diagonal entries are

\[
  (\mathbf D_{\mathrm op,n})_{jj}
  =
  \begin{cases}
    \rho_j,
      & \rho_j\ge 10^{-12},\\
    1,
      & \rho_j<10^{-12},
  \end{cases}
  \qquad
  \rho_j=\left(N_{\mathrm R}^{-1}\sum_{r=1}^{N_{\mathrm R}}
      (\mathbf R_{\theta,n})_{rj}^2\right)^{1/2},
  \qquad j=1,\ldots,M.
\]

The unnormalised residual ablation sets (\mathbf D_{\mathrm op,n}=\mathbf I).
Because the composite implementation applies this scaling to the residual design and not to every data
design, the manuscript will present it as a weighted numerical residual penalty. It will not describe
(\tau_{\mathrm R}) as the standard deviation of a universal residual-observation model. The main
operator-adapted representations satisfy the PDE in their columns and therefore contain no residual block.

## Finite-element mechanics representation

| Final notation | Meaning | Type/dimension | First definition target | Status |
|---|---|---|---|---|
| (\mathbf M_h) | FE mass matrix on unconstrained DOFs | SPD (N_h\times N_h) matrix | Mechanics paragraph | LOCKED |
| (\mathbf K_{0,h}) | reference stiffness matrix | SPD (N_h\times N_h) matrix after essential constraints | Mechanics paragraph | LOCKED |
| (\mathbf K_h(\theta_E)) | scaled stiffness (\theta_E\mathbf K_{0,h}) | SPD matrix for (\theta_E>0) | Mechanics paragraph | LOCKED |
| (N_h) | number of unconstrained FE displacement DOFs | positive integer | Mechanics paragraph | LOCKED |
| (\mathbf u_h(t)) | FE displacement vector | vector in (\mathbb R^{N_h}) | Mechanics paragraph | LOCKED |
| ((\lambda_j,\mathbf v_j)) | (\mathbf M_h)-orthonormal generalised eigenpair | scalar and vector in (\mathbb R^{N_h}) | Mechanics paragraph | LOCKED |
| (\theta_E) | dimensionless Young-modulus multiplier (E/E_0) | positive scalar | Mechanics paragraph | LOCKED |
| (\nu_{\mathrm P}) | Poisson ratio | scalar in physical admissible range | First elasticity experiment | LOCKED |
| (\lVert\mathbf v\rVert_{\mathbf M_h}) | FE mass norm | ((\mathbf v^\top\mathbf M_h\mathbf v)^{1/2}) | Modal proposition | LOCKED |
| (M_{\mathrm{ref}}) | dimension of the reference modal response | integer satisfying (M<M_{\mathrm{ref}}\le N_h) | Modal proposition | LOCKED |
| (c_j^\star) | reference modal coefficient | scalar | Modal proposition | LOCKED |
| (\mathbf u_M^\star(t)) | mass-orthogonal projection onto the first (M) modes | vector in (\mathbb R^{N_h}) | Modal proposition | LOCKED |

Local implementation evidence: the FE stiffness is assembled for (E_0=1), and modal frequencies use
(\sqrt{\theta_E\lambda_j}). The reported values near one are therefore dimensionless stiffness/modulus
multipliers, not dimensional Young's moduli.

## QR posterior and interface covariance transfer

| Final notation | Meaning | Type/dimension | First definition target | Status |
|---|---|---|---|---|
| (\mathbf S_{0,n}) | square root of prior covariance | nonsingular (M\times M), (\boldsymbol\Sigma_{0,n}=\mathbf S_{0,n}\mathbf S_{0,n}^\top) | QR paragraph | LOCKED |
| (\lambda_{\mathrm R}) | Tikhonov/ridge precision | positive scalar | QR paragraph | LOCKED |
| (\mathbf A_n,\mathbf b_n) | stacked whitened design and right-hand side | (N_n\times M) matrix and (N_n)-vector | QR paragraph | LOCKED |
| (N_n) | number of whitened rows in block (n) initialisation | positive integer | Complexity paragraph | LOCKED |
| (\mathbf Q_n,\mathbf R_n) | reduced QR factors of (\mathbf A_n) | (N_n\times M), (M\times M) | QR paragraph | LOCKED |
| (N_a) | number of accepted scalar observations in the batch--sequential proposition | nonnegative integer | Properties | LOCAL |
| (\boldsymbol\Lambda_{N_a},\boldsymbol\xi_{N_a}) | posterior precision and information vector | (M\times M) matrix and (M)-vector | Properties proof | LOCAL |
| (\mathcal X_{\mathrm I}=\{\mathbf x_r^{\mathrm I}\}_{r=1}^{m_{\mathrm I}}) | interface evaluation set | set of spatial nodes/quadrature points | Interface paragraph | LOCKED |
| (m_{\mathrm I}) | number of stacked interface DOFs | positive integer | Interface paragraph | LOCKED |
| (\boldsymbol\Phi_{\mathrm I,n}) | basis matrix at interface | (m_{\mathrm I}\times M) | Interface paragraph | LOCKED |
| (\bar{\mathbf u}_{\mathrm I,n}) | posterior interface mean | vector in (\mathbb R^{m_{\mathrm I}}) | Interface paragraph | LOCKED |
| (\mathbf C_{\mathrm I,n}) | transferred interface covariance | SPD (m_{\mathrm I}\times m_{\mathrm I}) matrix | Interface paragraph | LOCKED |
| (\mathbf Q_{\boldsymbol\eta}) | interface model-error covariance | PSD/SPD (m_{\mathrm I}\times m_{\mathrm I}) matrix | Structured covariance formula | LOCKED |
| (d_\eta) | independent discrepancy standard deviation | positive scalar | Structured covariance formula | LOCKED |
| (c_\eta) | correlated discrepancy amplitude | nonnegative scalar | Structured covariance formula | LOCKED |
| (\ell_\eta) | kernel length scale | positive scalar with spatial units | Structured covariance formula | LOCKED |
| (r_\eta) | requested Nystr\"om landmark/factor dimension | nonnegative integer | Structured covariance formula | LOCKED |
| (\widetilde r_\eta) | implemented factor dimension | (0) if (c_\eta r_\eta=0), otherwise (\min\{r_\eta,m_{\mathrm I}\}) | Structured covariance formula | LOCKED |
| (\boldsymbol\eta=(d_\eta,c_\eta,\ell_\eta,r_\eta)) | structured covariance parameter vector | mixed continuous/discrete tuple | Structured covariance formula | LOCKED |
| (\mathbf U_{\boldsymbol\eta}) | Nystr\"om kernel factor | (m_{\mathrm I}\times\widetilde r_\eta) matrix | Structured covariance formula | LOCKED |
| (\sigma_{\mathrm I}) | scalar interface discrepancy standard deviation | positive scalar | Scalar special case | LOCKED |
| (\mathbf L_{\mathrm I,n}) | Cholesky factor of (\mathbf C_{\mathrm I,n}) | lower triangular (m_{\mathrm I}\times m_{\mathrm I}) | Dense whitening | LOCKED |
| (\mathbf S_n) | coefficient-covariance square root | (M\times M), (\boldsymbol\Sigma_n=\mathbf S_n\mathbf S_n^\top) | Low-rank action | LOCKED |
| (\mathbf W_n=[\boldsymbol\Phi_{\mathrm I,n}\mathbf S_n,\mathbf U_{\boldsymbol\eta}]) | low-rank interface factor | (m_{\mathrm I}\times(M+\widetilde r_\eta)) matrix | Low-rank action | LOCKED |
| (r_W) | numerical rank retained from the SVD of (\mathbf W_n) | integer at most (M+\widetilde r_\eta) | Low-rank action | LOCKED |
| (\mathbf W_{n,r_W}) | numerically retained interface factor | rank-at-most-(r_W) matrix with the dimensions of (\mathbf W_n) | Low-rank action | LOCKED |
| (\mathbf C_{\mathrm I,n}^{(r_W)}) | covariance induced by the retained factor | SPD (m_{\mathrm I}\times m_{\mathrm I}) matrix | Low-rank action | LOCKED |
| (\mathbf P,\mathbf V,\{s_j\}) | thin-SVD factors and singular values | dimensions stated in proposition | Low-rank proposition | LOCKED |

The Nystr\"om construction uses deterministic farthest-point landmarks, beginning with the interface point
nearest the centroid. For the RBF kernel, let (\mathbf C_{\mathrm{IL}}) be the interface-to-landmark kernel
matrix and (\mathbf K_{\mathrm{LL}}) the landmark kernel matrix. With the fixed positive numerical jitter
(\epsilon_{\mathrm{j}}=10^{-10}) and
(\mathbf L_{\mathrm{LL}}\mathbf L_{\mathrm{LL}}^\top
=\mathbf K_{\mathrm{LL}}+\epsilon_{\mathrm j}\mathbf I), the implemented factor is

\[
  \mathbf U_{\boldsymbol\eta}
  =c_\eta\mathbf C_{\mathrm{IL}}\mathbf L_{\mathrm{LL}}^{-\top}.
\]

Hence (r_\eta) controls the requested landmark/factor dimension and (\widetilde r_\eta) is its implemented
dimension. Neither is asserted to be the algebraic rank. In the
inverse-square-root action, singular values (s_j) of (\mathbf W_n) are retained when
(s_j>\epsilon_{\mathrm{mach}}\max\{m_{\mathrm I},M+\widetilde r_\eta\}s_1); their count is (r_W).

## Predictive likelihood and parameter calibration

| Final notation | Meaning | Type/dimension | First definition target | Status |
|---|---|---|---|---|
| (\vartheta=(\theta,\boldsymbol\eta)) | joint calibration parameter | mixed parameter vector | Calibration subsection | LOCKED |
| (L_i(\vartheta)) | one-step log predictive density | scalar | Calibration subsection | LOCKED |
| (\mathcal L_N(\vartheta)=\sum_{i=1}^N L_i(\vartheta)) | prequential log-likelihood | scalar | Calibration subsection | LOCKED |
| (N) | number of commissioning observations | positive integer | Calibration subsection | LOCKED |
| (\widehat\vartheta_N) | maximiser of prequential log-likelihood | parameter estimate | Calibration subsection | LOCKED |
| (\{\theta_k\}_{k=1}^{K}) | equally spaced candidate grid on the stated bounded interval | finite parameter support | Likelihood-mixture paragraph | LOCKED |
| (\mathcal K_8) | candidates within eight log-likelihood units of the maximum | subset of (\{1,\ldots,K\}) | Likelihood-mixture paragraph | LOCKED |
| (w_k) | normalised likelihood weight on the retained candidate grid | nonnegative scalar with (\sum_{k\in\mathcal K_8}w_k=1) | Likelihood-mixture paragraph | LOCKED |
| (\mathbf m_k,\mathbf V_k) | conditional field mean and covariance at candidate (\theta_k) | vector and covariance matrix | Likelihood-mixture paragraph | LOCKED |
| (\bar{\mathbf m},\mathbf V_{\mathrm mix}) | likelihood-mixture field mean and covariance | vector and covariance matrix | Likelihood-mixture paragraph | LOCKED |
| (\mathcal V) | compact domain of active calibration parameters | subset of (\mathbb R^{d_\vartheta}) | Properties | LOCKED |
| (d_\vartheta) | number of active calibration parameters | positive integer | Properties | LOCKED |
| (\bar{\mathcal L}_N(\vartheta)) | normalised prequential criterion | scalar random criterion | Properties | LOCKED |
| (\mathcal L(\vartheta)) | limiting deterministic criterion | continuous real-valued function on (\mathcal V) | Properties | LOCKED |
| (\vartheta_0) | separated maximiser of (\mathcal L) | element of (\mathcal V) | Properties | LOCKED |
| (\rho_N) | nonnegative approximate-maximisation error | random scalar converging to zero in probability | Properties | LOCKED |
| (\xrightarrow{p}) | convergence in probability | relation | Properties | LOCKED |

For the linear mechanics mixtures, the equally spaced grid carries a discrete uniform prior. The
commissioning observations therefore give

\[
  w_k=
  \frac{\exp\{\mathcal L_N(\theta_k)-\mathcal L_N^{\max}\}}
       {\sum_{j\in\mathcal K_8}\exp\{\mathcal L_N(\theta_j)-\mathcal L_N^{\max}\}},
  \qquad k\in\mathcal K_8,
  \qquad
  \mathcal L_N^{\max}=\max_{1\le j\le K}\mathcal L_N(\theta_j),
\]

and the field moments retain both conditional coefficient uncertainty and between-parameter uncertainty:

\[
  \bar{\mathbf m}=\sum_{k\in\mathcal K_8}w_k\mathbf m_k,
  \qquad
  \mathbf V_{\mathrm mix}
  =\sum_{k\in\mathcal K_8}w_k
   \left\{\mathbf V_k+(\mathbf m_k-\bar{\mathbf m})(\mathbf m_k-\bar{\mathbf m})^\top\right\}.
\]

The implementation removes candidates more than eight log-likelihood units below the maximum and
deterministically thins supports larger than 60 points. These are declared numerical quadrature rules.
The profile-likelihood interval and the discrete likelihood mixture are distinct reported summaries. The
reported coverage and NLPD use the diagonal entries of (\mathbf V_{\mathrm mix}), i.e. pointwise marginal
means and variances.

The MCMC comparison in the one-dimensional heat experiment uses the target density

\[
  \pi(\alpha\mid\mathcal D_N)
  \propto
  \exp\{\mathcal L_N(\alpha)\}
  \mathbf 1_{[\alpha_{\min},\alpha_{\max}]}(\alpha),
\]

corresponding to a uniform prior on the calibration interval, and the Gaussian random-walk proposal
(\alpha'=\alpha+\sigma_{\mathrm{MH}}\xi), where
(\xi\sim\mathcal N(0,1)) and (\sigma_{\mathrm{MH}}=8\times10^{-4}). Conditional Gaussian field moments are
computed at 400 deterministically subsampled retained draws and combined by the same law of total variance.

## Field quantities of interest and risk

| Final notation | Meaning | Type/dimension | First definition target | Status |
|---|---|---|---|---|
| (\mathbf q=\mathbf H\mathbf c) | vector of linear field quantities | vector in (\mathbb R^{d_q}) | Field push-forward | LOCKED |
| (\mathbf H) | linear field-output matrix | (d_q\times M) | Field push-forward | LOCKED |
| (Q=\mathbf r^\top\mathbf c) | scalar linear quantity of interest | scalar | Field push-forward | LOCKED |
| (Q_{\mathrm crit}) | threshold for scalar QoI | scalar with units matching (Q) | Field push-forward | LOCKED |
| (F_{\mathrm N}) | standard-normal CDF | map (\mathbb R\to(0,1)) | Field push-forward | LOCKED |
| (\mathbf x_j^{\mathrm q}) | held-out query location or DOF | element of query set | Results metrics | LOCKED |
| (u_j^{\mathrm ref},m_j,v_j) | reference, posterior mean and marginal variance at query (j) | scalars | Results metrics | LOCKED |
| (u_{\mathrm crit}) | pointwise field threshold | scalar | Pointwise risk map | LOCKED |
| (p_j(t)) | pointwise exceedance probability | (\mathbb P\{u(\mathbf x_j^{\mathrm q},t)>u_{\mathrm crit}\mid\mathcal D_{\le t}\}) | Risk paragraph | LOCKED |
| (\mathcal R(\mathbf u)) | general scalar field functional | map from field space to (\mathbb R) | Only if a non-pointwise risk functional is used | VERIFY |

The present expression (g(u)(x,t+\Delta t)) mixes a pointwise field transformation with a global
functional. The rewrite will separate pointwise exceedance probabilities from general scalar QoIs.

## Reported metrics

| Final notation | Meaning | Formula/units | Status |
|---|---|---|---|
| (N_q) | number of held-out scalar query values | positive integer | LOCKED |
| (p) | nominal marginal coverage level | scalar in ((0,1)) | LOCKED |
| (\widehat C_p^{\mathrm{marg}}) | empirical marginal coverage | average of pointwise indicators | LOCKED |
| (\operatorname{NLPD}) | mean marginal negative log predictive density | average Gaussian negative log density | LOCKED |
| (e_{\mathrm rel,2}) | relative discrete Euclidean field error | (\lVert\mathbf m-\mathbf u^{\mathrm ref}\rVert_2/\lVert\mathbf u^{\mathrm ref}\rVert_2) | LOCKED |
| `RMSE` | root mean square absolute field error | ([N_q^{-1}\sum_j(m_j-u_j^{\mathrm ref})^2]^{1/2}) | LOCKED |
| (e_\infty) | maximum absolute field error | (\max_j|m_j-u_j^{\mathrm ref}|) | LOCKED |
| (P_{\mathrm{FA}}^{\mathrm read}) (`FAR`) | readout-level false-alarm rate | fraction of nominal scalar readouts with (|z_i|>z_*) | LOCKED |
| (P_{\mathrm det}^{\mathrm read}) | readout-level detection rate | fraction of fault-affected scalar readouts with (|z_i|>z_*) | LOCKED |
| (P_{\mathrm det}^{\mathrm event}) | event/batch-level detection rate | fraction of post-event sampling times with at least one scalar alarm | LOCKED |
| (e_{\mathrm info}) | relative Gaussian-information error | maximum of relative Frobenius information-matrix error and relative Euclidean information-vector error | LOCKED |

Let (F_i\in\{0,1\}) be the experiment-specific ground-truth indicator that scalar readout (i) is physically
fault-affected, and define (\mathcal I_{\mathrm F}=\{i:F_i=1\}) and
(\mathcal I_0=\{i:F_i=0\}). For the local sensor faults in the heat experiments, nominal sensors remain in
(\mathcal I_0) after fault onset. For the mechanics damage experiments, every post-damage readout belongs to
(\mathcal I_{\mathrm F}). The readout denominators are fixed by

\[
  P_{\mathrm{FA}}^{\mathrm read}
  =\frac{\sum_{i\in\mathcal I_0}\mathbf 1\{|z_i|>z_*\}}{|\mathcal I_0|},\qquad
  P_{\mathrm det}^{\mathrm read}
  =\frac{\sum_{i\in\mathcal I_{\mathrm F}}\mathbf 1\{|z_i|>z_*\}}{|\mathcal I_{\mathrm F}|}.
\]

For persistent damage beginning at (t_{\mathrm d}), let
(\mathcal T_+=\{t_i:t_i\ge t_{\mathrm d}\}) denote the distinct post-event sampling times. Then

\[
  P_{\mathrm det}^{\mathrm event}
  =\frac{1}{|\mathcal T_+|}
    \sum_{t\in\mathcal T_+}
    \mathbf 1\!\left\{\max_{i:t_i=t}|z_i|>z_*\right\}.
\]

Exact denominator audit for the reported runs:

| Experiment | Readout detection denominator | False-alarm denominator | Event-time denominator | Reported numerator/denominator |
|---|---:|---:|---:|---|
| E1 1D heat, local sensor bias | 3 fault-affected readouts | 27 nominal readouts | not reported | detection (3/3), FAR (0/27) |
| E2 2D chip, local sensor drift | 5 fault-affected readouts | 115 nominal readouts | not reported | detection (5/5), FAR (5/115) |
| E6 plane-stress cantilever, global damage | 468 post-damage readouts | 72 pre-damage readouts | not reported | detection (197/468), FAR (0/72) |
| E7 perforated plate, local damage | 1760 post-damage readouts | 320 pre-damage readouts | 22 post-damage times | readout detection (306/1760), event detection (18/22), FAR (1/320) |
| E8 3D cantilever, local damage | 1428 post-damage readouts | 168 pre-damage readouts | 17 post-damage times | readout detection (55/1428), event detection (12/17), FAR (0/168) |

Implementation evidence for the scaling experiment:

\[
e_{\mathrm info}
=\max\left\{
\frac{\lVert\mathbf A_{\mathrm{LR}}^\top\mathbf A_{\mathrm{LR}}-
\mathbf A_{\mathrm D}^\top\mathbf A_{\mathrm D}\rVert_{\mathrm F}}
{\lVert\mathbf A_{\mathrm D}^\top\mathbf A_{\mathrm D}\rVert_{\mathrm F}},
\frac{\lVert\mathbf A_{\mathrm{LR}}^\top\mathbf b_{\mathrm{LR}}-
\mathbf A_{\mathrm D}^\top\mathbf b_{\mathrm D}\rVert_2}
{\lVert\mathbf A_{\mathrm D}^\top\mathbf b_{\mathrm D}\rVert_2}
\right\}.
\]

Both terms remain in the manuscript: the first measures the precision contribution and the second measures
the information-vector contribution. NumPy's matrix `norm` is Frobenius by default and its vector `norm`
is Euclidean. The reported value at (m_{\mathrm I}=1024) is
(e_{\mathrm info}=5.298260777769966\times10^{-10}).

## Nonlinear extensions

| Final notation | Meaning | Type/dimension | First definition target | Status |
|---|---|---|---|---|
| (\mathcal H(\mathbf c)) | nonlinear observation/forward map | map (\mathbb R^M\to\mathbb R^{N_y}) | Nonlinear-scope subsection | LOCKED |
| (\bar{\mathbf c}) | current Gauss--Newton iterate | vector in (\mathbb R^M) | Nonlinear-scope subsection | LOCKED |
| (\mathbf J_{\mathcal H}(\bar{\mathbf c})) | Jacobian of nonlinear map | (N_y\times M) matrix | Nonlinear-scope subsection | LOCKED |
| (\boldsymbol\Gamma) | residual/observation covariance | SPD (N_y\times N_y) matrix | Nonlinear-scope subsection | LOCKED |
| (\boldsymbol\Sigma_{\mathrm{GN}}) | local Gauss--Newton covariance | SPD (M\times M) matrix | Nonlinear-scope subsection | LOCKED |
| (C_{\mathcal H}) | local quadratic-remainder constant | positive scalar | Nonlinear bound | LOCKED |
| (B_\rho(\bar{\mathbf c})) | closed Euclidean neighbourhood of the linearisation point | subset of (\mathbb R^M) | Nonlinear proposition | LOCKED |
| (L_{\mathcal H}) | Lipschitz constant of the whitened Jacobian | nonnegative scalar | Nonlinear proposition | LOCKED |
| (\theta_{E,k}) | (k)-th candidate modulus multiplier | positive scalar | Continuum extension | LOCKED |
| (\mathbf u_k) | deterministic field for candidate (k) | field vector | Continuum extension | LOCKED |
| (w_k) | normalised likelihood weight | nonnegative, (\sum_kw_k=1) | Continuum extension | LOCKED |
| (\bar{\mathbf u}) | weighted field mean | field vector | Continuum extension | LOCKED |
| (\boldsymbol\Sigma_{\mathrm field}) | between-candidate field covariance plus discrepancy floor | field-space covariance matrix | Continuum extension | LOCKED |
| (\sigma_{\mathrm floor}) | maximum of (4\times10^{-3}) and nonlinear commissioning sensor RMSE | positive scalar | Continuum extension | LOCKED |

## Appendix-specific mechanics notation

| Final notation | Meaning | Type/dimension | Status |
|---|---|---|---|
| (\delta\kappa) | inclusion-diffusivity contrast | scalar | LOCKED |
| (\kappa_{\delta\kappa}(\mathbf x)) | spatial diffusivity field/tensor | define scalar versus tensor explicitly | VERIFY |
| (q_j(t)) | nonlinear modal coordinate | scalar | LOCKED |
| (\omega_j) | linear modal frequency | positive scalar | LOCKED |
| (\zeta) | modal damping ratio | nonnegative scalar | LOCKED |
| (\gamma_j) | cubic modal stiffness coefficient | scalar | LOCKED |
| (\beta_{\mathrm c}) | modal-coupling coefficient | scalar | LOCKED |
| (\mathbf r(\mathbf u;\theta_E)) | nonlinear equilibrium residual | vector | LOCKED |
| (\mathbf f_{\mathrm int},\mathbf f_{\mathrm ext}) | internal and external force vectors | vectors | LOCKED |
| (\mathbf f_e) | element internal-force contribution | vector, not scalar axial force | LOCKED |
| (s_e) | element stiffness multiplier | positive scalar | LOCKED |
| (A_e) | bar cross-sectional area | positive scalar | LOCKED |
| (L_{0,e},l_e(\mathbf u)) | reference and deformed element lengths | positive scalars | LOCKED |
| (\mathbf n_e(\mathbf u)) | deformed unit direction | vector | LOCKED |

## First-use audit status

### Methods resolved in Stage 2

- [x] Domain, field dimension, time blocks, block index and coefficient dimension precede the field expansion.
- [x] Basis fields, basis matrices, coefficient vectors, prior moments and interface parameters precede the posterior state.
- [x] Every observation object has a domain, dimension and noise model.
- [x] Heat wave numbers, source indices, spectral ranges and source coefficients are explicit.
- [x] Residual design, feature-wise normalisation, zero-column treatment and penalty scale match the implementation.
- [x] FE mass, stiffness, eigenvector, modulus-multiplier and modal dimensions are explicit.
- [x] Prior square root, whitened design, QR factors and posterior moments have stated dimensions.
- [x] Interface degrees of freedom, structured covariance, Nystr\"om factors and numerical SVD rank are distinct.
- [x] Prequential likelihood, likelihood mixture and MCMC target are defined before use.
- [x] Readout detection, event detection, false alarms and field-risk probabilities have explicit denominators.
- [x] The algorithm uses the defined interface matrices and acceptance rule; abstract (\mathcal G) and (\mathcal I_n) are removed.
- [x] Nonlinear map, Jacobian, covariance and continuum mixture symbols are locally defined.

### Algebraic Properties resolved in Stage 3

- [x] Batch QR and sequential rank-one conditioning use the Methods coefficient, covariance, design and
  observation notation; every matrix dimension is stated.
- [x] Positive definiteness is proved for the rank-one posterior covariance and structured interface covariance.
- [x] Exact full-rank whitening is separated from numerical SVD truncation.
- [x] The retained covariance (\mathbf C_{\mathrm I,n}^{(r_W)}) is distinguished from the original
  covariance (\mathbf C_{\mathrm I,n}); inverse, information-matrix and information-vector perturbation
  bounds are explicit.
- [x] Gaussian push-forward uses (\boldsymbol\Phi) only for bases and (F_{\mathrm N}) for the standard-normal CDF.
- [x] The finite-element proposition uses the Methods matrices, dimensionless multiplier, ordered eigenpairs
  and mass norm; its response, initial data, projection and tail are explicit.
- [x] The prequential proposition uses (\vartheta), (\mathcal L_N) and a locally defined compact calibration
  domain, limiting criterion, separated maximiser and convergence relation.
- [x] The nonlinear proposition states the ball, Jacobian dimensions, whitened Lipschitz condition,
  quadratic remainder and positive-definite Gauss--Newton covariance.

### Pending section rewrites

1. `sections/results.tex:11--33`: query points/DOFs, vectors in the relative error, indicator function,
   standard-normal CDF and marginal nature of coverage require definitions.
2. `sections/results.tex:287--289`: (\sigma_Q) is incorrectly described as Tikhonov regularisation.
3. `sections/results.tex:317--329`: (E) is a dimensionless multiplier in the implementation and
   (\nu=0.30) collides with innovation notation.
4. `sections/results.tex:329--335`: likelihood weights and mixture variance are used without a method definition.
5. `sections/additional_examples.tex:90--93`: (M) is simultaneously mass matrix and modal truncation count.
6. `sections/additional_examples.tex:196--202`: (\eta) collides with the interface parameter vector.
7. `sections/additional_examples.tex:205--213`: (f_e) is written as a vector-valued force but called an axial force.

## Stage 1 resolved technical definitions

1. **Residual normalisation.** Generic residual features use the feature-wise operator preconditioner
   (\mathbf D_{\mathrm op,n}); (\mathbf D_{\mathrm op,n}=\mathbf I) is the unnormalised case. The scale
   (\tau_{\mathrm R}) controls the residual penalty. The manuscript's unimplemented row normalisation (d_r)
   is deleted.
2. **Likelihood mixture.** Linear mechanics uses a discrete uniform prior on the equally spaced parameter grid,
   normalised prequential-likelihood weights, an eight-log-likelihood support window and deterministic thinning to
   at most 60 points. The mixture covariance contains conditional field covariance and between-parameter covariance.
3. **MCMC reference.** The comparison is a random-walk Metropolis--Hastings posterior for the scalar diffusivity
   under a uniform prior on the bounded calibration interval. The run uses 12,000 steps, discards 2,000 burn-in
   steps, thins by five, and uses proposal standard deviation (8\times10^{-4}). It retains 2,000 scalar samples;
   400 evenly spaced retained samples form the conditional-Gaussian field mixture. The observed acceptance rate is
   (0.5871). This experiment validates the scalar parameter marginalisation; it is not the paper's online inference
   algorithm. The Results rewrite will state agreement of the interval centres and the NLPD reduction. Coverage
   changes from (0.923) to (1.000), which is reported as increased dispersion rather than improved nominal coverage.
4. **Ablation identity.** The configuration currently called `mean-only handoff` sets
   (\sigma_{\mathrm I}=10^6). Its interface rows have negligible precision, so both transferred precision and the
   practical effect of the transferred mean vanish. It is renamed the **uninformative-interface ablation**. Its
   result identifies the effect of removing effective inter-block information transfer; it does not isolate
   covariance propagation alone.
5. **Detection denominators.** Readout detection counts ground-truth fault-affected scalar updates and the
   false-alarm rate counts all nominal scalar updates, including nominal sensors observed after a local sensor-fault
   onset. Event detection counts distinct post-damage sampling times and declares a detected time when any
   contemporaneous scalar readout crosses the gate. Tables and captions must label the aggregation level explicitly.
6. **Nystr\"om dimension.** (r_\eta) is the requested deterministic landmark/factor dimension;
   (\widetilde r_\eta) is zero when the correlated component is absent and is otherwise clipped by
   (m_{\mathrm I}). The algebraic rank is not assumed. The inverse-square-root action uses the numerical SVD rank
   (r_W) selected by the stated machine-precision threshold.
7. **Information error.** (e_{\mathrm info}) is the maximum of the relative Frobenius error in
   (\mathbf A^\top\mathbf A) and the relative Euclidean error in (\mathbf A^\top\mathbf b). Both precision and
   information-vector agreement are therefore certified.
8. **Mechanics parameter.** (\theta_E=E/E_0) is dimensionless throughout the linear mechanics experiments.

Stage 1 is complete. These definitions are binding inputs to the Methods rewrite.

## Acceptance checklist for the final manuscript

- [ ] No global notation table appears in the manuscript.
- [ ] Every symbol is defined locally before first substantive use.
- [ ] No symbol is silently repurposed across sections.
- [ ] Every vector and matrix has a recoverable dimension.
- [ ] Every covariance is distinguished from every stiffness, mass, and precision matrix.
- [ ] Pointwise marginal coverage is not presented as simultaneous field coverage.
- [ ] RMSE and relative (\ell^2) error have different names and formulas.
- [ ] (\lambda_{\mathrm R}) and (\sigma_{\mathrm I}) have distinct definitions and roles.
- [ ] The risk formula separates pointwise exceedance from general field functionals.
- [ ] Algorithm-only symbols are defined or replaced by explicit matrix objects.
- [ ] Appendix notation is locally self-contained without recreating a global table.
- [ ] Abstract and captions introduce no undefined notation or abbreviation.
