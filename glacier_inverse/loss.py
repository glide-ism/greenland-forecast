"""
Loss assembly (data misfit + prior) and RTO mean perturbations.

The per-product data misfits live on the Observation subclasses in
`observations.py`; this module keeps the shared numerical helpers, the prior
terms, and the `LossTerms` container. The same loss is used by deterministic
MAP (zero prior means) and RTO sampling (non-zero whitened-space means).
"""
import math
from dataclasses import dataclass, field
from typing import Optional

import torch

from ggapp.torch import GGaPPWhiten


def _huber(r, nu):
    """Huberized squared residual: sqrt(1 + (r/nu)^2) - 1 times nu^2."""
    return nu ** 2 * (torch.sqrt(1 + (r / nu) ** 2) - 1)


@dataclass
class PriorMeans:
    """Whitened-space prior means.

    For deterministic MAP, leave fields at None (they default to zero). For
    randomize-then-optimize, populate each field with N(0, I) draws shaped
    like the corresponding whitened parameter tensor.
    """
    z_bed:        Optional[torch.Tensor] = None
    z_bed_mean:   Optional[torch.Tensor] = None
    z_log_beta:   Optional[torch.Tensor] = None
    z_log_beta_mean: Optional[torch.Tensor] = None
    z_pbias:      Optional[torch.Tensor] = None
    # Temperature bias field: zero mean until the RTO migration wires it into
    # sample_like (its draw must be appended AFTER the existing draw order so
    # QMC dimension assignment stays stable).
    z_tbias:      Optional[torch.Tensor] = None
    z_log_mf:     Optional[torch.Tensor] = None
    z_log_rf:     Optional[torch.Tensor] = None
    # Precip-depletion scalars. Present so compute_prior can ask for their mean
    # uniformly; left out of sample_like (RTO does not yet perturb them), so they
    # default to a zero mean — i.e. no per-sample perturbation.
    z_tau:        Optional[torch.Tensor] = None
    z_z0:         Optional[torch.Tensor] = None
    # Enthalpy-model scalars: same status as tau/z0 — zero mean until the RTO
    # migration wires them into sample_like (new draws appended AFTER the
    # existing draw order).
    z_log_H_atm:   Optional[torch.Tensor] = None
    z_logit_cloud: Optional[torch.Tensor] = None

    @classmethod
    def zeros(cls) -> "PriorMeans":
        return cls()

    @classmethod
    def sample_like(cls, params) -> "PriorMeans":
        """Draw N(0, I) perturbations with the same shapes as `params`."""
        return cls(
            z_bed=torch.randn_like(params.z_bed),
            z_bed_mean=torch.randn_like(params.z_bed_mean),
            z_log_beta=torch.randn_like(params.z_log_beta),
            z_pbias=torch.randn_like(params.z_pbias),
            z_log_mf=torch.randn_like(params.z_log_mf),
            z_log_rf=torch.randn_like(params.z_log_rf),
        )

    def value(self, name: str, like: torch.Tensor) -> torch.Tensor:
        v = getattr(self, name)
        return torch.zeros_like(like) if v is None else v


# Display labels for the log banner, keyed by Observation.name. Unknown names
# fall back to the raw key so custom observations still log.
_LOG_LABELS = {
    "srf": "Srf", "vel": "U", "logvel": "logU", "extent": "Ext",
    "bed": "Bed", "snow": "Snow", "dhdt": "dHdt", "divide": "Div",
    "bedslope": "BSlope", "surge": "U+dHdt",
}


@dataclass
class LossTerms:
    """All loss terms from one evaluation.

    `data_terms` is keyed by Observation.name — one entry per observation the
    domain actually has (absent products simply have no entry). The historical
    `J_srf` ... `J_dhdt` accessors read from it, returning 0 for a missing
    product, so existing analysis code keeps working.
    """
    data_terms: dict = field(default_factory=dict)
    # Optional breakdown of composite terms, {term name: {part: float}} —
    # diagnostic only (already included in data_terms), printed by `log`.
    data_parts: dict = field(default_factory=dict)
    J_prior_bed:      torch.Tensor = None
    J_prior_bed_mean: torch.Tensor = None
    J_prior_beta:     torch.Tensor = None
    J_prior_pbias:    torch.Tensor = None
    J_prior_tbias:    torch.Tensor = None
    J_prior_h_atm:    torch.Tensor = None
    J_prior_cloud:    torch.Tensor = None
    J_prior_smb:      torch.Tensor = None
    J_prior_beta_mean: torch.Tensor = None

    def _term(self, name: str):
        if name in self.data_terms:
            return self.data_terms[name]
        return torch.zeros((), device=self.J_prior_bed.device) \
            if isinstance(self.J_prior_bed, torch.Tensor) else 0.0

    @property
    def J_srf(self): return self._term("srf")
    @property
    def J_vel(self): return self._term("vel")
    @property
    def J_extent(self): return self._term("extent")
    @property
    def J_bed(self): return self._term("bed")
    @property
    def J_snow(self): return self._term("snow")
    @property
    def J_dhdt(self): return self._term("dhdt")

    @property
    def J_data(self):
        return sum(self.data_terms.values())

    @property
    def J_prior(self):
        return (self.J_prior_bed + self.J_prior_bed_mean + self.J_prior_beta
                + self.J_prior_pbias + self.J_prior_tbias
                + self.J_prior_h_atm + self.J_prior_cloud + self.J_prior_smb
                + (self.J_prior_beta_mean if self.J_prior_beta_mean is not None else 0.0))

    @property
    def J(self):
        return self.J_data + self.J_prior

    def log(self, i: int) -> None:
        bar = "=" * 60
        print(bar)
        print(f"Iteration: {i}, Total Loss: {self.J.item():.2f}, "
              f"Data Loss: {float(self.J_data):.2f}, "
              f"Prior Loss: {self.J_prior.item():.2f}")
        print(", ".join(
            f"{_LOG_LABELS.get(name, name)} Loss: {float(term):.2f}"
            for name, term in self.data_terms.items()))
        for name, parts in self.data_parts.items():
            print(f"  {_LOG_LABELS.get(name, name)}: " + ", ".join(
                f"{k} {float(v):.2f}" for k, v in parts.items()))
        beta_mean = (f"Beta Mean Prior: {float(self.J_prior_beta_mean):.2f}, "
                     if self.J_prior_beta_mean is not None and float(self.J_prior_beta_mean) != 0.0 else "")
        print(f"Bed Prior: {float(self.J_prior_bed):.2f}, "
              f"Bed Mean Prior: {float(self.J_prior_bed_mean):.2f}, "
              f"Beta Prior: {float(self.J_prior_beta):.2f}, "
              f"{beta_mean}"
              f"Pbias Prior: {float(self.J_prior_pbias):.2f}, "
              f"Tbias Prior: {float(self.J_prior_tbias):.2f}, "
              f"H_atm Prior: {float(self.J_prior_h_atm):.2f}, "
              f"Cloud Prior: {float(self.J_prior_cloud):.2f}")
        print(bar)


_SMB_BLOCK = ("z_log_H_atm", "z_logit_cloud")


# Whitened-parameter -> prior-hyperparameter field, for effective-dimension
# resolution of the influence caps. Scalars (z_log_mf, ...) have d = 1.
_PRIOR_OF = {
    "z_bed": "bed_prior", "z_bed_mean": "mean_prior",
    "z_log_beta": "log_beta_prior", "z_log_beta_mean": "log_beta_mean_prior",
    "z_pbias": "pbias_prior",
    "z_tbias": "tbias_prior", "z_log_H_atm": "h_atm_prior",
    "z_logit_cloud": "cloud_prior",
}


def resolve_influence_caps(caps, config, ny: int, nx: int, dx: float) -> dict:
    """Resolve {name: C_z | (C_z, d)} to {name: (C_z, d_eff)}.

    C_z is the PER-MODE trust level (prior-stds per effective dof); the cap
    applied to the block's joint score norm is sqrt(d_eff)*C_z — a correctly
    specified likelihood's whitened score across d informed modes scales as
    sqrt(d), so without this a high-d field (tbias) would be rationed
    C_z/sqrt(d) per mode while a scalar got C_z. d_eff is the parameter
    prior's effective dof on the domain, d = max(1, 2*A/(pi*l^2)) (the nu=1
    Matern correlation area A_corr = pi*l^2/2) — computed automatically so a
    larger domain legitimately supports proportionally more structure and
    C_z keeps one meaning across blocks and ranges. Pass an explicit
    (C_z, d) tuple to override (e.g. non-nu=1 priors). NOTE the joint cap
    bounds the TOTAL budget, not concentration: the likelihood may spend
    sqrt(d)*C_z on one mode — inspect the fitted field (t_bias in the VTIs)
    for a single smooth swell vs structure at the prior's l.
    """
    out = {}
    A = ny * nx * dx * dx
    for name, spec in (caps or {}).items():
        if isinstance(spec, (tuple, list)):
            C, d = float(spec[0]), float(spec[1])
        else:
            C = float(spec)
            hp_name = _PRIOR_OF.get(name)
            hp = getattr(config, hp_name) if hp_name else None
            d = max(1.0, 2.0 * A / (math.pi * hp.l ** 2)) if hp is not None \
                else 1.0
        out[name] = (C, d)
    return out


_INFLUENCE_TRANSFERS = {
    # psi(x): score gain at demand x = |g_data|/C~. Near-identity for x << 1;
    # the tail encodes how displacement scales with likelihood demand at
    # equilibrium — tanh: bounded (||z*|| <= C_z); log: C_z per e-fold
    # (||z*|| = C_z*log(1+x), exponential information per sigma, defeasible).
    "tanh": math.tanh,
    "log": math.log1p,
}


def whitened_prior_centers(priors, params, physical, names=None) -> dict:
    """{z name: c} for the blocks whose prior term is 1/2|z - c|^2 with a
    centre c that is not zero: the two hierarchical fields, whose prior is on
    the fluctuation about a separately optimized mean field (compute_prior).

      z_bed       c = Whiten_bed(bed_mean)
      z_log_beta  c = Whiten_log_beta(m), centred two-field mode only

    Pass the result to `apply_influence_control(centers=)`, which otherwise
    takes every block's prior gradient as loss_scale*z and so counts the
    attraction to the mean field as data. `names` limits the work to the
    blocks that are actually controlled (one whitening each, milliseconds).
    Detached; RTO's whitened prior means would add to these.
    """
    want = (lambda n: True) if names is None else (lambda n: n in names)
    out = {}
    with torch.no_grad():
        if want("z_bed"):
            out["z_bed"] = GGaPPWhiten.apply(priors.bed_model, physical.bed_mean.detach())
        if (want("z_log_beta")
                and getattr(priors, "log_beta_mean_model", None) is not None
                and not priors.log_beta_mean_additive):
            m = priors.log_beta_mean_from_whitened(params.z_log_beta_mean.detach())
            out["z_log_beta"] = GGaPPWhiten.apply(priors.log_beta_model, m)
    return out


def apply_influence_control(params, *, loss_scale: float, eta: float = 1.0,
                            caps: dict = None,
                            transfer: str = "tanh",
                            centers: dict = None,
                            ema=0.0, state: dict = None) -> dict:
    """Likelihood-side influence control on whitened parameter blocks —
    gradient surgery after a full backward pass. Two mechanisms, composable:

    * `eta` — semi-modular tempering of the enthalpy SMB block
      (z_log_H_atm, z_logit_cloud): the DATA component of the gradient is
      scaled by eta, the prior component untouched. eta = 1 no-op (full
      Bayes), eta = 0 cut posterior. Fragile in practice: the balancing eta
      scales with the (state-dependent) misspecified pull, so it needs
      per-problem calibration.

    * `caps` — influence-limited (robust, Huber-psi-style) cap, per
      parameter: {z_attr_name: C_z} with C_z in PRIOR-STD units. The block's
      whitened data score is radially transformed,

          g_data  <-  C~ * psi(|g_data| / C~) * g_data/|g_data|,
          C~ = loss_scale * C_z,   psi per `transfer`,

      i.e. adaptive tempering eta(w) = psi(x)/x, x = |g_data|/C~ — near 1
      for plausible demands, engaging only when the likelihood would carry
      the block out of its typical set (the discount read as an implausible
      request of the misspecified model). At stationarity
      g_prior = -C~*psi(x*), so:
        transfer="tanh": ||z*|| <= C_z REGARDLESS of demand (bounded
          influence — magnitude beyond the cap carries nothing; C_z ~ 2-3);
        transfer="log":  ||z*|| = C_z*log(1+x*) — C_z prior-stds PER E-FOLD
          of demand (exponential information per sigma; the flawed-model
          hypothesis is defeasible; C_z is a rate, ~0.2-0.5).
      Both are stated in prior geometry, need no pull-table calibration, and
      transfer across domains unchanged. Direction is preserved (the data
      still says WHERE, just not how far). Cap values may be C_z floats
      (d = 1) or (C_z, d) tuples — pass caps through
      `resolve_influence_caps` so many-dof GP blocks get the sqrt(d_eff)
      budget (C_z stays the per-mode trust level). Lineage:
      bounded/redescending influence functions (Huber), generalized Bayes
      under misspecification (Jewson, Smith & Holmes 2018; beta/gamma-
      divergence posteriors). Pure structural absorbers (log_beta, pbias)
      may stay uncapped; capping a PHYSICALLY MEANINGFUL absorber (tbias —
      to be validated against field observations) turns it into a bounded
      absorber, the eps_max move: honest prior sigma first, cap as the
      misspecification guard.

    In both cases the prior gradient is analytic, loss_scale * (z - c), so
    the data component separates from one backward pass. The centre c is
    zero for every block except the hierarchical ones (z_bed about bed_mean,
    centred two-field z_log_beta): pass `centers=whitened_prior_centers(...)`
    when one of those is controlled. Without it their attraction to the mean
    field is counted as data and discounted with it, and the cap's set is
    centred on a zero field instead of on the mean (the state of the code
    before 2026-11-15; `centers=None` reproduces it bit for bit). For those
    two blocks the split is exact only up to the Map/Whiten round trip. When both are set for a parameter, eta applies first,
    then the cap. The fixed point is that of a non-conservative field (same
    formal status as the warm-started profiled nuisances); the pull-table
    stationarity test applies blockwise.

    `ema` (a float for every capped parameter, or {name: beta}; 0 = off, bit
    for bit) smooths the cap's multiplier in time: the applied
    eta_bar <- beta*eta_bar + (1 - beta)*psi(x)/x, held in the caller's
    `state` dict ({name: eta_bar}; an empty dict starts from the first
    value, so clear it to restart, e.g. at a new multigrid level). Why:
    psi(x)/x follows the instantaneous gradient norm, which swings between
    iterations (delta level 2: x 134-240 over eight steps) and falls as the
    fit improves, so the data's effective step lr*eta jitters and drifts
    upward toward the stability limit near an optimum. The fixed points are
    unchanged (eta_bar = eta there); what is given up is the per-step bound
    on the applied score, which holds for the average instead.

    Returns {name: x} saturation factors (x = |g_data|/C~) for the capped
    parameters — the audit trail of how implausible the likelihood's current
    request is (x <= 1: essentially full Bayes; x >> 1: pinned near the C_z
    contour).
    """
    if not (0.0 <= eta <= 1.0):
        raise ValueError(
            f"smb_data_influence must be in [0, 1] (1 = full Bayes, "
            f"0 = cut posterior), got {eta!r}")
    caps = caps or {}
    psi = _INFLUENCE_TRANSFERS.get(transfer)
    if psi is None:
        raise ValueError(
            f"influence_transfer must be one of "
            f"{tuple(_INFLUENCE_TRANSFERS)}, got {transfer!r}")
    norm_caps = {}
    for name, spec in caps.items():
        if not hasattr(params, name):
            raise ValueError(
                f"influence_cap key {name!r} is not a whitened parameter "
                f"(expected a WhitenedParameters attribute name like "
                f"'z_log_H_atm')")
        C, d = spec if isinstance(spec, (tuple, list)) else (spec, 1.0)
        if not (C > 0.0) or not (d >= 1.0):
            raise ValueError(
                f"influence_cap[{name!r}] needs C > 0 and d >= 1, "
                f"got C={C!r}, d={d!r}")
        norm_caps[name] = (float(C), float(d))
    caps = norm_caps
    centers = centers or {}
    betas = {name: float(ema.get(name, 0.0) if isinstance(ema, dict) else ema)
             for name in caps}
    if any(not (0.0 <= b < 1.0) for b in betas.values()):
        raise ValueError(f"influence ema must be in [0, 1), got {ema!r}")
    if any(b > 0.0 for b in betas.values()) and state is None:
        raise ValueError(
            "influence ema > 0 needs a `state` dict that the caller keeps "
            "between iterations")
    sat = {}
    with torch.no_grad():
        for name in dict.fromkeys(list(_SMB_BLOCK) + list(caps)):
            temper = name in _SMB_BLOCK and eta != 1.0
            C = caps.get(name)
            if not temper and C is None:
                continue    # untouched: keep the gradient bit-identical
            z = getattr(params, name)
            if z.grad is None:
                continue
            c = centers.get(name)
            g_prior = loss_scale * (z.detach() if c is None else z.detach() - c)
            g_data = z.grad - g_prior
            if temper:
                g_data = eta * g_data
            if C is not None:
                C_z, d = C
                C_t = loss_scale * C_z * math.sqrt(d)
                n = float(g_data.norm())
                x = n / C_t
                sat[name] = x
                if n > 0.0:
                    scale = C_t * psi(x) / n          # = psi(x)/x
                    beta = betas[name]
                    if beta > 0.0:
                        prev = state.get(name)
                        if prev is not None:
                            scale = beta * prev + (1.0 - beta) * scale
                        state[name] = scale
                    g_data = g_data * scale
            z.grad.copy_(g_data + g_prior)
    return sat


def surge_quadrature(surge_type, labels, alpha_surge, alpha_nonsurge, n_nodes=10):
    """Quadrature for the per-glacier mosaic under-read factor eta ~ Beta(alpha, 1).

    Gauss-Legendre in u = eta^alpha, which is Uniform(0, 1) under the prior:
    eta_k = u_k^(1/alpha), w_k = the GL weight on [0, 1]. The weights sum to
    1 for every alpha and the nodes sit at the prior's quantiles (u from
    0.013 to 0.987 at 10 nodes). Gauss-Legendre directly in eta (the
    historical form) has no node above eta = 0.987 and, for alpha >~ 20,
    puts the prior's mass between its nodes: at alpha = 200 the nodes held
    49% of it, nearly all on eta = 0.987, so every glacier was fitted ~1.3%
    fast. Consequence of quantile nodes: an under-read beyond the prior's
    1.3% quantile is not representable (alpha 2: eta >= 0.11; alpha 20:
    eta >= 0.80).

    alpha_surge / alpha_nonsurge = None: that class of glacier (RGI
    surge_type == 3 / any other) gets no eta at all; its pixels' labels are
    set to -1 and scored at eta = 1 exactly. Why this matters: one eta per
    glacier against all its pixels makes a uniform speed-up cost only the
    prior's (alpha - 1) ln(U_mod / U_obs) nats, independent of the glacier's
    size, so any alpha leaves a large glacier's speed level effectively free.

    Returns (labels, eta_nodes (K, G), log_w (K, G)).
    """
    import numpy as np
    from numpy.polynomial.legendre import leggauss

    surge = surge_type == 3
    on = (surge & (alpha_surge is not None)) | (~surge & (alpha_nonsurge is not None))
    a_s = 1.0 if alpha_surge is None else float(alpha_surge)
    a_n = 1.0 if alpha_nonsurge is None else float(alpha_nonsurge)
    alpha = torch.where(surge, a_s, a_n).to(device=labels.device, dtype=torch.float32)
    x, w = leggauss(n_nodes)
    u = torch.tensor((x + 1) / 2, device=labels.device, dtype=torch.float32)
    eta = u[:, None] ** (1.0 / alpha[None, :])
    log_w = torch.tensor(np.log(w / 2), device=labels.device,
                         dtype=torch.float32)[:, None].expand_as(eta)
    keep = (labels >= 0) & on.to(labels.device)[labels.clamp(min=0)]
    return torch.where(keep, labels, torch.full_like(labels, -1)), eta, log_w


def marginal_velocity_log_likelihood(
    u_obs,          # (N, 2) observed velocity, flattened raster
    u_mod,          # (N, 2) modeled velocity
    sigma,          # (N,)   per-pixel noise scale
    labels,         # (N,)   long, glacier id per pixel, < 0 = fitted at eta = 1
    eta_nodes,      # (K, n_glaciers) quadrature nodes on (0, 1], per glacier
    log_w_eff,      # (K, n_glaciers) log quadrature weights (prior mass per node)
    nu,             # pseudo-Huber threshold
    lamda,
    scale
):
    """Per-glacier marginal velocity penalty, tempered OUTSIDE the marginal.

    Each labeled glacier carries an unknown factor eta in (0, 1] by which the
    observed mosaic may underestimate the model speed (surge quiescence,
    tracking failure). The likelihood is marginalized over eta in its own
    units — per-pixel pseudo-Huber costs in nats at the stated `sigma` — so
    the pixels of a glacier collectively decide which eta dominates the
    integral, and only the resulting log-marginal is multiplied by the
    tempering weight `scale * lamda`:

        loss = scale*lamda * sum_g [ -log sum_k w_k P(eta_k | g) exp(-c_g(eta_k)) ]

    Tempering the pixel costs *inside* the integral instead (the historical
    form) inflates the effective sigma by 1/sqrt(scale*lamda) (~250x), leaves
    the integrand flat in eta, and collapses the term to the prior average
    E_eta[c(eta)] — a symmetric bowl centred on U_mod = E[eta]/E[eta^2] U_obs,
    which is the opposite of the intended one-sided tolerance.

    The nodes are per glacier (see `surge_quadrature`): w_k is the prior mass
    each node stands for, so the prior is already in the weights. Pixels
    with label < 0 (unlabeled, or a glacier class whose alpha is None) are
    scored at eta = 1.
    """

    K, n_glaciers = log_w_eff.shape
    labeled = labels >= 0

    # --- labeled pixels: marginalized likelihood ---
    u_obs_l = u_obs[labeled]                # (M, 2)
    u_mod_l = u_mod[labeled]                # (M, 2)
    sigma_l = sigma[labeled]                # (M,)
    lab     = labels[labeled]               # (M,)

    # residual at each quadrature node: (K, M, 2), with each pixel's own
    # glacier's nodes (K, M, 1); u_obs_l broadcasts as (1, M, 2)
    r = u_obs_l.unsqueeze(0) - eta_nodes[:, lab].unsqueeze(-1) * u_mod_l.unsqueeze(0)

    # normalized residual magnitude squared: (K, M)
    r2 = (r / sigma_l[None, :, None]).square().sum(dim=-1)

    # pseudo-Huber negative log-likelihood per pixel per node, in nats
    # (untempered — see the docstring): (K, M)
    phl = (nu ** 2) * (torch.sqrt(1.0 + r2 / nu ** 2) - 1.0)

    # segment sum by glacier label: (K, M) -> (K, n_glaciers)
    per_glacier = torch.zeros(K, n_glaciers, device=u_obs.device, dtype=torch.float32)
    per_glacier.scatter_add_(1, lab.unsqueeze(0).expand(K, -1), phl)

    # Marginalize the per-glacier likelihood over eta: `per_glacier` is a
    # positive penalty (negative log-likelihood), so the marginal penalty is
    #   -log sum_k w_k P(eta_k) exp(-cost_k) = -logsumexp(-cost + log_w_eff).
    # (A `+logsumexp(+cost + log_w_eff)` coincides with this only while
    # per-glacier costs are << 1 nat; at larger costs it tends to the WORST
    # eta instead of the best.) The tempering weight is applied afterwards.
    marginal = -torch.logsumexp(-per_glacier + log_w_eff, dim=0)  # (n_glaciers,)
    ll_labeled = scale * lamda * marginal.sum()

    # --- unlabeled pixels: standard likelihood at eta = 1 ---

    if (~labeled).any():
        r_ul = u_obs[~labeled] - u_mod[~labeled]
        r2_ul = (r_ul / sigma[~labeled, None]).square().sum(dim=-1)
        ll_unlabeled = scale * lamda * (nu ** 2) * (torch.sqrt(1.0 + r2_ul / nu ** 2) - 1.0)
        ll_labeled = ll_labeled + ll_unlabeled.sum()

    return ll_labeled


def hypsometric_position(labels, dem):
    """Along-flow coordinate zeta in [0, 1] per labelled glacier: the fraction
    of the glacier's own pixels lying below each pixel (0 at the toe, 1 at the
    head). An elevation rank rather than a normalized elevation, so one high
    summit or DEM outlier does not compress the trunk into zeta << 1, and the
    toe and head halves of every glacier have equal area. Unlabelled pixels
    (label < 0) get 0. Static; no gradient.

    labels: (ny, nx) long; dem: (ny, nx). Returns (ny, nx) float32.
    """
    lab = labels.reshape(-1)
    z = dem.reshape(-1).to(torch.float64)
    on = lab >= 0
    zeta = torch.zeros(lab.shape[0], device=lab.device, dtype=torch.float32)
    if not bool(on.any()):
        return zeta.reshape(labels.shape)
    idx = torch.nonzero(on, as_tuple=True)[0]
    l, e = lab[idx], z[idx]
    # sort by (label, elevation): elevation mapped into [0, 1) inside each label
    span = (e.max() - e.min()).clamp(min=1.0)
    order = torch.argsort(l.to(torch.float64) + 0.999999 * (e - e.min()) / span)
    ls = l[order]
    n = int(lab.max()) + 1
    count = torch.zeros(n, device=lab.device, dtype=torch.long)
    count.scatter_add_(0, ls, torch.ones_like(ls))
    start = torch.cumsum(count, 0) - count
    rank = torch.arange(ls.shape[0], device=lab.device) - start[ls]
    pos = rank.to(torch.float32) / (count[ls] - 1).clamp(min=1).to(torch.float32)
    zeta[idx[order]] = pos
    return zeta.reshape(labels.shape)


def surge_quadrature_two_factor(surge_type, labels, alpha_head, alpha_toe, n_nodes=10):
    """Quadrature for the two-factor (along-flow) surge under-read model.

    Surge-type glaciers (RGI surge_type == 3) carry two factors,
    eta_head ~ Beta(alpha_head, 1) and eta_toe ~ Beta(alpha_toe, 1),
    independent, and the mosaic is modelled as

        U_obs = [eta_toe (1 - zeta) + eta_head zeta] U_mod,

    zeta the glacier's `hypsometric_position`. Same Gauss-Legendre rule in
    u = eta^alpha as `surge_quadrature`, per factor, so the smallest
    representable factor is u_min^(1/alpha) (10 nodes: 0.013^(1/alpha), i.e.
    0.65 at alpha = 10, 0.11 at alpha = 2, 0.013 at alpha = 1). A quiescent
    surge-type tongue can be nearly stagnant, so the toe wants alpha ~ 1-2.

    Returns (labels, eta_head (K,), eta_toe (K,), log_w (K,)): labels are -1
    on every pixel that is not on a surge-type glacier; the tensor-product
    node (i, j) has log weight log_w[i] + log_w[j].
    """
    import numpy as np
    from numpy.polynomial.legendre import leggauss

    x, w = leggauss(n_nodes)
    u = torch.tensor((x + 1) / 2, device=labels.device, dtype=torch.float32)
    eta_head = u ** (1.0 / float(alpha_head))
    eta_toe = u ** (1.0 / float(alpha_toe))
    log_w = torch.tensor(np.log(w / 2), device=labels.device, dtype=torch.float32)
    surge = (surge_type == 3).to(labels.device)
    keep = (labels >= 0) & surge[labels.clamp(min=0)]
    return torch.where(keep, labels, torch.full_like(labels, -1)), eta_head, eta_toe, log_w


class _TwoFactorCost(torch.autograd.Function):
    """Per-glacier pseudo-Huber cost at every (eta_head_i, eta_toe_j) node,

        c[i, j, g] = sum_{pixels of g} huber(|obs - eta_head_i head - eta_toe_j toe| / sigma),

    with a hand-written backward that recomputes the residuals one toe node at
    a time. Plain autograd would retain the (K, K, M, 2) residual stack and
    its Huber intermediates (several GB on a domain with ~1e6 surge-type
    pixels); this keeps both passes at O(K M). First derivatives only.
    """

    @staticmethod
    def _residual(obs, head, toe, sigma, eta_head, eta_toe_j):
        K = eta_head.shape[0]
        r = (obs - eta_toe_j * toe).unsqueeze(0) - eta_head.view(K, 1, 1) * head.unsqueeze(0)
        r = r / sigma[None, :, None]
        return r, r.square().sum(dim=-1)                 # (K, M, 2), (K, M)

    @staticmethod
    def forward(ctx, obs, head, toe, sigma, lab, eta_head, eta_toe, nu, n_glaciers):
        K = eta_head.shape[0]
        out = obs.new_zeros(K, K, n_glaciers)
        idx = lab.unsqueeze(0).expand(K, -1)
        for j in range(K):
            _, r2 = _TwoFactorCost._residual(obs, head, toe, sigma, eta_head, eta_toe[j])
            out[:, j].scatter_add_(1, idx, (nu ** 2) * (torch.sqrt(1.0 + r2 / nu ** 2) - 1.0))
        ctx.save_for_backward(obs, head, toe, sigma, lab, eta_head, eta_toe)
        ctx.nu = nu
        return out

    @staticmethod
    def backward(ctx, g):
        obs, head, toe, sigma, lab, eta_head, eta_toe = ctx.saved_tensors
        nu = ctx.nu
        K = eta_head.shape[0]
        g_obs = torch.zeros_like(obs)
        g_head = torch.zeros_like(head)
        g_toe = torch.zeros_like(toe)
        for j in range(K):
            r, r2 = _TwoFactorCost._residual(obs, head, toe, sigma, eta_head, eta_toe[j])
            # d huber / d(obs - prediction), weighted by the upstream gradient
            d = r * (g[:, j][:, lab] / torch.sqrt(1.0 + r2 / nu ** 2)).unsqueeze(-1) \
                / sigma[None, :, None]
            s = d.sum(dim=0)
            g_obs += s
            g_head -= (eta_head.view(K, 1, 1) * d).sum(dim=0)
            g_toe -= eta_toe[j] * s
        return g_obs, g_head, g_toe, None, None, None, None, None, None


def marginal_velocity_two_factor(
    u_obs,          # (M, 2) observed velocity on surge-type pixels
    u_head,         # (M, 2) zeta * modelled velocity
    u_toe,          # (M, 2) (1 - zeta) * modelled velocity
    sigma,          # (M,)   per-pixel noise scale
    labels,         # (M,)   long glacier id, all >= 0
    n_glaciers,
    eta_head,       # (K,) nodes of the head factor
    eta_toe,        # (K,) nodes of the toe factor
    log_w,          # (K,) log quadrature weights (prior mass per node), per factor
    nu,
    lamda,
    scale,
):
    """Two-factor counterpart of `marginal_velocity_log_likelihood`: each
    surge-type glacier is marginalized over (eta_head, eta_toe) on the
    tensor-product grid, in the likelihood's own units, and tempered by
    `scale * lamda` afterwards. The residual is linear in both factors, so in
    whitened coordinates it stays exact inside a glacier:
    z = W(m U_obs) - eta_head W(m zeta U_mod) - eta_toe W(m (1 - zeta) U_mod).

    Returns (loss, post): post = {"labels", "eta_head", "eta_toe"} holds the
    posterior-mean factors of every glacier that has pixels (detached) — the
    audit trail of how much under-read each end was granted.
    """
    K = eta_head.shape[0]
    cost = _TwoFactorCost.apply(u_obs, u_head, u_toe, sigma, labels,
                                eta_head, eta_toe, nu, n_glaciers)       # (K, K, G)
    logit = (-cost + log_w.view(K, 1, 1) + log_w.view(1, K, 1)).reshape(K * K, n_glaciers)
    marginal = -torch.logsumexp(logit, dim=0)
    with torch.no_grad():
        p = torch.softmax(logit, dim=0).reshape(K, K, n_glaciers)
        present = torch.unique(labels)
        post = {
            "labels": present,
            "eta_head": (p.sum(dim=1) * eta_head.view(K, 1)).sum(dim=0)[present],
            "eta_toe": (p.sum(dim=0) * eta_toe.view(K, 1)).sum(dim=0)[present],
        }
    return scale * lamda * marginal.sum(), post


def surge_alpha(surge_type, labels, alpha_surge, alpha_nonsurge):
    """Which pixels carry an under-read factor, and its Beta(alpha, 1) exponent.

    The class selection of `surge_quadrature` without the quadrature:
    alpha_surge / alpha_nonsurge = None gives that class (RGI surge_type == 3
    / any other) no factor. Returns (labels with -1 on every pixel without a
    factor, alpha (n_glaciers,) float32).
    """
    surge = (surge_type == 3).to(labels.device)
    on = (surge & (alpha_surge is not None)) | (~surge & (alpha_nonsurge is not None))
    a_s = 1.0 if alpha_surge is None else float(alpha_surge)
    a_n = 1.0 if alpha_nonsurge is None else float(alpha_nonsurge)
    alpha = torch.where(surge, a_s, a_n).to(device=labels.device, dtype=torch.float32)
    keep = (labels >= 0) & on[labels.clamp(min=0)]
    return torch.where(keep, labels, torch.full_like(labels, -1)), alpha


def _box_log_qp(A, b, alpha, eta, tol=1e-13, max_sweeps=500, lower=None):
    """Per glacier, argmin over eta in (0, 1]^F (or [lower, 1]^F with
    `lower` (F, G) in [0, 1]) of

        1/2 eta' A eta - b' eta - sum_f alpha_f ln eta_f,

    A (F, F, G) symmetric PSD, b, alpha (> 0), eta (F, G), float64. Cyclic
    coordinate descent with the exact 1-D minimizer (the positive root of
    A_ff x^2 - c x - alpha = 0, clipped at 1): monotone, no step size, and
    exact in one sweep for F = 1. Tiny (no pixels involved), so it runs on
    the CPU.
    """
    A, b, alpha, eta = A.cpu(), b.cpu(), alpha.cpu(), eta.cpu().clone()
    if lower is not None:
        lower = lower.cpu().to(eta.dtype)
    F = eta.shape[0]
    for _ in range(max_sweeps if F > 1 else 1):
        change = 0.0
        for f in range(F):
            c = b[f].clone()
            for j in range(F):
                if j != f:
                    c -= A[f, j] * eta[j]
            s = torch.sqrt(c * c + 4.0 * A[f, f] * alpha[f])
            new = torch.where(c > 0, (c + s) / (2.0 * A[f, f]), 2.0 * alpha[f] / (s - c))
            new = new.clamp(max=1.0)
            if lower is not None:
                new = torch.maximum(new, lower[f])
            change = max(change, float((new - eta[f]).abs().max()))
            eta[f] = new
        if change <= tol:
            break
    return eta


def profile_surge_factors(u_obs, basis, sigma, labels, alpha, nu,
                          tol=1e-6, max_passes=100, eta_min=None):
    """Per-glacier optimum of the under-read factors (no gradient).

    For every glacier g, minimizes over eta in (0, 1]^F

        f_g(eta) = sum_{pixels of g} huber(|u_obs - sum_f eta_f basis_f| / sigma)
                   - sum_f alpha_f ln eta_f,

    i.e. the MAP of eta in the coordinate ln eta, where the Beta(alpha, 1)
    prior is exponential with rate alpha: alpha nats per e-fold of under-read.
    f_g is convex (the pseudo-Huber of a residual linear in eta, plus a log
    barrier), so the minimizer is unique. Solved by majorize-minimize: each
    pass replaces the pseudo-Huber by its quadratic majorizer at the current
    eta (IRLS weights w = 1/sqrt(1 + r^2/nu^2)) and minimizes the resulting
    F-dimensional problem exactly (`_box_log_qp`), so f_g decreases every
    pass; one pass costs one sweep over the pixels. The normal equations are
    accumulated in float64.

    u_obs (M, 2); basis: sequence of F (M, 2) stacks; sigma (M,); labels (M,)
    long, all >= 0; alpha (F, G) > 0. `eta_min` (F, G) or (G,) in [0, 1]
    restricts each glacier's factors to [eta_min, 1] (`surge_factor_floor`);
    the problem stays convex. Returns (eta (F, G) in u_obs's dtype,
    {"passes", "converged"}).
    """
    F = len(basis)
    G = alpha.shape[-1]
    dev = u_obs.device
    with torch.no_grad():
        a = alpha.to(device=dev, dtype=torch.float64).reshape(F, G)
        if not bool((a > 0).all()):
            raise ValueError("profile_surge_factors: alpha must be > 0")
        eta = torch.ones(F, G, device=dev, dtype=torch.float64)
        lower = None
        if eta_min is not None:
            lower = eta_min.to(device=dev, dtype=torch.float64).expand(F, G).clamp(0.0, 1.0)
        if labels.numel() == 0:
            return eta.to(u_obs.dtype), {"passes": 0, "converged": True}
        inv = 1.0 / sigma.square()
        pp = {(f, j): (basis[f] * basis[j]).sum(-1) * inv
              for f in range(F) for j in range(f, F)}
        po = [(basis[f] * u_obs).sum(-1) * inv for f in range(F)]
        converged = False
        for it in range(1, max_passes + 1):
            e = eta.to(u_obs.dtype)
            pred = e[0][labels].unsqueeze(-1) * basis[0]
            for f in range(1, F):
                pred = pred + e[f][labels].unsqueeze(-1) * basis[f]
            r2 = ((u_obs - pred) / sigma.unsqueeze(-1)).square().sum(-1)
            w = torch.rsqrt(1.0 + r2 / nu ** 2)
            A = torch.zeros(F, F, G, device=dev, dtype=torch.float64)
            b = torch.zeros(F, G, device=dev, dtype=torch.float64)
            for f in range(F):
                b[f].index_add_(0, labels, (w * po[f]).double())
                for j in range(f, F):
                    A[f, j].index_add_(0, labels, (w * pp[f, j]).double())
                    if j != f:
                        A[j, f] = A[f, j]
            new = _box_log_qp(A, b, a, eta, lower=lower).to(dev)
            delta = float((new - eta).abs().max())
            eta = new
            if delta <= tol:
                converged = True
                break
    return eta.to(u_obs.dtype), {"passes": it, "converged": converged}


def profiled_velocity_log_likelihood(
    u_obs,          # (N, 2) observed velocity
    basis,          # sequence of F (N, 2) stacks; their sum is the modelled velocity
    sigma,          # (N,)   per-pixel noise scale
    labels,         # (N,)   long glacier id; < 0 = no factor (scored at eta = 1)
    alpha,          # (F, G) Beta(alpha, 1) exponent per factor and glacier
    nu,
    lamda,
    scale,
    eta_min=None,   # (G,) or (F, G): lower bound on the factors (surge_factor_floor)
):
    """Velocity penalty with the per-glacier under-read factors PROFILED
    (optimized) rather than marginalized:

        loss = scale*lamda * sum_g min_eta [ c_g(eta) - sum_f alpha_f ln eta_f ],

    c_g the glacier's pseudo-Huber cost in nats, eta in (0, 1]^F. F = 1 with
    basis (U_mod,) is the single-factor model; F = 2 with basis
    (zeta U_mod, (1 - zeta) U_mod) the two-factor along-flow model.

    Why profile (2026-11-18): on any sizeable glacier the likelihood in eta
    is several times narrower than the spacing of the fixed prior-quantile
    quadrature nodes (delta Gakona, 11,233 pixels: posterior sd 0.02 against
    a node spacing of 0.12), so the "marginal" is a nearest-node search: no
    factor below 0.013^(1/alpha), value errors of 20-50 nats per glacier,
    and a gradient w.r.t. the modelled velocity 19-220% off the true
    marginal's, with a spurious force on each glacier's speed level of 10-17x
    the true one and of either sign. The profile has no nodes. Against a
    converged quadrature of the true marginal its gradient is within 0.2-7%
    on the large delta glaciers; the difference is the Occam (log-det) term,
    ~1 nat per glacier, omitted here as for the profiled logit nuisance.

    The coordinate matters (a MAP is not parametrization-invariant): the
    penalty alpha ln(1/eta) is the MAP in ln eta, and it is the one that
    reproduces the marginal's cost of a uniform model speed-up, alpha nats
    per e-fold per factor (the MAP in eta charges alpha - 1; the MAP in the
    quadrature variable u = eta^alpha charges nothing — plain maximum
    likelihood, a free speed level). A data-poor glacier sits at eta = 1,
    i.e. the plain likelihood, where the marginal would be slightly softer.

    eta is detached: the gradient is the envelope gradient (the partial
    derivative at the optimum), exact because the inner problem is solved to
    convergence. Returns (loss, post): post = {"labels" (glaciers with
    pixels), "eta" (F, n_present), "passes", "converged"}.
    """
    F = len(basis)
    labeled = labels >= 0
    lab = labels[labeled]
    o = u_obs[labeled]
    B = [x[labeled] for x in basis]
    s = sigma[labeled]
    # `nu` may be a per-row (N,) tensor: rows from products with different
    # pseudo-Huber thresholds profiled together (the joint velocity + dh/dt
    # flux factor). A scalar takes the historical path unchanged.
    per_row = torch.is_tensor(nu) and nu.dim() > 0
    nu_unlabeled = nu[~labeled] if per_row else nu
    if per_row:
        nu = nu[labeled]

    eta, info = profile_surge_factors(o.detach(), [x.detach() for x in B], s, lab, alpha, nu,
                                      eta_min=eta_min)
    pred = eta[0][lab].unsqueeze(-1) * B[0]
    for f in range(1, F):
        pred = pred + eta[f][lab].unsqueeze(-1) * B[f]
    r2 = ((o - pred) / s.unsqueeze(-1)).square().sum(dim=-1)
    cost = ((nu ** 2) * (torch.sqrt(1.0 + r2 / nu ** 2) - 1.0)).sum()
    present = torch.unique(lab)
    a = alpha.to(device=eta.device, dtype=eta.dtype).reshape(F, -1)
    prior = -(a[:, present] * torch.log(eta[:, present])).sum()
    J = scale * lamda * (cost + prior)

    if (~labeled).any():
        mod = basis[0][~labeled]
        for f in range(1, F):
            mod = mod + basis[f][~labeled]
        r2_ul = ((u_obs[~labeled] - mod) / sigma[~labeled, None]).square().sum(dim=-1)
        J = J + (scale * lamda * (nu_unlabeled ** 2)
                 * (torch.sqrt(1.0 + r2_ul / nu_unlabeled ** 2) - 1.0)).sum()

    return J, {"labels": present, "eta": eta[:, present], **info}


def surge_factor_floor(speed, labels, n_glaciers, max_excess, quantile=0.99):
    """Lower bound on each glacier's under-read / flux factor from an ABSOLUTE
    cap on the speed-up it implies:

        eta_g >= U_g / (U_g + max_excess),

    U_g the `quantile` of the glacier's observed speed (its fast end). With
    observed = eta * model the model exceeds the observation by
    obs * (1/eta - 1), so the bound keeps that excess under `max_excess`
    (m/yr) at speed U_g and proportionally less where the glacier is slower.
    Why absolute: a quiescent deficit is bounded by the balance velocity —
    tens to hundreds of m/yr on glaciers that are not already fast — while a
    ratio prior lets a glacier observed at km/yr run km/yr faster at the
    same price as a slow one (st_elias 2026-11: Hubbard and Seward-Malaspina
    +740 / +760 m/yr over their > 1 km/yr cells at fitted factors of 0.66 /
    0.62 that look ordinary next to the inland surge glaciers' 0.1-0.7,
    whose excess is typically 150-200 m/yr). A hard bound, so no amount of
    data overrides it; static (from the mosaic), so the envelope gradient is
    unaffected. A slow glacier's floor is near 0 and never binds.

    speed, labels: flattened (N,), only pixels with label >= 0 and a valid
    observation should be passed. Returns (floor (n_glaciers,) float32 —
    0 for glaciers without pixels — and U (n_glaciers,)).
    """
    dev = speed.device
    U = torch.zeros(n_glaciers, device=dev, dtype=torch.float32)
    if speed.numel():
        sp = speed.to(torch.float64)
        order = torch.argsort(labels.to(torch.float64) * (float(sp.max()) + 1.0) + sp)
        ls = labels[order]
        count = torch.zeros(n_glaciers, device=dev, dtype=torch.long)
        count.scatter_add_(0, ls, torch.ones_like(ls))
        start = torch.cumsum(count, 0) - count
        present = count > 0
        pick = start + torch.floor(float(quantile) * (count - 1).clamp(min=0).to(torch.float64)).long()
        U[present] = sp[order][pick[present]].to(torch.float32)
    return U / (U + float(max_excess)), U


def hypsometric_flux_index(labels, zeta, n_bands=None, min_band_px: int = 20):
    """Static sort structure for `hypsometric_flux` / `hypsometric_band_mean`:
    the labelled pixels (label >= 0) ordered by (label, zeta), with each
    pixel's last in-glacier position and the glacier's pixel count, and —
    with `n_bands` — its equal-area zeta band (at most n_bands per glacier,
    fewer on glaciers with under n_bands * min_band_px pixels).
    labels, zeta: flattened (N,)."""
    idx = torch.nonzero(labels >= 0, as_tuple=True)[0]
    l = labels[idx]
    order = torch.argsort(l.to(torch.float64) + 0.999999 * zeta[idx].to(torch.float64))
    ls = l[order]
    n = int(labels.max()) + 1 if idx.numel() else 0
    count = torch.zeros(n, device=labels.device, dtype=torch.long)
    count.scatter_add_(0, ls, torch.ones_like(ls))
    start = torch.cumsum(count, 0) - count
    out = {"pixels": idx[order], "last": (start + count - 1)[ls],
           "denom": (count[ls] - 1).clamp(min=1).to(torch.float64)}
    if n_bands is not None:
        nb = (count // int(min_band_px)).clamp(min=1, max=int(n_bands))
        first = torch.cumsum(nb, 0) - nb
        pos = torch.arange(ls.shape[0], device=labels.device) - start[ls]
        band = first[ls] + (pos * nb[ls]) // count[ls].clamp(min=1)
        size = torch.zeros(int(nb.sum()), device=labels.device, dtype=torch.float64)
        size.index_add_(0, band, torch.ones_like(band, dtype=torch.float64))
        out.update(band=band, band_size=size)
    return out


def hypsometric_band_mean(field, index):
    """Replace `field` (flattened (N,)) on the indexed pixels by its mean over
    the pixel's equal-area zeta band (`hypsometric_flux_index(n_bands=)`);
    zero elsewhere. Sum-preserving per band, hence per glacier.
    Differentiable."""
    px = index["pixels"]
    out = torch.zeros_like(field)
    if px.numel() == 0:
        return out
    band = index["band"]
    sums = torch.zeros_like(index["band_size"]).index_add(0, band, field[px].to(torch.float64))
    return out.index_put((px,), (sums / index["band_size"])[band].to(field.dtype))


def hypsometric_flux(div_q, index):
    """G = (flux through the glacier's zeta-contour) x grad(zeta), contour-mean.

    `zeta` (`hypsometric_position`) is an area rank, so every d(zeta) spans the
    same area and the ice crossing a zeta-contour is, by continuity, everything
    the model's flux divergence `div_q` (= SMB - dH/dt, m/yr, flattened (N,))
    exports from the pixels above it:

        G_i = -(1 / (N_g - 1)) * sum_{j in g, zeta_j > zeta_i} div_q_j   <= 0 for
        an accumulation area above an ablation area (ice moves down-zeta).

    This is q . grad(zeta) averaged along the contour — exact in the
    band-integrated sense, with no velocity, thickness or gradient of zeta
    involved — and it makes sum_g (zeta div_q + G) = 0 identically, which is
    what conserves mass under a flux factor that varies with zeta (see
    SurgeVelocityDhdtObservation). Differentiable in div_q; zero off the
    indexed pixels.
    """
    px = index["pixels"]
    G = torch.zeros_like(div_q)
    if px.numel() == 0:
        return G
    c = torch.cumsum(div_q[px].to(torch.float64), 0)
    above = c[index["last"]] - c
    return G.index_put((px,), (-(above / index["denom"])).to(div_q.dtype))


def compute_prior(
    *,
    config,
    priors,
    params,
    physical_bed: torch.Tensor,
    physical_bed_mean: torch.Tensor,
    log_rf: torch.Tensor,
    log_mf: torch.Tensor,
    prior_means: PriorMeans,
    physical_bed_uncond: Optional[torch.Tensor] = None,
    physical_log_beta: Optional[torch.Tensor] = None,
) -> tuple:
    """Whitened-space Gaussian prior terms: exact negative log-densities
    `loss_scale · ½‖z − mean‖²`, on the same footing as the data terms
    (`_huber(r) ≈ r²/2`). (Before 2026-08 the ½ was missing, i.e. every prior
    was twice as stiff as its stated hyperparameters.)

    physical_bed is the bed produced by the prior map; we recompute its
    whitened representation here (matching the original code) rather than
    threading it through, because GGaPPWhiten/GGaPPMap is not exactly
    self-inverse and the original used this form.
    """
    scale = config.loss_scale

    # The bed_mean hierarchy: re-whiten the UNCONDITIONAL bed fluctuation
    # about the mean field. Under bed conditioning, `physical_bed_uncond`
    # (= Map(z_bed), before the kriging correction) must be used here — the
    # correction is data-driven and must not be penalized by the prior, and
    # the mean stays out of the conditioning map so its curvature (and its
    # tuned learning rate) is identical in both parametrizations.
    base_bed = physical_bed if physical_bed_uncond is None else physical_bed_uncond
    z_bed_recomputed = GGaPPWhiten.apply(priors.bed_model, base_bed - physical_bed_mean)
    J_prior_bed = scale * 0.5 * ((z_bed_recomputed - prior_means.value("z_bed", z_bed_recomputed)) ** 2).sum()
    J_prior_bed_mean = scale * 0.5 * ((params.z_bed_mean - prior_means.value("z_bed_mean", params.z_bed_mean)) ** 2).sum()
    if (getattr(priors, "log_beta_mean_model", None) is not None and not priors.log_beta_mean_additive
            and physical_log_beta is not None):
        # Centered two-field log beta (the bed_mean pattern): the fluctuation
        # about the long-wavelength mean, re-whitened from the physical field.
        m = priors.log_beta_mean_from_whitened(params.z_log_beta_mean)
        z_lb = GGaPPWhiten.apply(priors.log_beta_model, physical_log_beta - priors.mu_log_beta - m)
    else:
        z_lb = params.z_log_beta
    J_prior_beta = scale * 0.5 * ((z_lb - prior_means.value("z_log_beta", z_lb)) ** 2).sum()
    # Long-wavelength log-beta field: exactly zero while it sits at 0 (off).
    zbm = getattr(params, "z_log_beta_mean", None)
    J_prior_beta_mean = (scale * 0.5 * ((zbm - prior_means.value("z_log_beta_mean", zbm)) ** 2).sum()
                         if zbm is not None else torch.zeros((), device=params.z_log_beta.device))
    J_prior_pbias = scale * 0.5 * ((params.z_pbias - prior_means.value("z_pbias", params.z_pbias)) ** 2).sum()
    # Temperature bias: whitened-space term, so it needs no Matern model and
    # is computed unconditionally — exactly zero while the term is disabled
    # (z_tbias stays at 0 and out of the optimizer).
    J_prior_tbias = scale * 0.5 * ((params.z_tbias - prior_means.value("z_tbias", params.z_tbias)) ** 2).sum()
    # Enthalpy SMB parameter fields (log H_atm, logit clear-sky fraction):
    # whitened-space terms like tbias — no Matern model needed here, exactly
    # zero while the fields sit at 0 (ETIM backend, or the prior median).
    J_prior_h_atm = scale * 0.5 * ((params.z_log_H_atm - prior_means.value("z_log_H_atm", params.z_log_H_atm)) ** 2).sum()
    J_prior_cloud = scale * 0.5 * ((params.z_logit_cloud - prior_means.value("z_logit_cloud", params.z_logit_cloud)) ** 2).sum()
    # Standard-normal whitened priors on the remaining scalars (mf/rf and the
    # precip-depletion tau/z0 — each inert at z = 0 when its model/term is
    # disabled). The .sum() is a guard: every term here must stay 0-d.
    J_prior_smb = scale * 0.5 * ((params.z_log_rf - prior_means.value("z_log_rf", params.z_log_rf)) ** 2
                   + (params.z_log_mf - prior_means.value("z_log_mf", params.z_log_mf)) ** 2
                   + (params.z_tau - prior_means.value("z_tau", params.z_tau)) ** 2
                   + (params.z_z0 - prior_means.value("z_z0", params.z_z0)) ** 2).sum()

    return (J_prior_bed, J_prior_bed_mean, J_prior_beta, J_prior_pbias,
            J_prior_tbias, J_prior_h_atm, J_prior_cloud, J_prior_smb,
            J_prior_beta_mean)
