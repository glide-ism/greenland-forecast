"""
Time-stamped observations: data + acquisition time(s) + loss + noise model.

Each observational product is an `Observation` subclass carrying its data
tensors, the calendar time(s) at which the model must emit state for
comparison (`required_times`), its noise/loss hyperparameters, and its misfit
implementation. The scalar loss weight may be a constant or a `Schedule`
(continuation, honored only by the initial MAP solve — see config.Schedule).

Domain configs do not construct Observation objects directly — data loading
needs the cropped model grid, which only exists inside `GlacierProblem`.
Instead they declare lightweight frozen *spec* dataclasses (hyperparameters +
optional time overrides); `GlacierProblem` calls `spec.build(ctx)` with an
`ObservationBuildContext` to produce the loaded Observation, or `None` when
the domain lacks the product (the graceful-skip behavior: the corresponding
loss term simply does not exist).

Timestamps come from the data files: preprocessing writes `time_nominal` /
`time_start` / `time_end` (calendar-year floats) as variable-level attributes.
A spec-level `time` override wins; files without attrs fall back to the
nominal calibration end `config.t_end` with a warning (legacy inputs keep
working unchanged).
"""
import dataclasses
import warnings
from dataclasses import dataclass
from typing import Optional, Sequence

import cupy as cp
import torch
from torch.nn.functional import grid_sample

from ggapp.torch import GGaPPMap, GGaPPWhiten

from .config import LossWeight, MaternNoise, resolve_weight
from .loss import (_huber, hypsometric_band_mean, hypsometric_flux,
                   hypsometric_flux_index, hypsometric_position, marginal_velocity_log_likelihood,
                   marginal_velocity_two_factor, profiled_velocity_log_likelihood,
                   surge_alpha, surge_factor_floor, surge_quadrature,
                   surge_quadrature_two_factor)


# --------------------------------------------------------------------------- #
# Correlated (Matérn GP) observation errors                                   #
# --------------------------------------------------------------------------- #
#
# A field likelihood with `noise=MaternNoise(sigma, l, nu)` on its spec treats
# the residual r = model − data as a draw from a zero-mean Matérn GP and forms
# its misfit on the whitened residual z = W r (ggapp's GGaPPWhiten: one
# application of the (dx/τ)·L^{α/2} stencil — no solve, self-adjoint, cheap).
# The contract is
#     loss = loss_scale · weight · Σ huber(z),   weight ≡ 1,   no dx²
# — the ad-hoc "observation density" weight·dx² of the diagonal terms is gone;
# the error model's σ and l carry all of that information. Whitening is not
# down-weighting: it keeps full weight on fine-scale residual structure (what
# constrains bed/β) and discounts only the smooth directions that a correlated
# error can explain. `validate_noise_weights` enforces the weight contract at
# problem build (continuation ramps may zero a term, but `final` must be 1).
#
# Masks (dhdt_mask, v_mask under mask_unobserved, outlier keep-masks) are
# applied to r BEFORE whitening, so r drops to zero at the mask edge and z
# carries a margin band there (amplitude ~ r_edge·l/(10 dx)); the Huber
# threshold bounds its influence. Inspect the `*_z` fields in residuals.pvd.
#
# Multigrid levels. Surface, extent and snowline are evaluated IN THE MODEL'S
# OWN SPACE at each level: the observation is box-restricted to the level's
# grid and compared with the coarse model field (S_coarse, H, active,
# smb_coarse), the whitening model re-discretized at the coarse dx with the
# white nugget scaled nugget/2^L, and the diagonal/Brier forms carrying dx_L².
# For structure the coarse grid resolves this is the same quadratic form as
# on the fine grid (up to discretization), so the terms' effective
# observation counts are level-independent; what is dropped is only the
# sub-grid content of the observation that a coarse model cannot represent —
# which, compared on the fine grid, was an irreducible floor (delta surface:
# 790 loss units at level 2, 370 at level 1, i.e. essentially the whole
# term). Velocity and dh/dt stay fine-grid (smooth model fields under
# on-ice masks; their floors are a few units). Level 0 is unchanged.
#
# Products with pixel-scale noise need `MaternNoise(nugget=)` (see config.py):
# the whitening then goes through priors.SpectralMaternNoise (exact DCT-II
# form of the same operator plus a white term) — the code here is agnostic,
# `noise_model` just has to provide cupy `whiten`/`forward`.


def _restrict(field: torch.Tensor, level: int) -> torch.Tensor:
    """Box-average a fine (ny, nx) field down `level` times (the model's
    restriction). Masks become fractions; identity at level 0."""
    if level == 0:
        return field
    f = 2 ** level
    return torch.nn.functional.avg_pool2d(
        field.to(torch.float32)[None, None], f)[0, 0]


def _restrict_weighted(field, weight, level):
    """Weight-averaged restriction: sum(w f) / sum(w) per cell (0 where the
    cell carries no weight). For labels defined only where a mask is set."""
    if level == 0:
        return field
    num = _restrict(field * weight, level)
    den = _restrict(weight, level)
    return torch.where(den > 0, num / den.clamp(min=1e-12), torch.zeros_like(num))


def _local_max(field: torch.Tensor, radius_cells: int) -> torch.Tensor:
    """Maximum of |field| over a (2r+1)^2 window: the local scale a
    relative structural-error term should refer to, so that a feature the
    model places a cell or two off (an outlet channel on a coarse grid, a
    thinning trough) is scored against the feature's own magnitude rather
    than its quiet neighbour's."""
    if radius_cells <= 0:
        return field.abs()
    k = 2 * int(radius_cells) + 1
    return torch.nn.functional.max_pool2d(field.abs()[None, None], k, stride=1, padding=int(radius_cells))[0, 0]


def _whiten(member, r: torch.Tensor) -> torch.Tensor:
    """z = W r for a (ny, nx) residual field (GGaPPWhiten needs a contiguous
    float32 tensor — it copies through cupy)."""
    return GGaPPWhiten.apply(member, r.contiguous().to(torch.float32))


def _require_priors(ctx: "ObservationBuildContext", what: str):
    if getattr(ctx, "priors", None) is None:
        raise ValueError(
            f"{what}: a MaternNoise error model needs the GlacierPriors "
            f"collection, but ObservationBuildContext.priors is None (build "
            f"the observation through GlacierProblem, or pass priors=).")
    return ctx.priors


def validate_noise_weights(observations) -> None:
    """Enforce the weight == 1 contract for every noise-modelled term. The
    steady-state (`final`) weight is checked; a Schedule ramp may still hold a
    term at 0 during continuation."""
    for obs in observations:
        modelled = getattr(obs, "noise", None) is not None \
            or getattr(obs, "sigma_p", None) is not None
        if not modelled:
            continue
        w = obs.weight_at(0, 0, schedule=False)
        if w != 1.0:
            raise ValueError(
                f"observation {obs.name!r} carries an explicit error model "
                f"(MaternNoise / sigma_p) but its (final) weight is {w!r}; "
                f"such terms have weight == 1 by contract — express trust in "
                f"the product through the error model's parameters instead.")


@dataclass
class DomainData:
    """Shared, non-product context every loss term may draw on."""
    dem: torch.Tensor           # full DEM (topography + bathymetry)
    rgi_mask: torch.Tensor      # 0/1 ice extent
    rgi_label: torch.Tensor     # per-glacier long id, -1 = unlabeled
    surge_type: torch.Tensor
    obs_mask: torch.Tensor
    domain_mask: torch.Tensor   # 0/1 simulation domain


@dataclass
class ObservationBuildContext:
    """Everything a spec needs to load its product on the cropped grid."""
    gridded_data: object                 # xr.Dataset (GLIDE_inputs, cropped)
    snowline_data: Optional[object]      # xr.Dataset or None
    dhdt_data: Optional[object]          # xr.Dataset or None
    flightlines_df: object               # GeoDataFrame
    domain: DomainData
    ny: int
    nx: int
    config: object                       # GlacierConfig
    priors: object = None                # GlacierPriors (noise-model registry)


def profile_fingerprints(z, fps, nu, iters: int = 2):
    """Profile the rank-few fingerprint nuisance out of a whitened residual.

    `fps` is a list of (w_j, s_j): whitened fingerprint fields (detached) and
    their prior stds. Solves min_c Σ huber(z − Σ c_j w_j, nu) + ½ Σ c_j²/s_j²
    by damped Gauss–Newton in the k-dim c (IRLS weights from the pseudo-Huber;
    k is tiny so each step is a k×k solve). Returns (z_down, prior, c):
    `z_down = z − Σ ĉ_j w_j` with ĉ DETACHED (envelope theorem — the caller's
    gradient flows through z only), `prior = ½ Σ ĉ²/s²` (added to the loss so
    absorption stays visible), and ĉ as a k-vector (prior-std units — the
    audit trail of how much of each parameter's pattern the term attributes
    to model error). See config.FingerprintNuisance for the model.
    """
    k = len(fps)
    W = torch.stack([w for w, _ in fps])            # (k, ny, nx), detached
    s2 = torch.tensor([s ** 2 for _, s in fps], device=z.device)
    with torch.no_grad():
        zd = z.detach()
        c = torch.zeros(k, device=z.device)
        for _ in range(iters):
            t = zd - torch.einsum("k,kij->ij", c, W)
            rho = 1.0 / torch.sqrt(1.0 + (t / nu) ** 2)   # huber'(t)/t
            grad = -torch.einsum("kij,ij->k", W, rho * t) + c / s2
            H = torch.einsum("kij,lij->kl", W, W * rho.unsqueeze(0)) \
                + torch.diag(1.0 / s2)
            c = c - torch.linalg.solve(H, grad)
    z_down = z - torch.einsum("k,kij->ij", c, W)
    prior = 0.5 * (c ** 2 / s2).sum()
    return z_down, prior, c


def _pcg(A, b, M_inv, x0, rtol: float = 1e-3, maxiter: int = 100):
    """Preconditioned conjugate gradients for SPD A (torch, no autograd)."""
    x = x0.clone()
    r = b - A(x)
    z = M_inv(r)
    p = z.clone()
    rz = (r * z).sum()
    b_norm = b.norm() + 1e-30
    it = 0
    for it in range(maxiter):
        if r.norm() <= rtol * b_norm:
            break
        Ap = A(p)
        alpha = rz / ((p * Ap).sum() + 1e-30)
        x = x + alpha * p
        r = r - alpha * Ap
        z = M_inv(r)
        rz_new = (r * z).sum()
        p = z + (rz_new / rz) * p
        rz = rz_new
    return x, it


class LogitNuisance:
    """Profiled GP nuisance on the logit of a Brier term.

    Model: the observed class probability is p(η_model + ε) with a coherent
    logit-error field ε ~ GP(0, Matérn(σ, l, ν)) — margin/snowline
    misplacement that is correlated along the boundary is explained by ε at
    prior cost ~ (L/l)·(δ·|∇η|/σ)² instead of per-pixel Brier cost, while
    fine-scale, incoherent disagreement still pays the full Brier. ε is
    PROFILED inside the loss evaluation (never exposed to the outer
    optimizer): each call runs `inner_steps` damped Gauss–Newton updates of

        min_ε  c·Σ ω (p(η+ε) − t)² + ½ εᵀ C_l⁻¹ ε,

    each solving (C_l⁻¹ + D) ε₊ = D ε − ∇F_d by CG preconditioned with C_l
    (both spectral operators via `SpectralMaternNoise`; the mild data
    strength of a Brier term keeps the preconditioned condition number small,
    so ~10 iterations suffice), warm-started from the last call — a lagged
    iteration that tracks the exact profile ε*(m) as the outer solve
    converges. The returned loss is the profile objective at the detached ε*
    (envelope theorem: its m-gradient needs no differentiation through the
    solve); the ½‖z_ε‖² prior cost is included so the loss trace shows the
    total and absorption stays visible (`last` carries the pieces). Note the
    deliberate omission of the Laplace log-det: its only content beyond
    profiling is an Occam term whose gradient rewards steepening the
    transition — the BCE sharpness pathology the Brier exists to avoid.

    Optional amplitude bound (`eps_max`): a Gaussian ε prices coherence but
    not cause — its cost is linear in area, exactly like the Brier's, so for
    any coherent miss larger than l the contest is area-independent and
    (σ·l vs class-gap·σ_p·dx) decides it for EVERY such feature at once: at
    honest outline-error σ's, whole missing tongues get explained away and
    the envelope gradient on the physics collapses. With `eps_max` set the
    field is saturated, ε = eps_max·tanh(u/eps_max) with u ~ GP(0, Matérn):
    below the bound this is the same Gaussian model (outline-scale coherent
    error priced identically), but a full class flip becomes unreachable —
    p(η+ε) ≤ p(η+eps_max), so a truly missing tongue keeps a floor of Brier
    residual and gradient forever. Read eps_max as the largest CREDIBLE
    outline misplacement in logits (≈ 3·δ_max/W_t, with W_t the
    margin-to-3·s_H transition width); ε̂ pinned at the bound along a feature
    is the diagnostic for a real outline error larger than δ_max. eps_max =
    None (default) is the unbounded model, bit-identical to before.

    Per-level state: the latent u lives on the grid the term is evaluated
    on; a new level warm-starts from the prolonged coarser u. u is not a
    checkpointed parameter — after a warm start it re-converges within a few
    iterations.
    """

    def __init__(self, hp: MaternNoise, inner_steps: int = 2,
                 eps_max: Optional[float] = None):
        if hp.nugget != 0.0:
            raise ValueError(
                "LogitNuisance: the logit-error GP is a smooth model-error "
                "field; a white nugget is meaningless here (the Brier term "
                "itself prices per-pixel fuzz). Use MaternNoise(nugget=0).")
        if eps_max is not None and not eps_max > 0.0:
            raise ValueError(
                f"LogitNuisance: eps_max must be positive (or None for the "
                f"unbounded model), got {eps_max!r}.")
        self.hp = hp
        self.inner_steps = inner_steps
        self.eps_max = eps_max
        self._ops = {}    # level -> SpectralMaternNoise on that grid
        self._u = {}      # level -> latent u (torch, detached); ε = _eps_of(u)
        self.last = {}

    def _eps_of(self, u):
        """The logit-error field for latent u (identity when unbounded)."""
        if self.eps_max is None:
            return u
        return self.eps_max * torch.tanh(u / self.eps_max)

    def _deps_du(self, u):
        """∂ε/∂u = 1 − (ε/eps_max)² (1 when unbounded)."""
        if self.eps_max is None:
            return None
        t = torch.tanh(u / self.eps_max)
        return 1.0 - t * t

    def _op(self, level, ny, nx, dx):
        if level not in self._ops:
            from .priors import SpectralMaternNoise
            self._ops[level] = SpectralMaternNoise(self.hp, ny, nx, dx)
        return self._ops[level]

    @staticmethod
    def _apply2(fn, v):
        """fn∘fn on a torch field through cupy (C_l⁻¹ = whiten², C_l = forward²)."""
        u = cp.asarray(v.detach().contiguous())
        return torch.as_tensor(fn(fn(u)), device=v.device)

    def eps_at(self, level):
        u = self._u.get(level)
        return None if u is None else self._eps_of(u)

    def solve(self, *, level, dx_level, p_g, omega, target, c) -> tuple:
        """Update the latent u and return (ε*, prior_cost) for the current
        model logits.

        `p_g(ε) -> (p, ∂p/∂ε)`; `omega`/`target` the Brier weights/targets on
        the level grid; `c = weight · dx_level² / s_B²` (the resolved Brier
        scale WITHOUT loss_scale, which cancels in the inner problem).
        The Gauss–Newton runs in u (the GP latent): the model Jacobian is
        ∂p/∂u = g·(∂ε/∂u), and the prior term is on u — under the bound this
        is the pushforward prior on ε. All under no_grad; the caller
        re-evaluates the loss at the returned detached ε with the live graph.
        """
        ny, nx = target.shape
        op = self._op(level, ny, nx, dx_level)
        Q = lambda v: self._apply2(op.whiten, v)
        C = lambda v: self._apply2(op.forward, v)
        u = self._u.get(level)
        if u is None:
            coarser = self._u.get(level + 1)
            if coarser is not None:
                from .forward import differentiable_prolongation
                u = differentiable_prolongation(coarser, 1).contiguous()
            else:
                u = torch.zeros(ny, nx, device=target.device)

        def F(v):
            p, _ = p_g(self._eps_of(v))
            return (c * (omega * (p - target) ** 2).sum()
                    + 0.5 * (v * Q(v)).sum())

        cg_total = 0
        for _ in range(self.inner_steps):
            p, g = p_g(self._eps_of(u))
            tprime = self._deps_du(u)
            J = g if tprime is None else g * tprime
            D = 2.0 * c * omega * J * J
            grad_d = 2.0 * c * omega * J * (p - target)
            new, iters = _pcg(lambda v: Q(v) + D * v, D * u - grad_d,
                              C, x0=u)
            cg_total += iters + 1
            # Gauss–Newton can overshoot where the sigmoid (or the amplitude
            # bound) saturates: damp by backtracking on the true profile
            # objective.
            step = new - u
            f0 = F(u)
            accepted = u
            t = 1.0
            for _ in range(4):
                cand = u + t * step
                if F(cand) <= f0 + 1e-6 * abs(f0):
                    accepted = cand
                    break
                t *= 0.5
            u = accepted
        self._u[level] = u
        eps = self._eps_of(u)
        prior = 0.5 * (u * Q(u)).sum()
        self.last = dict(level=level, cg=cg_total,
                         prior=float(prior),
                         eps_absmax=float(eps.abs().max()))
        if self.eps_max is not None:
            # Fraction of the scored region pinned at the bound — the
            # diagnostic for real outline errors larger than the budget.
            scored = omega > 0
            if scored.any():
                self.last["saturated_frac"] = float(
                    (eps.abs()[scored] > 0.95 * self.eps_max)
                    .float().mean())
        return eps, prior


def read_time_attrs(da, *, fallback: float, what: str):
    """(nominal, start, end) acquisition times from variable-level attrs.

    Missing attrs fall back to `fallback` (the nominal calibration end) with a
    one-line warning — legacy model_inputs files keep working, they just pin
    the product to the final epoch as before.
    """
    attrs = getattr(da, "attrs", {})
    nominal = attrs.get("time_nominal")
    start = attrs.get("time_start", nominal)
    end = attrs.get("time_end", nominal)
    if nominal is None:
        warnings.warn(
            f"{what}: no time_nominal/time_start/time_end attrs found; "
            f"assuming t={fallback} (the nominal calibration end). Rebuild "
            f"the product with preprocessing/make_all.py to get real "
            f"acquisition times."
        )
        return float(fallback), float(fallback), float(fallback)
    return float(nominal), float(start), float(end)


# --------------------------------------------------------------------------- #
# Observation classes                                                         #
# --------------------------------------------------------------------------- #

class Observation:
    """Base class: data + required model times + loss + noise model.

    `loss` receives the finished `SimResult` (`sim`) and looks up the model
    state at its own `required_times` via `sim.at(t)`; `GlacierProblem`
    guarantees those times were recorded. `weight` follows the Schedule
    contract: `weight_at` resolves it per optimizer step, honoring
    continuation ramps only when `schedule=True` (the initial MAP solve).

    `randomized(**eps)` returns a perturbed copy for randomize-then-optimize;
    the default passthrough is correct for categorical products. (The RTO
    driver has not yet been migrated to the per-observation API; the hook is
    here so that migration is purely driver-side.)
    """

    name: str = "observation"

    def __init__(self, *, weight: LossWeight):
        self.weight = weight

    # Rank-few fingerprint nuisance (see config.FingerprintNuisance).
    # `GlacierProblem.refresh_fingerprints` measures whitened fingerprints on
    # the current level and installs them here; a whitened loss branch that
    # supports the downdate profiles them out via `profile_fingerprints`.
    # None (the default) is the unmodified likelihood, bit-identical.
    _fingerprints = None
    fingerprint_c = None    # last fitted ĉ (prior-std units), diagnostic

    def set_fingerprints(self, fps, level: int) -> None:
        """Install whitened fingerprints [(w, s), ...] measured at `level`
        (or clear with fps=None). The downdate applies only while the term is
        evaluated on the same level — the driver refreshes at every level
        start, so a mismatch simply disables it."""
        self._fingerprints = None if fps is None else \
            {"level": level, "fps": [(w.detach(), float(s)) for w, s in fps]}
        self.fingerprint_c = None

    def _apply_fingerprints(self, z, level: int, nu):
        """Downdate the whitened residual: returns (z_eff, prior_cost)."""
        fp = self._fingerprints
        if fp is None or fp["level"] != level:
            return z, None
        z_down, prior, c = profile_fingerprints(z, fp["fps"], nu)
        self.fingerprint_c = c
        return z_down, prior

    @property
    def required_times(self) -> tuple:
        return ()

    # (t0, t1) windows over which this term needs the model's mean SMB
    # (`SimResult.smb_window_mean`); both ends must be required times.
    smb_windows: tuple = ()
    # Member observations of a composite term (found by name through
    # `GlacierProblem.get_observation`); empty for ordinary terms.
    children: tuple = ()
    # {part: float} breakdown of the last `loss` value, for the log; None for
    # terms that are a single number.
    loss_parts = None

    def weight_at(self, iteration: int, level: int, *, schedule: bool) -> float:
        return resolve_weight(self.weight, iteration, level, schedule=schedule)

    def loss(self, *, sim, physical, config, domain: DomainData,
             mask: torch.Tensor, dx: float, weight: float) -> torch.Tensor:
        raise NotImplementedError

    def residuals(self, *, sim, physical, config, domain: DomainData,
                  mask: torch.Tensor, dx: float) -> dict:
        """Diagnostic residual fields (name -> 2-D tensor) for the field
        likelihoods: `r` = σ-normalized raw residual, `z` = whitened residual
        (`z is r` when the term has no MaternNoise model). Empty for
        categorical / prior-style terms."""
        return {}

    def randomized(self, **eps) -> "Observation":
        return self

    def diagnostics(self) -> dict:
        """Static fields for the observations PVD dump (name -> 2-D tensor)."""
        return {}


class SurfaceObservation(Observation):
    """Surface-elevation misfit (Huber) against the DEM at its epoch.

    With a `noise` model the residual S_model − S_obs is whitened by the
    Matérn member (marginal std `sigma` = noise.sigma) over the full grid —
    off-ice the residual is bed − DEM, exactly as in the diagonal form.

    Evaluated in the model's own space: at multigrid level L the coarse
    surface is compared with the box-restricted DEM (`S_obs_at(L)`) and
    whitened by the error model re-discretized on the coarse grid
    (`noise_model_at(L)`, nugget/2^L); the diagonal form carries dx_L². See
    the module note on multigrid levels.
    """

    name = "srf"

    def __init__(self, *, S_obs, time: float, sigma: float, nu: float,
                 weight: LossWeight, noise: Optional[MaternNoise] = None,
                 noise_model=None, priors=None):
        super().__init__(weight=weight)
        self.S_obs = S_obs
        self.time = time
        self.sigma = sigma          # marginal std under both error models
        self.nu = nu
        self.noise = noise
        self.noise_model = noise_model
        self._priors = priors       # registry for the per-level noise models
        self._S_obs_at = {0: S_obs}

    @property
    def required_times(self):
        return (self.time,)

    def S_obs_at(self, level: int) -> torch.Tensor:
        """The DEM box-restricted to multigrid `level` (cached)."""
        if level not in self._S_obs_at:
            self._S_obs_at[level] = _restrict(self.S_obs, level)
        return self._S_obs_at[level]

    def noise_model_at(self, level: int):
        """The error model discretized on the level's grid (level 0: the
        registered model itself)."""
        if level == 0:
            return self.noise_model
        if self._priors is None:
            raise ValueError("SurfaceObservation: coarse-level whitening needs "
                             "the GlacierPriors registry (build via a spec)")
        return self._priors.noise_model("srf", self.noise, level=level)

    def _raw(self, sim):
        """(S_model − S_obs) on the snapshot's own grid."""
        state = sim.at(self.time)
        return state.S_coarse - self.S_obs_at(state.level), state.level

    def residuals(self, *, sim, physical, config, domain, mask, dx):
        raw, level = self._raw(sim)
        r = raw / self.sigma
        z = _whiten(self.noise_model_at(level), raw) if self.noise is not None else r
        return {"r": r, "z": z}

    def loss(self, *, sim, physical, config, domain, mask, dx, weight):
        raw, level = self._raw(sim)
        if self.noise is not None:
            z = _whiten(self.noise_model_at(level), raw)
            z, fp_prior = self._apply_fingerprints(z, level, self.nu)
            J = config.loss_scale * weight * _huber(z, self.nu).sum()
            if fp_prior is not None:
                J = J + config.loss_scale * weight * fp_prior
            return J
        scale = config.loss_scale * (dx * 2 ** level) ** 2
        r_s = raw / self.sigma
        return scale * weight * _huber(r_s, self.nu).sum()

    def randomized(self, *, eps_S=None):
        eps_S = torch.randn_like(self.S_obs) if eps_S is None else eps_S
        if self.noise is not None:
            perturbation = GGaPPMap.apply(self.noise_model, eps_S.contiguous())
        else:
            perturbation = eps_S * self.sigma
        return SurfaceObservation(
            S_obs=self.S_obs + perturbation, time=self.time,
            sigma=self.sigma, nu=self.nu, weight=self.weight,
            noise=self.noise, noise_model=self.noise_model,
            priors=self._priors)

    def diagnostics(self):
        return {"srf_obs": self.S_obs}


class VelocityObservation(Observation):
    """Velocity misfit at the mosaic's nominal epoch.

    Either a plain pseudo-Huber on the cell-centered residual, or (when
    `surge_biased` is set) the per-glacier marginal likelihood over a velocity
    scaling eta in (0, 1] (observed = eta * model) with Beta(alpha, 1) priors,
    `alpha_surge` for RGI surge_type == 3 and `alpha_nonsurge` otherwise
    (None: no eta for that class, fitted at eta = 1; see
    `loss.surge_quadrature` for why a large glacier needs None, not a large
    alpha, to keep its speed level constrained). The
    marginal is formed in the likelihood's own units and tempered by the
    weight afterwards, so the weight expresses trust in the product while the
    alphas express how much the mosaic may under-read the model per glacier
    (alpha=2 is very permissive; hold non-surging glaciers near eta=1 with
    alpha ~ 30-50, or make them permissive too if the mosaic is not trusted
    on slow ice).

    `alpha_surge_toe` (None = off, the single-factor model, bit-identical)
    gives every surge-type glacier a SECOND factor and lets the under-read
    vary along flow: observed = [eta_toe (1 - zeta) + eta_head zeta] * model,
    zeta = `flow_coord` (the glacier's hypsometric position, 0 at the toe, 1
    at the head), eta_head ~ Beta(alpha_surge, 1), eta_toe ~
    Beta(alpha_surge_toe, 1), independent. One factor per glacier is set by
    the fast upper glacier and cannot also describe a quiescent, nearly
    stagnant tongue; the model then has only the bed left to slow the tongue
    (flux is fixed, speed ~ 1/H — delta 2026-11, Gakona: 1 km of ice). Mind
    the quadrature floor u_min^(1/alpha) (`loss.surge_quadrature_two_factor`):
    alpha 10 cannot go below 0.65, so the toe wants alpha ~ 1-2. Non-surge
    glaciers keep their single factor (`alpha_nonsurge`) or none. The last
    evaluation's posterior-mean factors are in `surge_factors`
    ({"labels", "eta_head", "eta_toe"}).

    `surge_profile` (False = the quadrature marginal, bit-identical)
    OPTIMIZES the factors per glacier instead of integrating over them:
    loss = min_eta [cost(eta) + sum alpha ln(1/eta)], eta in (0, 1], for the
    single- and the two-factor model alike
    (`loss.profiled_velocity_log_likelihood`, which has the measurements).
    The fixed quadrature nodes are several posterior widths apart on any
    sizeable glacier, so the marginal acts as a nearest-node search with a
    floor at 0.013^(1/alpha) and a wrong gradient; the profile has neither
    and needs no low toe alpha to reach a stagnant tongue. `surge_factors`
    then holds the fitted optimum: {"labels", "eta"} single-factor,
    {"labels", "eta_head", "eta_toe"} (+ "labels_single", "eta" for
    non-surge glaciers with a factor) two-factor; `surge_profile_passes` is
    the inner solver's pixel-pass count.

    `mask_unobserved` decides what a mosaic pixel with `v_mask == 0` (no
    retrieved motion: |v_obs| <= 1 m/yr in make_velocity.py — every off-ice
    cell and the low-texture accumulation zones) means. False (historical):
    it is an observation of ~zero velocity, so modelled ice flowing there is
    penalized. True: it is undefined and contributes nothing to the misfit.

    With a `noise` model each component's residual is whitened by the Matérn
    member (marginal std `sigma` = noise.sigma per component). The surge
    marginal survives whitening by linearity: inside a glacier
    z(η) = η·W(m·U_mod) − W(m·U_obs), so the marginal is evaluated on the
    whitened stacks with unit sigma (exact away from glacier boundaries,
    where the stencil mixes neighbouring labels). The valid mask m (v_mask
    under `mask_unobserved`, times the `outlier_threshold` keep-mask) is
    applied before whitening in both branches — note the diagonal surge
    branch ignores `outlier_threshold`, the whitened one does not.
    """

    name = "vel"

    def __init__(self, *, u_obs, v_obs, v_mask, time: float, sigma: float,
                 nu: float, surge_biased: bool, weight: LossWeight,
                 outlier_threshold: float, alpha_surge: Optional[float] = 2.0,
                 alpha_nonsurge: Optional[float] = 6.0, mask_unobserved: bool = False,
                 noise: Optional[MaternNoise] = None, noise_model=None,
                 sigma_pixel=None, alpha_surge_toe: Optional[float] = None,
                 flow_coord=None, surge_profile: bool = False,
                 eta_floor=None):
        super().__init__(weight=weight)
        if surge_profile and not surge_biased:
            raise ValueError("surge_profile needs surge_biased=True")
        if eta_floor is not None and not surge_profile:
            raise ValueError("a factor floor (surge_max_excess) needs surge_profile=True "
                             "(the quadrature has no bound to move)")
        # (n_glaciers,) lower bound on the under-read factors, or None
        # (`loss.surge_factor_floor`; set by VelocitySpec.surge_max_excess).
        self.eta_floor = eta_floor
        self.surge_profile = surge_profile
        self.surge_profile_passes = None
        if alpha_surge_toe is not None:
            if not surge_biased or alpha_surge is None:
                raise ValueError("alpha_surge_toe needs surge_biased=True and an alpha_surge "
                                 "(the head factor's prior)")
            if flow_coord is None:
                raise ValueError("alpha_surge_toe needs flow_coord (the along-flow coordinate)")
        self.alpha_surge_toe = alpha_surge_toe
        self.flow_coord = flow_coord
        self.surge_factors = None   # last posterior-mean (eta_head, eta_toe), diagnostic
        # Optional per-pixel error stds (sigma_u, sigma_v), m/yr, from the
        # mosaic's own error rasters (VelocitySpec.per_pixel_error): the
        # residual is normalized by them before whitening (the member then
        # carries unit sigma) and `sigma` is a multiplier on them — the
        # DhdtObservation convention. None: the historical scalar sigma.
        self.sigma_pixel = sigma_pixel
        self.alpha_surge = alpha_surge
        self.alpha_nonsurge = alpha_nonsurge
        self.mask_unobserved = mask_unobserved
        self.u_obs = u_obs
        self.v_obs = v_obs
        self.v_mask = v_mask
        self.time = time
        self.sigma = sigma          # marginal std per component, both models
        self.nu = nu
        self.surge_biased = surge_biased
        self.outlier_threshold = outlier_threshold
        self.noise = noise
        self.noise_model = noise_model

    @property
    def required_times(self):
        return (self.time,)

    @staticmethod
    def _predicted(state):
        """Cell-centred modelled surface velocity (u + ud/(n+1) under MOLHO;
        the depth-averaged u under SSA), from the staggered fine fields."""
        u_fine = state.u_surf_fine
        v_fine = state.v_surf_fine
        u_pred = (u_fine[:, 1:] + u_fine[:, :-1]) / 2.0
        v_pred = (v_fine[1:, :] + v_fine[:-1, :]) / 2.0
        return u_pred, v_pred

    def _valid_mask(self) -> torch.Tensor:
        """0/1 float mask of pixels that enter the whitened misfit."""
        m = self.v_mask if self.mask_unobserved else torch.ones_like(self.v_mask)
        if self.outlier_threshold is not None:
            U_obs2 = self.u_obs ** 2 + self.v_obs ** 2
            m = m * (U_obs2 <= self.outlier_threshold ** 2).to(m.dtype)
        return m

    def _sigma_uv(self):
        """(sigma_u, sigma_v): the per-pixel stds times the multiplier, or
        the scalar sigma twice."""
        if self.sigma_pixel is None:
            return self.sigma, self.sigma
        return self.sigma_pixel[0] * self.sigma, self.sigma_pixel[1] * self.sigma

    def _normalized(self, u_pred, v_pred, m):
        """Masked residuals in the units the whitening member expects: raw
        m/yr for the scalar model, per-pixel-normalized (unit member) with
        `sigma_pixel`."""
        raw_u = (u_pred - self.u_obs) * m
        raw_v = (v_pred - self.v_obs) * m
        if self.sigma_pixel is None:
            return raw_u, raw_v
        su, sv = self._sigma_uv()
        return raw_u / su, raw_v / sv

    def residuals(self, *, sim, physical, config, domain, mask, dx):
        u_pred, v_pred = self._predicted(sim.at(self.time))
        m = self._valid_mask()
        su, sv = self._sigma_uv()
        out = {"r_u": (u_pred - self.u_obs) * m / su, "r_v": (v_pred - self.v_obs) * m / sv}
        if self.noise is not None:
            nu_, nv_ = self._normalized(u_pred, v_pred, m)
            out["z_u"] = _whiten(self.noise_model, nu_)
            out["z_v"] = _whiten(self.noise_model, nv_)
        else:
            out["z_u"], out["z_v"] = out["r_u"], out["r_v"]
        return out

    def _profiled_surge_loss(self, U_obs, U_mod, U_head, sigma, labels, domain,
                             weight, scale):
        """`surge_profile`: the under-read factors optimized per glacier
        (`loss.profiled_velocity_log_likelihood`). U_head = None is the
        single-factor model; otherwise surge-type glaciers get (head, toe)
        and every other pixel its single factor / the plain likelihood.
        Inputs as in `_two_factor_loss`."""
        G = domain.surge_type.shape[0]
        if U_head is None:
            lab, alpha = surge_alpha(domain.surge_type, labels,
                                     self.alpha_surge, self.alpha_nonsurge)
            J, post = profiled_velocity_log_likelihood(
                U_obs, (U_mod,), sigma, lab, alpha.view(1, G), self.nu, weight, scale,
                eta_min=self.eta_floor)
            self.surge_factors = {"labels": post["labels"], "eta": post["eta"][0]}
            if self.eta_floor is not None:
                self.surge_factors["floor"] = self.eta_floor[post["labels"]]
            self.surge_profile_passes = post["passes"]
            self._warn_unconverged(post)
            return J
        lab2, _ = surge_alpha(domain.surge_type, labels, self.alpha_surge, None)
        two = lab2 >= 0
        rest = ~two
        lab1, alpha1 = surge_alpha(domain.surge_type, labels, None, self.alpha_nonsurge)
        J1, post1 = profiled_velocity_log_likelihood(
            U_obs[rest], (U_mod[rest],), sigma[rest], lab1[rest], alpha1.view(1, G),
            self.nu, weight, scale, eta_min=self.eta_floor)
        alpha2 = torch.tensor([[float(self.alpha_surge)], [float(self.alpha_surge_toe)]],
                              device=U_obs.device, dtype=torch.float32).expand(2, G)
        J2, post2 = profiled_velocity_log_likelihood(
            U_obs[two], (U_head[two], (U_mod - U_head)[two]), sigma[two], lab2[two],
            alpha2, self.nu, weight, scale, eta_min=self.eta_floor)
        self.surge_factors = {"labels": post2["labels"], "eta_head": post2["eta"][0],
                              "eta_toe": post2["eta"][1]}
        if self.eta_floor is not None:
            self.surge_factors["floor"] = self.eta_floor[post2["labels"]]
        if post1["labels"].numel():
            self.surge_factors.update(labels_single=post1["labels"], eta=post1["eta"][0])
        self.surge_profile_passes = max(post1["passes"], post2["passes"])
        self._warn_unconverged(post1)
        self._warn_unconverged(post2)
        return J1 + J2

    @staticmethod
    def _warn_unconverged(post):
        if not post["converged"]:
            print(f"[vel] WARNING: surge-factor profile not converged after "
                  f"{post['passes']} passes; the envelope gradient is approximate")

    def _two_factor_loss(self, U_obs, U_mod, U_head, sigma, labels, domain,
                         weight, scale):
        """Surge-type glaciers under the two-factor marginal, every other
        pixel under the single-factor / plain likelihood. Inputs are the
        flattened (N, 2) stacks (U_head = zeta * U_mod), (N,) sigma and
        labels, already filtered consistently."""
        if self.surge_profile:
            return self._profiled_surge_loss(U_obs, U_mod, U_head, sigma, labels,
                                             domain, weight, scale)
        lab2, eta_head, eta_toe, log_w = surge_quadrature_two_factor(
            domain.surge_type, labels, self.alpha_surge, self.alpha_surge_toe)
        two = lab2 >= 0
        rest = ~two
        lab1, eta_nodes, log_w_eff = surge_quadrature(
            domain.surge_type, labels, None, self.alpha_nonsurge)
        J = marginal_velocity_log_likelihood(
            U_obs[rest], U_mod[rest], sigma[rest], lab1[rest], eta_nodes,
            log_w_eff, self.nu, weight, scale)
        J2, self.surge_factors = marginal_velocity_two_factor(
            U_obs[two], U_head[two], (U_mod - U_head)[two], sigma[two], lab2[two],
            domain.surge_type.shape[0], eta_head, eta_toe, log_w,
            self.nu, weight, scale)
        return J + J2

    def _loss_whitened(self, *, sim, config, domain, weight):
        scale = config.loss_scale
        u_pred, v_pred = self._predicted(sim.at(self.time))
        m = self._valid_mask()
        W = self.noise_model
        su, sv = self._sigma_uv() if self.sigma_pixel is not None else (1.0, 1.0)
        if self.surge_biased:
            # per-pixel normalization commutes with the surge scaling eta
            Z_obs = torch.stack((_whiten(W, m * self.u_obs / su).ravel(),
                                 _whiten(W, m * self.v_obs / sv).ravel()), dim=1)
            Z_mod = torch.stack((_whiten(W, m * u_pred / su).ravel(),
                                 _whiten(W, m * v_pred / sv).ravel()), dim=1)
            sigma = torch.ones(Z_obs.shape[0], device='cuda',
                               dtype=torch.float32)
            if self.alpha_surge_toe is not None:
                # W is linear, so the toe stack is Z_mod - Z_head exactly
                mz = m * self.flow_coord
                Z_head = torch.stack((_whiten(W, mz * u_pred / su).ravel(),
                                      _whiten(W, mz * v_pred / sv).ravel()), dim=1)
                return self._two_factor_loss(
                    Z_obs, Z_mod, Z_head, sigma, domain.rgi_label.ravel(),
                    domain, weight, scale)
            if self.surge_profile:
                return self._profiled_surge_loss(
                    Z_obs, Z_mod, None, sigma, domain.rgi_label.ravel(),
                    domain, weight, scale)
            labels, eta_nodes, log_w_eff = surge_quadrature(
                domain.surge_type, domain.rgi_label.ravel(),
                self.alpha_surge, self.alpha_nonsurge)

            return marginal_velocity_log_likelihood(
                Z_obs, Z_mod, sigma, labels, eta_nodes, log_w_eff,
                self.nu, weight, scale,
            )
        nu_, nv_ = self._normalized(u_pred, v_pred, m)
        z_u = _whiten(W, nu_)
        z_v = _whiten(W, nv_)
        z2 = z_u ** 2 + z_v ** 2
        return scale * weight * self.nu ** 2 * (
            torch.sqrt(1 + z2 / self.nu ** 2) - 1).sum()

    def loss(self, *, sim, physical, config, domain, mask, dx, weight):
        if self.noise is not None:
            return self._loss_whitened(sim=sim, config=config, domain=domain,
                                       weight=weight)

        scale = config.loss_scale * dx ** 2
        state = sim.at(self.time)
        # Feature-tracked mosaics observe the SURFACE velocity, u + ud/(n+1)
        # under MOLHO (identical to the depth-averaged u under SSA, ud == 0).
        u_fine = state.u_surf_fine
        v_fine = state.v_surf_fine
        u_pred = (u_fine[:, 1:] + u_fine[:, :-1]) / 2.0
        v_pred = (v_fine[1:, :] + v_fine[:-1, :]) / 2.0

        if self.surge_biased:
            U_obs = torch.stack((self.u_obs.ravel(), self.v_obs.ravel()), dim=1)
            U_mod = torch.stack((u_pred.ravel(), v_pred.ravel()), dim=1)
            labels, eta_nodes, log_w_eff = surge_quadrature(
                domain.surge_type, domain.rgi_label.ravel(),
                self.alpha_surge, self.alpha_nonsurge)
            if self.mask_unobserved:
                keep = self.v_mask.ravel() > 0.0
                U_obs, U_mod, labels = U_obs[keep], U_mod[keep], labels[keep]
            if self.sigma_pixel is not None:
                # the marginal takes one sigma per pixel: the mean of the two
                # components' stds (they are nearly equal in the mosaics)
                su, sv = self._sigma_uv()
                sigma = (0.5 * (su + sv)).ravel()
                if self.mask_unobserved:
                    sigma = sigma[keep]
            else:
                sigma = self.sigma * torch.ones(U_obs.shape[0], device='cuda',
                                                dtype=torch.float32)

            if self.alpha_surge_toe is not None:
                zeta = self.flow_coord.ravel()
                lab_all = domain.rgi_label.ravel()
                if self.mask_unobserved:
                    zeta, lab_all = zeta[keep], lab_all[keep]
                return self._two_factor_loss(
                    U_obs, U_mod, zeta.unsqueeze(1) * U_mod, sigma, lab_all,
                    domain, weight, scale)

            if self.surge_profile:
                lab_all = domain.rgi_label.ravel()
                if self.mask_unobserved:
                    lab_all = lab_all[keep]
                return self._profiled_surge_loss(
                    U_obs, U_mod, None, sigma, lab_all, domain, weight, scale)

            return marginal_velocity_log_likelihood(
                U_obs, U_mod, sigma, labels, eta_nodes, log_w_eff,
                self.nu, weight, scale,
            )
        else:
            su, sv = self._sigma_uv()
            r_u2 = ((u_pred - self.u_obs) / su) ** 2 + ((v_pred - self.v_obs) / sv) ** 2
            if self.mask_unobserved:
                r_u2 = r_u2 * self.v_mask
            if self.outlier_threshold is not None:
                U_obs2 = self.u_obs**2 + self.v_obs**2
                r_u2[U_obs2 > self.outlier_threshold**2] = 0.0
            return scale * weight * self.nu ** 2 * (
                torch.sqrt(1 + r_u2 / self.nu ** 2) - 1).sum()

    def randomized(self, *, eps_u=None, eps_v=None):
        eps_u = torch.randn_like(self.u_obs) if eps_u is None else eps_u
        eps_v = torch.randn_like(self.v_obs) if eps_v is None else eps_v
        su, sv = self._sigma_uv()
        if self.noise is not None:
            du = GGaPPMap.apply(self.noise_model, eps_u.contiguous())
            dv = GGaPPMap.apply(self.noise_model, eps_v.contiguous())
            if self.sigma_pixel is not None:      # unit member scaled per pixel
                du, dv = du * su, dv * sv
        else:
            du, dv = eps_u * su, eps_v * sv
        return VelocityObservation(
            u_obs=self.u_obs + du,
            v_obs=self.v_obs + dv,
            v_mask=self.v_mask, time=self.time, sigma=self.sigma, nu=self.nu,
            surge_biased=self.surge_biased, weight=self.weight,
            outlier_threshold=self.outlier_threshold,
            alpha_surge=self.alpha_surge, alpha_nonsurge=self.alpha_nonsurge,
            mask_unobserved=self.mask_unobserved,
            noise=self.noise, noise_model=self.noise_model,
            sigma_pixel=self.sigma_pixel,
            alpha_surge_toe=self.alpha_surge_toe, flow_coord=self.flow_coord,
            surge_profile=self.surge_profile, eta_floor=self.eta_floor)

    def factor_floor(self, labels, n_glaciers: int, max_excess: float, quantile: float):
        """`loss.surge_factor_floor` from this mosaic: (floor, U), each
        (n_glaciers,), U the per-glacier `quantile` of observed speed over the
        pixels that enter the misfit. labels: (ny, nx) long."""
        keep = (self._valid_mask() > 0) & (labels >= 0)
        speed = torch.sqrt(self.u_obs ** 2 + self.v_obs ** 2)
        return surge_factor_floor(speed[keep], labels[keep], n_glaciers, max_excess, quantile)

    def diagnostics(self):
        if self.flow_coord is None:
            return {}
        return {"surge_zeta": self.flow_coord}


class LogSpeedObservation(Observation):
    """Log-speed misfit at the mosaic's epoch, a companion to the velocity term.

    r = ln(U_mod / U_obs) with both speeds regularized,
    U = sqrt(u^2 + v^2 + eps^2), so the misfit is relative above `eps` (m/yr),
    goes over to an absolute one of scale eps * sigma below it, and stays smooth
    at u = 0. A relative error weighs a slow cell's misfit like a fast cell's,
    so next to the linear velocity term (per-pixel std = max(floor,
    rel * |v|)) this one dominates below the crossover speed floor / sigma and
    adds little on fast ice, where the linear term's relative part already
    binds. Its gradient in log beta is O(1) per sigma wherever the ice slides,
    whatever the speed, while the linear term's scales with the speed itself.

    `sigma` is the log-space std (a relative error: 0.1 = 10 %); with
    `sigma_pixel` the mosaic's own component errors propagated to log speed,
    (|vx| err_x, |vy| err_y) / U_obs^2, enter as max(sigma, err_log), and with
    a `noise` model the normalized residual is whitened by a unit Matérn member
    whose noise.sigma multiplies the per-pixel std (the DhdtObservation
    convention). Pixels outside `valid` (v_mask under mask_unobserved) carry
    no misfit; they are zeroed before whitening.
    """

    name = "logvel"

    def __init__(self, *, u_obs, v_obs, valid, time: float, sigma: float,
                 nu: float, eps: float, weight: LossWeight,
                 noise: Optional[MaternNoise] = None, noise_model=None,
                 err_log=None):
        super().__init__(weight=weight)
        self.u_obs = u_obs
        self.v_obs = v_obs
        self.valid = valid
        self.time = time
        self.sigma = sigma
        self.nu = nu
        self.eps = eps
        self.noise = noise
        self.noise_model = noise_model
        self.err_log = err_log
        self.log_U_obs = 0.5 * torch.log(u_obs ** 2 + v_obs ** 2 + eps ** 2)

    @property
    def required_times(self):
        return (self.time,)

    def _sigma_pixel(self):
        sigma = self.sigma if self.err_log is None else torch.clamp(self.err_log, min=self.sigma)
        if self.noise is not None:
            sigma = sigma * self.noise.sigma
        return sigma

    def _normalized(self, sim):
        u_pred, v_pred = VelocityObservation._predicted(sim.at(self.time))
        log_U = 0.5 * torch.log(u_pred ** 2 + v_pred ** 2 + self.eps ** 2)
        return (log_U - self.log_U_obs) / self._sigma_pixel() * self.valid

    def residuals(self, *, sim, physical, config, domain, mask, dx):
        r = self._normalized(sim)
        z = _whiten(self.noise_model, r) if self.noise is not None else r
        return {"r": r, "z": z}

    def loss(self, *, sim, physical, config, domain, mask, dx, weight):
        r = self._normalized(sim)
        if self.noise is not None:
            return config.loss_scale * weight * _huber(_whiten(self.noise_model, r), self.nu).sum()
        return config.loss_scale * dx ** 2 * weight * _huber(r, self.nu).sum()

    def randomized(self, *, eps_logU=None):
        eps_logU = torch.randn_like(self.u_obs) if eps_logU is None else eps_logU
        if self.noise is not None:
            eps_logU = GGaPPMap.apply(self.noise_model, eps_logU.contiguous())
        # perturb the regularized speed, keep the direction
        U = torch.exp(self.log_U_obs)
        U_new = U * torch.exp(eps_logU * self._sigma_pixel() * self.valid)
        f = torch.sqrt(torch.clamp(U_new ** 2 - self.eps ** 2, min=0.0)) \
            / torch.sqrt(torch.clamp(U ** 2 - self.eps ** 2, min=1e-12))
        return LogSpeedObservation(
            u_obs=self.u_obs * f, v_obs=self.v_obs * f, valid=self.valid,
            time=self.time, sigma=self.sigma, nu=self.nu, eps=self.eps,
            weight=self.weight, noise=self.noise, noise_model=self.noise_model,
            err_log=self.err_log)

    def diagnostics(self):
        return {"logvel_valid": self.valid}


class ExtentObservation(Observation):
    """Glacier-extent misfit (Brier-style) at the inventory's epoch.

    Blends a thickness-derived probability with an SMB-derived one via the
    dynamics' active mask. `smb_dt` is the timescale converting SMB to a
    thickness-equivalent logit (historically `config.dt`); it is an explicit
    hyperparameter so a variable step sequence cannot silently change it.
    The extent labels themselves come through `mask` (rgi_mask ∩ domain, or
    the RTO Bernoulli realization).

    `two_sided=False` (historical) scores only the mask's ice cells — it
    penalizes missing ice where the inventory has it and leaves surplus ice
    to the surface term. `two_sided=True` is the full Brier score on every
    in-domain cell, so modelled ice outside the outline is penalized too.
    """

    name = "extent"

    def __init__(self, *, time: float, s_H: float, smb_dt: float,
                 weight: LossWeight, two_sided: bool = False,
                 logit_nuisance: Optional[LogitNuisance] = None,
                 sigma_p: Optional[float] = None):
        super().__init__(weight=weight)
        self.time = time
        self.s_H = s_H
        self.smb_dt = smb_dt
        self.two_sided = two_sided
        self.logit_nuisance = logit_nuisance
        self.sigma_p = sigma_p

    def _c_data(self, level: int, dx: float, weight: float) -> float:
        """Scale of the per-pixel Brier quadratic. With `sigma_p` (per-pixel
        class-probability noise std, weight == 1 by contract) it is
        4^L/(2σ_p²) — independent pixel errors average under restriction, so
        this is level-consistent by construction and carries no dx² or s_B.
        The legacy form weight·dx_L²/s_B² is identical under
        σ_p = s_B/√(2·weight·dx²)."""
        if self.sigma_p is not None:
            return weight * 4.0 ** level / (2.0 * self.sigma_p ** 2)
        return weight * (dx * 2 ** level) ** 2 / 0.5 ** 2

    @property
    def required_times(self):
        return (self.time,)

    def _p_g(self, H, smb, active, eps):
        """Blended extent probability at logit shift ε, and ∂p/∂ε. ε shifts
        both constituent logits — it is an error on the extent logit itself,
        whichever branch supplies it."""
        s_dyn = torch.sigmoid(H / self.s_H + eps)
        s_smb = torch.sigmoid(self.smb_dt / self.s_H * smb + eps)
        p_dyn = (2.0 * s_dyn - 1.0).clip(min=0.001, max=0.999)
        p_smb = s_smb.clip(min=0.001, max=0.999)
        p = p_dyn * (1 - active) + p_smb * active
        g = (2.0 * s_dyn * (1 - s_dyn) * (1 - active)
             + s_smb * (1 - s_smb) * active)
        return p, g

    def loss(self, *, sim, physical, config, domain, mask, dx, weight):
        # Evaluated on the snapshot's own grid: coarse H / active / smb
        # against the box-averaged (fractional) extent labels. For a
        # cell-constant p, sum_cell (p - y_i)^2 = 4^L [(p - ybar)^2 +
        # ybar (1 - ybar)], so the coarse Brier on the fraction is the fine
        # one minus an irreducible within-cell term; the one-sided form is
        # linear in y and restricts exactly.
        state = sim.at(self.time)
        level = state.level
        H = state.H
        smb = state.smb_coarse
        active = state.active
        mask_L = _restrict(mask, level)
        if self.two_sided:
            omega = _restrict(domain.domain_mask.to(torch.float32), level)
            target = mask_L
        else:
            omega = mask_L
            target = torch.ones_like(mask_L)

        c_data = self._c_data(level, dx, weight)
        eps = 0.0
        prior = None
        if self.logit_nuisance is not None and weight > 0.0:
            with torch.no_grad():
                Hd, smbd, ad = H.detach(), smb.detach(), active.detach()
                eps, prior = self.logit_nuisance.solve(
                    level=level, dx_level=dx * 2 ** level,
                    p_g=lambda e: self._p_g(Hd, smbd, ad, e),
                    omega=omega, target=target, c=c_data)

        p_extent = self._p_g(H, smb, active, eps)[0]
        J = config.loss_scale * c_data * (omega * (target - p_extent) ** 2).sum()
        if prior is not None:
            # Profile objective: the (detached) ε prior cost keeps absorption
            # visible in the loss trace.
            J = J + config.loss_scale * prior
        return J

    def residuals(self, *, sim, physical, config, domain, mask, dx):
        if self.logit_nuisance is None:
            return {}
        eps = self.logit_nuisance.eps_at(sim.at(self.time).level)
        return {} if eps is None else {"logit_eps": eps}


class BedObservation(Observation):
    """Bed misfit: flightline picks + bed-equals-DEM anchor where no ice.

    Time-independent (the bed does not evolve), so `required_times` is empty.
    The off-ice anchor uses the full DEM (topography + bathymetry), not the
    sea-level-clamped surface, so submarine bed is anchored to bathymetry.
    The anchor DEM is owned here (not read from `domain`) so RTO can perturb
    it jointly with the surface observation via a shared eps_S draw.
    """

    name = "bed"

    def __init__(self, *, bed_obs, bed_normed_coords, dem_anchor,
                 sigma: float, sigma_dem: float, nu: float,
                 weight: LossWeight, ny: int, nx: int):
        super().__init__(weight=weight)
        self.bed_obs = bed_obs
        self.bed_normed_coords = bed_normed_coords
        self.dem_anchor = dem_anchor
        self.sigma = sigma
        self.sigma_dem = sigma_dem
        self.nu = nu
        self.ny = ny
        self.nx = nx

    def loss(self, *, sim, physical, config, domain, mask, dx, weight):
        scale = config.loss_scale * dx ** 2
        bed_fine = physical.bed

        r_bed_grid = (bed_fine - self.dem_anchor) / self.sigma_dem * (1 - mask)
        J = _huber(r_bed_grid, self.nu).sum()
        # No scattered picks (no flightline file): only the off-ice anchor.
        if self.bed_obs.numel() > 0:
            bed_at_flightlines = grid_sample(
                bed_fine[None, None, :, :],
                self.bed_normed_coords[None, None, :, :],
                mode="bilinear", align_corners=False,
            ).squeeze()
            r_bed_fl = (bed_at_flightlines - self.bed_obs) / self.sigma
            J = J + _huber(r_bed_fl, self.nu).sum()
        return scale * weight * J

    def randomized(self, *, eps_bed=None, eps_S=None):
        eps_bed = torch.randn_like(self.bed_obs) if eps_bed is None else eps_bed
        eps_S = torch.randn_like(self.dem_anchor) if eps_S is None else eps_S
        # eps_S is shared with the surface observation's draw so the off-ice
        # anchor perturbation matches the surface perturbation, preserving the
        # historical RTO noise bookkeeping.
        return BedObservation(
            bed_obs=self.bed_obs + eps_bed * self.sigma,
            bed_normed_coords=self.bed_normed_coords,
            dem_anchor=self.dem_anchor + eps_S * self.sigma_dem,
            sigma=self.sigma, sigma_dem=self.sigma_dem, nu=self.nu,
            weight=self.weight, ny=self.ny, nx=self.nx)

    def diagnostics(self):
        """Rasterize the scattered picks onto the finest grid (NaN = no data),
        using the same normalized coordinates the loss feeds to grid_sample."""
        cn = self.bed_normed_coords[:, 0]
        rn = self.bed_normed_coords[:, 1]
        col = (((cn + 1.0) * self.nx - 1.0) / 2.0).round().long().clamp_(0, self.nx - 1)
        row = (((rn + 1.0) * self.ny - 1.0) / 2.0).round().long().clamp_(0, self.ny - 1)
        raster = torch.full((self.ny, self.nx), float("nan"),
                            dtype=torch.float32, device="cuda")
        if self.bed_obs.numel() > 0:
            raster[row, col] = self.bed_obs.to(torch.float32)
        return {"bed_obs": raster}


class SnowlineObservation(Observation):
    """Snowline (ELA-proxy) misfit at the composite's nominal epoch.

    The end-of-summer snowline product gives, per cell, the fraction of the
    glacierized subarea that retained snow (`snow_label` in [0, 1]). The model
    produces a logit by scaling the SMB field at the observation time, so
    sigmoid(SMB / s_smb) reads as P(cell is above the ELA). Restricted to
    `snow_mask` (valid, glacierized cells); Brier-scored.

    `two_sided=False` (historical) weights the score by the observed snow
    fraction, so only "snow observed, model bare" is penalized — the model may
    keep snow below the observed snowline for free. `two_sided=True` is the
    full Brier score against the fraction, penalizing both directions.

    `times` (default: the single composite epoch) lists the emission times
    whose step SMBs the model probability averages over: P = mean over the
    times of sigmoid(SMB_t / s_smb). For a label that is the fraction of
    SEASONS with snow (Greenland: 21 yearly snowlines) under year-by-year
    forcing, the times are the step ends carrying those years, and the mean
    of the per-year probabilities is the model's fraction of seasons —
    averaging the SMBs first would compare the composite with one year's
    weather (and the sigmoid of a mean is not the mean of sigmoids).

    `loss="hinge"` replaces the Brier score on a probability by a squared
    hinge on the SMB itself. A snowline label carries the SIGN of the
    season's SMB and nothing about its magnitude, but a probability link
    sigmoid(SMB / s) turns magnitude into misfit: where |SMB| is within a
    few s of zero for physical reasons (Greenland's dry interior, 0.1-0.5
    m/yr against label 1.00 in every year) the residual never closes and
    ~1 M cells pull SMB - i.e. precipitation - up (inverse_v3, 2026-09).
    Per cell i and season t, with label y in [0, 1] (the snow-covered
    fraction of the glacierized subarea), SMB b, margin m >= 0:

        v+ = relu(m - b)      violation of "snow"  (b should be >= +m)
        v- = relu(m + b)      violation of "bare"  (b should be <= -m)
        l  = y rho(v+) + (1 - y) rho(v-),   rho(v) = v^2 / 2
        J  = loss_scale * weight * 4^level / s_smb^2 * sum_i omega_i mean_t l

    (rho is the pseudo-Huber delta^2 (sqrt(1 + (v/delta)^2) - 1) when
    `huber` = delta is set, quadratic below delta and linear above, for
    misclassified product pixels; `two_sided=False` drops the v- term.) It is
    the one-sided Gaussian: "b_true > 0 observed, model error N(0, s_smb^2)"
    has the exact log-likelihood -log Phi(b / s), whose wrong-side asymptote
    is b^2 / (2 s^2) and whose right side -> 0; the hinge keeps that
    asymptote and makes the right side EXACTLY zero, so a cell that is right
    by the margin contributes no loss and no gradient whatever its SMB, and a
    cell that is wrong feels a gradient LINEAR in the violation (the Brier /
    logistic gradient ~ p(1 - p) vanishes when the model is badly wrong). For
    a fractional y the minimizer is b = m (2y - 1): the margin is the SMB
    half-width of the snowline inside a cell. s_smb is the per-cell,
    per-season SMB error std (m/yr). With per-season labels (`labels`, one
    per entry of `times`) each season is scored against ITS OWN label, so the
    term also sees which years the snowline was high; without them every
    time is scored against the composite. `hinge_window` selects that
    pairing: "mean_prob" instead averages the model's SNOW PROBABILITY over
    the window and hinges on its residual against the composite fraction,
    which is what the product observes -- see _hinge_loss. No logit
    nuisance in this mode (that
    machinery profiles an error on a probability's logit).
    """

    name = "snow"

    def __init__(self, *, snow_label, snow_mask, time: float, s_smb: float,
                 weight: LossWeight, two_sided: bool = False,
                 logit_nuisance: Optional[LogitNuisance] = None,
                 sigma_p: Optional[float] = None,
                 times: Optional[Sequence[float]] = None,
                 loss: str = "brier", margin: float = 0.0,
                 huber: Optional[float] = None,
                 labels: Optional[Sequence[torch.Tensor]] = None,
                 hinge_window: str = "per_season",
                 margin_prob: float = 0.05,
                 prob_scale: Optional[float] = None):
        super().__init__(weight=weight)
        if loss not in ("brier", "hinge"):
            raise ValueError(f"SnowlineObservation loss={loss!r}: expected 'brier' or 'hinge'")
        if loss == "hinge" and logit_nuisance is not None:
            raise ValueError("SnowlineObservation: loss='hinge' has no logit nuisance; "
                             "set logit_error=None (use `huber` for robustness)")
        if hinge_window not in ("per_season", "mean_smb", "mean_prob"):
            raise ValueError(f"SnowlineObservation hinge_window={hinge_window!r}: expected "
                             "'per_season', 'mean_smb' or 'mean_prob'")
        if hinge_window != "per_season" and loss != "hinge":
            raise ValueError("SnowlineObservation: hinge_window applies to loss='hinge'")
        if hinge_window == "mean_prob" and sigma_p is None:
            raise ValueError("SnowlineObservation: hinge_window='mean_prob' scores a "
                             "probability residual, so it needs sigma_p (the per-pixel "
                             "snow-fraction noise std) as its scale")
        self.hinge_window = hinge_window
        self.margin_prob = float(margin_prob)
        # Width of the smooth indicator in "mean_prob". It is a NUMERICAL
        # smoothing of 1[b > 0], not an error std, and the two want opposite
        # values: at s_smb = 0.35 the interior reports P(snow) = 0.69 against
        # a label of 0.996 while the model's own hard indicator gives 0.990,
        # so the residual is manufactured by the smoothing and the term
        # chases it (61 % of the gradient above 2000 m, precipitation pulled
        # up - the v3 Brier pathology). It must be small against the
        # season-to-season SMB scatter: 0.02 gives P = 0.987 and 1.3 %.
        self.prob_scale = float(s_smb if prob_scale is None else prob_scale)
        self.logit_nuisance = logit_nuisance
        self.sigma_p = sigma_p
        self.snow_label = snow_label
        self.snow_mask = snow_mask
        self.time = time
        self.times = tuple(float(t) for t in times) if times else (float(time),)
        self.s_smb = s_smb
        self.two_sided = two_sided
        self.loss_kind = loss
        self.margin = float(margin)
        self.huber = None if huber is None else float(huber)
        # per-season labels, uint8 percent on the fine grid (one per time)
        if labels is not None and len(labels) != len(self.times):
            raise ValueError("SnowlineObservation: one label per time expected")
        self.labels = labels
        self._targets = {0: (snow_mask, snow_label)}
        self._season_targets = {}

    @property
    def required_times(self):
        return self.times

    def _target_at(self, level: int):
        """(snow_mask, snow_label) box-restricted to `level`: the mask
        becomes the valid fraction, the label its mask-weighted mean."""
        if level not in self._targets:
            m = _restrict(self.snow_mask, level)
            lab = _restrict_weighted(self.snow_label, self.snow_mask, level)
            self._targets[level] = (m, lab)
        return self._targets[level]

    def _season_label_at(self, k: int, level: int):
        """Season k's label restricted to `level` (mask-weighted mean); the
        composite when no per-season labels were given. Fine-grid labels stay
        uint8 percent on the device and are decoded per use."""
        if self.labels is None:
            return self._target_at(level)[1]
        if level == 0:
            return self.labels[k].to(torch.float32) / 100.0
        key = (k, level)
        if key not in self._season_targets:
            self._season_targets[key] = _restrict_weighted(
                self.labels[k].to(torch.float32) / 100.0, self.snow_mask, level)
        return self._season_targets[key]

    def _rho(self, v):
        if self.huber is None:
            return 0.5 * v * v
        d = self.huber
        return d * d * (torch.sqrt(1.0 + (v / d) ** 2) - 1.0)

    def _hinge_loss(self, *, sim, config, weight):
        """How the window's seasons are paired with the label. `hinge_window`:

          "per_season" (default)  mean_t rho(hinge(b_t)) vs each season's own
                                  label, the historical behaviour.
          "mean_smb"              rho(hinge(mean_t b_t)) vs the composite.
          "mean_prob"             rho(relu(|mean_t sigmoid(b_t/s_smb) - y|
                                  - margin_prob)) / sigma_p^2.

        Which pairing is right depends on what the label observes. The model's
        b_t is one season's SMB, whose zero contour is that year's ELA. The
        product records the END-OF-SUMMER SNOWLINE, i.e. the ice-firn
        interface, which survives several years of melt and so integrates
        them: it is a low-pass filter on the model's quantity. Scoring season
        against season therefore asks the model to reproduce a filtered
        observable at full bandwidth, which it cannot do at any parameter
        setting, and the term spends its gradient on the difference (at the
        2019 state, ~280 k cells scored wrong-side). Averaging the model over
        the window first compares like with like: mean_t b_t against the
        fraction of seasons that ended with snow, which is a firn-presence
        probability. Its minimizer is mean_t b_t = margin (2y - 1), so a cell
        that held snow in 70 % of seasons wants a slightly positive mean SMB.

        WARNING on "mean_smb": it is the literal reading of "average the ELA
        over the window", but it is NOT satisfiable at the truth. With a
        fractional y and `two_sided`, both branches are live, so a cell pays
        y rho(relu(m - b)) + (1 - y) rho(relu(m + b)) and only |b| <= m gives
        zero. Every cell in the transition band, where y is fractional over
        several hundred metres of elevation while the true mean SMB runs from
        clearly negative to clearly positive, therefore carries a standing
        gradient pulling its mean SMB toward zero -- i.e. it FLATTENS the
        SMB-elevation gradient exactly where the snowline's sensitivity is
        set. Raising `margin` does not help: the floor at y = 0.5 is rho(m),
        so the loss grows with it. On a synthetic band (sigma_y 0.5 m/yr,
        21 seasons) the true state scores 0.0013 under "per_season" and
        0.985 under "mean_smb". Kept because it is sometimes the right thing
        for a nearly binary label, but not the default.

        "mean_prob" is the pairing that the product actually justifies. The
        model's ELA is averaged as a PROBABILITY, not as an SMB -- mean_t
        sigmoid(b_t / s_smb) is the model's fraction of seasons ending with
        snow, which is what `snow_fraction` measures -- and the hinge is
        taken on the residual against the label, so the term saturates once
        the model is within `margin_prob` of it. That keeps the property the
        hinge was adopted for, which the Brier score lacks: in the interior
        y = 1 and p ~ 0.95, and a Brier term keeps paying 0.05 and pulling
        precipitation up, while this one is exactly zero. `sigma_p` is the
        scale, since the residual is dimensionless.
        """
        states = [sim.at(t) for t in self.times]
        level = states[0].level
        omega, composite = self._target_at(level)
        if self.hinge_window == "mean_prob":
            p = torch.sigmoid(states[0].smb_coarse / self.prob_scale)
            for st in states[1:]:
                p = p + torch.sigmoid(st.smb_coarse / self.prob_scale)
            p = p / float(len(states))
            total = self._rho(torch.relu((p - composite).abs() - self.margin_prob))
            c = weight * 4.0 ** level / self.sigma_p ** 2
            return config.loss_scale * c * (omega * total).sum()
        if self.hinge_window == "mean_smb":
            b = states[0].smb_coarse
            for st in states[1:]:
                b = b + st.smb_coarse
            b = b / float(len(states))
            total = composite * self._rho(torch.relu(self.margin - b))
            if self.two_sided:
                total = total + (1.0 - composite) * self._rho(torch.relu(self.margin + b))
            n_seasons = 1.0
        else:
            total = None
            for k, st in enumerate(states):
                b = st.smb_coarse
                y = self._season_label_at(k, level)
                l = y * self._rho(torch.relu(self.margin - b))
                if self.two_sided:
                    l = l + (1.0 - y) * self._rho(torch.relu(self.margin + b))
                total = l if total is None else total + l
            n_seasons = float(len(states))
        c = weight * 4.0 ** level / self.s_smb ** 2
        return config.loss_scale * c * (omega * total).sum() / n_seasons

    def loss(self, *, sim, physical, config, domain, mask, dx, weight):
        if self.loss_kind == "hinge":
            return self._hinge_loss(sim=sim, config=config, weight=weight)
        # Evaluated on the snapshot's own grid (see ExtentObservation.loss
        # for why the Brier on box-averaged targets is the right coarse form).
        states = [sim.at(t) for t in self.times]
        level = states[0].level
        logits = [st.smb_coarse / self.s_smb for st in states]
        n_t = float(len(logits))
        snow_mask, snow_label = self._target_at(level)
        if self.two_sided:
            omega, target = snow_mask, snow_label
        else:
            omega, target = snow_mask * snow_label, torch.ones_like(snow_label)

        if self.sigma_p is not None:
            c_data = weight * 4.0 ** level / (2.0 * self.sigma_p ** 2)
        else:
            c_data = weight * (dx * 2 ** level) ** 2 / 0.25 ** 2
        eps = 0.0
        prior = None
        if self.logit_nuisance is not None and weight > 0.0:
            with torch.no_grad():
                ld = [lg.detach() for lg in logits]

                def p_g(e):
                    # mean over the times of the per-time probability and slope
                    s = sum(torch.sigmoid(l + e) for l in ld) / n_t
                    g = sum((lambda q: q * (1 - q))(torch.sigmoid(l + e)) for l in ld) / n_t
                    return s, g
                eps, prior = self.logit_nuisance.solve(
                    level=level, dx_level=dx * 2 ** level,
                    p_g=p_g, omega=omega, target=target, c=c_data)

        y = sum(torch.sigmoid(lg + eps) for lg in logits) / n_t
        J = config.loss_scale * c_data * (omega * (target - y) ** 2).sum()
        if prior is not None:
            J = J + config.loss_scale * prior
        return J

    def residuals(self, *, sim, physical, config, domain, mask, dx):
        if self.logit_nuisance is None:
            return {}
        eps = self.logit_nuisance.eps_at(sim.at(self.times[0]).level)
        return {} if eps is None else {"logit_eps": eps}

    def diagnostics(self):
        return {"snow_label": self.snow_label, "snow_mask": self.snow_mask}


class DhdtObservation(Observation):
    """Surface elevation-change-rate misfit (Huber) over the product's window.

    The model rate is a true two-snapshot difference over the observation
    window [t0, t1]:

        dHdt_model = (H(t1) - H(t0)) / (t1 - t0),

    compared against the observed rate (Hugonnet), with residuals normalized
    by the per-pixel uncertainty floored at `sigma_floor`. With a `noise`
    model the normalized residual is whitened by a unit-sigma Matérn member,
    and noise.sigma is a multiplier on the per-pixel std (σ=1 takes the
    product's reported error as the marginal).

    `legacy_final_step` reproduces the historical behavior for input files
    without time attrs: the rate over the final emitted step,
    (H_final - H_prev) / dt_final (the *actual* final step length — with a
    snapped step sequence this is not necessarily config.dt).
    """

    name = "dhdt"

    def __init__(self, *, dhdt, dhdt_err, dhdt_mask, t0: float, t1: float,
                 sigma_floor: float, nu: float, weight: LossWeight,
                 legacy_final_step: bool = False,
                 noise: Optional[MaternNoise] = None, noise_model=None,
                 name: Optional[str] = None, sigma_rel: float = 0.0,
                 sigma_rel_radius: int = 0):
        super().__init__(weight=weight)
        if name is not None:            # a second product (another window) needs its own key
            self.name = name
        self.dhdt = dhdt
        self.dhdt_err = dhdt_err
        self.dhdt_mask = dhdt_mask
        self.t0 = t0
        self.t1 = t1
        self.sigma_floor = sigma_floor
        # model structural error as a fraction of the observed rate (2026-09-21):
        # a retreating outlet thinning 1 m/yr is not known to the product's
        # 1 cm/yr formal error by the model, while the interior's cm/yr are.
        self.sigma_rel = float(sigma_rel)
        self.sigma_rel_radius = int(sigma_rel_radius)      # cells, on the fine grid
        self._rel_ref = None
        self.nu = nu
        self.legacy_final_step = legacy_final_step
        self.noise = noise
        self.noise_model = noise_model

    @property
    def required_times(self):
        return () if self.legacy_final_step else (self.t0, self.t1)

    def model_rate(self, sim, space: str = "fine") -> torch.Tensor:
        """The model-side elevation-change rate this observation is compared
        against. Both `loss` and the drivers' dhdt diagnostic call this, so
        the VTI field shows exactly the quantity the misfit penalizes.
        `space` selects the fine (prolonged) or coarse grid."""
        if space not in ("fine", "coarse"):
            raise ValueError(f"space must be 'fine' or 'coarse', got {space!r}")
        if self.legacy_final_step:
            H1 = sim.final.H_fine if space == "fine" else sim.final.H
            H0 = sim.H_prev_fine if space == "fine" else sim.H_prev
            return (H1 - H0) / sim.final.dt_step
        s0, s1 = sim.at(self.t0), sim.at(self.t1)
        if space == "fine":
            return (s1.H_fine - s0.H_fine) / (self.t1 - self.t0)
        return (s1.H - s0.H) / (self.t1 - self.t0)

    def _sigma_pixel(self) -> torch.Tensor:
        """Per-pixel error std: the product's own error clamped at
        `sigma_floor`, times the noise model's multiplier when present (the
        Matérn member itself is registered with unit sigma)."""
        sigma = torch.clamp(self.dhdt_err, min=self.sigma_floor)
        if self.sigma_rel > 0.0:
            if self._rel_ref is None:
                self._rel_ref = _local_max(self.dhdt.nan_to_num(), self.sigma_rel_radius)
            sigma = torch.maximum(sigma, self.sigma_rel * self._rel_ref)
        if self.noise is not None:
            sigma = sigma * self.noise.sigma
        return sigma

    def residuals(self, *, sim, physical, config, domain, mask, dx):
        dhdt_model = self.model_rate(sim, "fine")
        r = (dhdt_model - self.dhdt) / self._sigma_pixel() * self.dhdt_mask
        z = _whiten(self.noise_model, r) if self.noise is not None else r
        return {"r": r, "z": z}

    def loss(self, *, sim, physical, config, domain, mask, dx, weight):
        if self.noise is not None:
            dhdt_model = self.model_rate(sim, "fine")
            r = (dhdt_model - self.dhdt) / self._sigma_pixel() * self.dhdt_mask
            z = _whiten(self.noise_model, r)
            z, fp_prior = self._apply_fingerprints(z, sim.final.level, self.nu)
            J = config.loss_scale * weight * _huber(z, self.nu).sum()
            if fp_prior is not None:
                J = J + config.loss_scale * weight * fp_prior
            return J
        scale = config.loss_scale * dx ** 2
        dhdt_model = self.model_rate(sim, "fine")
        sigma = self._sigma_pixel()
        r = (dhdt_model - self.dhdt) / sigma * self.dhdt_mask
        return scale * weight * _huber(r, self.nu).sum()

    def randomized(self, *, eps_dhdt=None):
        eps_dhdt = torch.randn_like(self.dhdt) if eps_dhdt is None else eps_dhdt
        sigma = self._sigma_pixel()
        if self.noise is not None:
            # Unit-sigma correlated field, scaled by the per-pixel std.
            eps_dhdt = GGaPPMap.apply(self.noise_model, eps_dhdt.contiguous())
        return DhdtObservation(
            dhdt=self.dhdt + eps_dhdt * sigma * self.dhdt_mask,
            dhdt_err=self.dhdt_err, dhdt_mask=self.dhdt_mask,
            t0=self.t0, t1=self.t1, sigma_floor=self.sigma_floor, nu=self.nu,
            weight=self.weight, legacy_final_step=self.legacy_final_step,
            noise=self.noise, noise_model=self.noise_model,
            name=self.name if self.name != "dhdt" else None, sigma_rel=self.sigma_rel,
            sigma_rel_radius=self.sigma_rel_radius)

    def diagnostics(self):
        return {"dhdt": self.dhdt, "dhdt_err": self.dhdt_err,
                "dhdt_mask": self.dhdt_mask}


class SurgeVelocityDhdtObservation(Observation):
    """Velocity and dh/dt scored jointly under a per-glacier FLUX factor.

    The model cannot surge: its flux is the cycle-mean (balance) flux. On a
    surge-type glacier (RGI surge_type == 3) the flux during the observation
    window is taken to be phi(zeta) times the model's,

        phi(zeta) = phi_toe (1 - zeta) + phi_head zeta,    phi in (0, 1]^2,

    zeta = `loss.hypsometric_position` (0 toe, 1 head). The forward model is
    untouched; phi enters the two observation operators only:

        velocity :  observed = phi(zeta) * model
        dh/dt    :  observed = SMB - div(phi q)
                             = rate + (1 - phi(zeta)) d - (phi_head - phi_toe) G

    with `rate` the model's two-snapshot thickness rate, d = SMB - rate its
    window-mean flux divergence (`SimResult.smb_window_mean`; zero where the
    model holds no ice at either end of the window, where continuity is not
    what sets the rate), and G = q . grad(zeta) from `loss.hypsometric_flux`.
    d is averaged over `n_bands` equal-area zeta bands per glacier
    (`loss.hypsometric_band_mean`; None keeps it pixelwise): a factor on the
    along-flow flux says nothing about how the model distributes emergence
    across a contour. d is never differenced from fluxes — its across-contour
    structure is the SMB's (within-band sd ~0.5 m/yr on the delta surge
    glaciers against 0.13-0.24 for the rate): avalanche deposition in the
    upper half (r = 0.75-0.92), the debris melt multiplier in the lower
    (r = -0.5 to -0.8), and it is nearly uncorrelated with the observed
    residual's across-contour part (r = -0.17 to +0.19). d is also zero off
    the surge-type glaciers: whitening is not local, and a neighbour's d
    would otherwise be scaled by this glacier's factors.
    A stagnant tongue (phi_toe -> 0) is thus predicted to thin at its
    ablation rate, and the ice a rising phi lets in from above but not out
    below piles up mid-glacier (the G term); total mass change is conserved.
    Both residuals are linear in (phi_head, phi_toe), so the factors are
    profiled per glacier over the SUM of the two whitened costs,

        loss = loss_scale * [ c_vel(phi) + c_dhdt(phi)
                              + alpha_head ln(1/phi_head) + alpha_toe ln(1/phi_toe) ],

    by `loss.profiled_velocity_log_likelihood` (one convex inner solve; phi
    detached, envelope gradient). Every other glacier, and every unlabelled
    pixel, gets the plain likelihoods exactly (phi = 1). Both members must
    carry a MaternNoise model. Motivation and the delta measurements: see
    CLAUDE.md ("Joint flux factor").

    `vel` / `dhdt` are ordinary observations kept as `children` (found by
    name through `GlacierProblem.get_observation`); their own surge settings
    are not used. Diagnostics: `surge_factors` ({"labels", "eta_head",
    "eta_toe"}), `loss_parts` (velocity / dh/dt / prior shares of the last
    value) and the `residuals()` fields.
    """

    name = "surge"

    def __init__(self, *, vel, dhdt, zeta, alpha_head: float, alpha_toe: float,
                 ice_min: float, weight: LossWeight = 1.0,
                 n_bands: Optional[int] = 20, eta_floor=None):
        super().__init__(weight=weight)
        if vel.noise is None or dhdt.noise is None:
            raise ValueError("SurgeVelocityDhdtObservation: both the velocity and the "
                             "dh/dt member need a MaternNoise model (whitened misfits)")
        if dhdt.legacy_final_step:
            raise ValueError("SurgeVelocityDhdtObservation: the dh/dt product has no "
                             "time window (legacy final-step mode)")
        if alpha_head <= 0 or alpha_toe <= 0:
            raise ValueError("SurgeVelocityDhdtObservation: alpha_head and alpha_toe must be > 0")
        self.vel = vel
        self.dhdt = dhdt
        self.children = (vel, dhdt)
        self.zeta = zeta
        self.alpha_head = float(alpha_head)
        self.alpha_toe = float(alpha_toe)
        self.ice_min = float(ice_min)
        self.n_bands = n_bands
        # (n_glaciers,) lower bound on both factors, or None
        # (`loss.surge_factor_floor`; SurgeVelocityDhdtSpec.max_excess).
        self.eta_floor = eta_floor
        self.noise = vel.noise          # weight == 1 contract (validate_noise_weights)
        self.surge_factors = None
        self.profile_passes = None
        self._labels = None
        self._index = None

    @property
    def required_times(self):
        return tuple(sorted(set(self.vel.required_times) | set(self.dhdt.required_times)))

    @property
    def smb_windows(self):
        return ((self.dhdt.t0, self.dhdt.t1),)

    def _surge_labels(self, domain):
        """Flattened labels, -1 on every pixel without a factor (static)."""
        if self._labels is None:
            lab, _ = surge_alpha(domain.surge_type, domain.rgi_label.ravel(), 1.0, None)
            self._labels = lab
            self._index = hypsometric_flux_index(lab, self.zeta.ravel(),
                                                 n_bands=self.n_bands)
        return self._labels

    def _stacks(self, sim, domain):
        """Whitened (N, 2) stacks with residual = o - phi_head B_head - phi_toe B_toe
        for both members (the dh/dt ones padded with a zero second column)."""
        lab = self._surge_labels(domain)
        z = self.zeta
        v, h = self.vel, self.dhdt
        u_pred, v_pred = v._predicted(sim.at(v.time))
        m = v._valid_mask()
        W = v.noise_model
        su, sv = v._sigma_uv() if v.sigma_pixel is not None else (1.0, 1.0)

        def pair(a, b):
            return torch.stack((_whiten(W, a).ravel(), _whiten(W, b).ravel()), dim=1)

        Vo = pair(m * v.u_obs / su, m * v.v_obs / sv)
        Vm = pair(m * u_pred / su, m * v_pred / sv)
        Vh = pair(m * z * u_pred / su, m * z * v_pred / sv)

        rate = h.model_rate(sim, "fine")
        smb = sim.smb_window_mean(h.t0, h.t1, "fine")
        ice = ((sim.at(h.t0).H_fine > self.ice_min)
               & (sim.at(h.t1).H_fine > self.ice_min)).to(rate.dtype)
        d = (smb - rate) * ice
        if self.n_bands is not None:
            d = hypsometric_band_mean(d.ravel(), self._index).reshape(d.shape)
        else:
            d = d * (lab >= 0).reshape(d.shape).to(d.dtype)
        G = hypsometric_flux(d.ravel(), self._index).reshape(d.shape)
        w = h.dhdt_mask / h._sigma_pixel()
        Wd = h.noise_model
        Zr = _whiten(Wd, (rate - h.dhdt) * w).ravel()
        Zd = _whiten(Wd, d * w).ravel()
        Zh = _whiten(Wd, (z * d + G) * w).ravel()
        zero = torch.zeros_like(Zr)

        def pad(a):
            return torch.stack((a, zero), dim=1)

        return {"labels": lab, "Vo": Vo, "Vh": Vh, "Vt": Vm - Vh,
                "Do": pad(Zr + Zd), "Dh": pad(Zh), "Dt": pad(Zd - Zh),
                "rate": rate, "d": d, "G": G}

    def _factor_fields(self, lab):
        """Per-pixel (phi_head, phi_toe) from the last fit, 1 without a factor."""
        G = int(lab.max()) + 1 if lab.numel() else 0
        f = self.surge_factors
        out = []
        for key in ("eta_head", "eta_toe"):
            e = torch.ones(max(G, 1), device=lab.device, dtype=torch.float32)
            if f is not None and f["labels"].numel():
                e[f["labels"]] = f[key].to(torch.float32)
            out.append(torch.where(lab >= 0, e[lab.clamp_min(0)], torch.ones_like(e[:1])))
        return out

    def loss(self, *, sim, physical, config, domain, mask, dx, weight):
        scale = config.loss_scale
        st = self._stacks(sim, domain)
        lab = st["labels"]
        N = lab.shape[0]
        G = domain.surge_type.shape[0]
        dev = lab.device
        nu = torch.cat((torch.full((N,), float(self.vel.nu), device=dev),
                        torch.full((N,), float(self.dhdt.nu), device=dev)))
        alpha = torch.tensor([[self.alpha_head], [self.alpha_toe]],
                             device=dev, dtype=torch.float32).expand(2, G)
        J, post = profiled_velocity_log_likelihood(
            torch.cat((st["Vo"], st["Do"])),
            (torch.cat((st["Vh"], st["Dh"])), torch.cat((st["Vt"], st["Dt"]))),
            torch.ones(2 * N, device=dev, dtype=torch.float32),
            torch.cat((lab, lab)), alpha, nu, weight, scale, eta_min=self.eta_floor)
        self.surge_factors = {"labels": post["labels"], "eta_head": post["eta"][0],
                              "eta_toe": post["eta"][1]}
        if self.eta_floor is not None:
            self.surge_factors["floor"] = self.eta_floor[post["labels"]]
        self.profile_passes = post["passes"]
        if not post["converged"]:
            print(f"[surge] WARNING: flux-factor profile not converged after "
                  f"{post['passes']} passes; the envelope gradient is approximate")
        with torch.no_grad():
            fh, ft = self._factor_fields(lab)
            rv = st["Vo"] - fh[:, None] * st["Vh"] - ft[:, None] * st["Vt"]
            rd = st["Do"] - fh[:, None] * st["Dh"] - ft[:, None] * st["Dt"]
            prior = -(self.alpha_head * torch.log(post["eta"][0])
                      + self.alpha_toe * torch.log(post["eta"][1])).sum()
            k = scale * weight
            self.loss_parts = {
                "U": float(k * _huber(torch.sqrt(rv.square().sum(-1)), self.vel.nu).sum()),
                "dHdt": float(k * _huber(torch.sqrt(rd.square().sum(-1)), self.dhdt.nu).sum()),
                "prior": float(k * prior)}
        return J

    def residuals(self, *, sim, physical, config, domain, mask, dx):
        """The members' plain residuals (`vel_*`, `dhdt_*`) plus the coupled
        picture at freshly fitted factors: `phi` (the flux factor field),
        `dhdt_pred` (the dh/dt the product is predicted to see, m/yr),
        `flux_div` (d) and the whitened coupled residuals `vel_zc_u/v`,
        `dhdt_zc`."""
        kw = dict(sim=sim, physical=physical, config=config, domain=domain, mask=mask, dx=dx)
        out = {f"vel_{k}": x for k, x in self.vel.residuals(**kw).items()}
        out.update({f"dhdt_{k}": x for k, x in self.dhdt.residuals(**kw).items()})
        with torch.no_grad():
            self.loss(weight=1.0, **kw)
            st = self._stacks(sim, domain)
            fh, ft = self._factor_fields(st["labels"])
            shape = self.zeta.shape
            z = self.zeta.ravel()
            phi = ft * (1 - z) + fh * z
            rv = st["Vo"] - fh[:, None] * st["Vh"] - ft[:, None] * st["Vt"]
            rd = st["Do"] - fh[:, None] * st["Dh"] - ft[:, None] * st["Dt"]
            out["phi"] = phi.reshape(shape)
            out["flux_div"] = st["d"]
            out["dhdt_pred"] = (st["rate"] + (1 - phi.reshape(shape)) * st["d"]
                                - (fh - ft).reshape(shape) * st["G"])
            out["vel_zc_u"] = rv[:, 0].reshape(shape)
            out["vel_zc_v"] = rv[:, 1].reshape(shape)
            out["dhdt_zc"] = rd[:, 0].reshape(shape)
        return out

    def randomized(self, *, eps_u=None, eps_v=None, eps_dhdt=None):
        return SurgeVelocityDhdtObservation(
            vel=self.vel.randomized(eps_u=eps_u, eps_v=eps_v),
            dhdt=self.dhdt.randomized(eps_dhdt=eps_dhdt),
            zeta=self.zeta, alpha_head=self.alpha_head, alpha_toe=self.alpha_toe,
            ice_min=self.ice_min, weight=self.weight, n_bands=self.n_bands,
            eta_floor=self.eta_floor)

    def diagnostics(self):
        out = dict(self.vel.diagnostics())
        out.update(self.dhdt.diagnostics())
        out["surge_zeta"] = self.zeta
        return out


def build_divide_mask(rgi_label, domain_mask, u_obs, v_obs, v_mask, *,
                      u_conf: float, buffer_px: int) -> torch.Tensor:
    """0/1 float mask of drainage-divide pixels where cross-basin flux is
    penalized.

    Starts from inter-glacier boundaries (4-neighbor pairs of distinct
    non-negative RGI labels), dilates by `buffer_px`, then removes pixels the
    velocity mosaic identifies as confluences — valid observations moving
    faster than `u_conf`. At a true divide the ice barely moves (or feature
    tracking has no data), so slow/no-data boundary pixels are kept; where a
    tributary legitimately crosses its RGI boundary into a trunk, the observed
    speed is high and the penalty is dropped. Device-agnostic and standalone
    so it can be validated against the inputs without building a problem.
    """
    lab = rgi_label
    boundary = torch.zeros_like(lab, dtype=torch.bool)
    for a_sl, b_sl in (
        ((slice(1, None), slice(None)), (slice(None, -1), slice(None))),
        ((slice(None), slice(1, None)), (slice(None), slice(None, -1))),
    ):
        a, b = lab[a_sl], lab[b_sl]
        differs = (a >= 0) & (b >= 0) & (a != b)
        boundary[a_sl] |= differs
        boundary[b_sl] |= differs
    if buffer_px > 0:
        boundary = torch.nn.functional.max_pool2d(
            boundary[None, None].float(), 2 * buffer_px + 1,
            stride=1, padding=buffer_px)[0, 0] > 0
    speed = torch.sqrt(u_obs ** 2 + v_obs ** 2)
    confluence = (v_mask > 0) & (speed > u_conf)
    return (boundary & ~confluence & domain_mask.bool()).to(torch.float32)


class DivideFluxObservation(Observation):
    """Cross-basin flux penalty: no significant ice flux across drainage
    divides between distinct RGI glaciers.

    A prior-style pseudo-observation, not a data product: it encodes the
    expert knowledge that inventory drainage divides (Bering/Yahtse, ...) do
    not exchange mass, which the Matern bed prior is too local to express and
    which the Huberized velocity misfit is too forgiving to enforce (a
    fictitious ice stream saturates the robust loss and is written off as an
    outlier). The penalty is deliberately quadratic — large fictitious fluxes
    must stay expensive — on the flux-magnitude excess over a small allowance
    `q0` (legitimate near-divide flux is O(H * a few m/yr)), normalized by
    `q_scale`. `randomized` is the identity: there is no observational noise
    to perturb.
    """

    name = "divide"

    def __init__(self, *, divide_mask, time: float, q0: float, q_scale: float,
                 weight: LossWeight):
        super().__init__(weight=weight)
        self.divide_mask = divide_mask
        self.time = time
        self.q0 = q0
        self.q_scale = q_scale

    @property
    def required_times(self):
        return (self.time,)

    def loss(self, *, sim, physical, config, domain, mask, dx, weight):
        state = sim.at(self.time)
        # Deliberately the depth-AVERAGED velocity (not surface): ice flux is
        # exactly u_bar * H in both stress schemes.
        u = (state.u_fine[:, 1:] + state.u_fine[:, :-1]) / 2.0
        v = (state.v_fine[1:, :] + state.v_fine[:-1, :]) / 2.0
        q = state.H_fine * torch.sqrt(u ** 2 + v ** 2 + 1e-6)
        excess = torch.relu(q - self.q0) / self.q_scale
        return config.loss_scale * weight * dx ** 2 * (
            self.divide_mask * excess ** 2).sum()

    def diagnostics(self):
        return {"divide_mask": self.divide_mask}


class BedSlopeObservation(Observation):
    """Flow-aligned bed-slope penalty: J = sum mask * |u . grad(B) / s_scale|^p.

    A prior-style pseudo-observation (like DivideFluxObservation), not a data
    product: it penalizes the bed for having slopes transverse to the flow —
    riegel-like ramps whose gradient points along the velocity — encoding the
    expectation that the bed under flowing ice varies little along flowlines
    (equivalently, that flow follows bed contours). u . grad(B) is exactly the
    bed-parallel-flow vertical velocity at the base, so the penalty also reads
    as "sliding ice should not be forced up/down bed steps". Whether this is a
    *sensible* prior is an open question — it fights real overdeepenings and
    riegels — hence opt-in with its own weight.

    `velocity` selects which model velocity weights the gradient: "base"
    (u - ud, glide's sliding velocity — the default, and the physically
    natural choice since only sliding ice feels the bed), "surface", or
    "average" (depth-averaged). Under SSA all three coincide.

    The dot product is formed in geographic coordinates: `col_sign`/`row_sign`
    map the raster's index axes onto +x/+y (build() derives them from the
    input file's coordinate ordering, so north-up rasters get row_sign = -1).
    `s0` is a deadband (m/yr of u.grad(B)) below which no penalty accrues;
    `s_scale` normalizes the excess before the exponent `p`; `eps` (m/yr)
    smooths |.| at zero so p <= 1 keeps finite gradients. `randomized` is the
    identity: there is no observational noise to perturb.
    """

    name = "bedslope"

    def __init__(self, *, time: float, p: float, s0: float, s_scale: float,
                 eps: float, velocity: str, col_sign: float, row_sign: float,
                 weight: LossWeight):
        super().__init__(weight=weight)
        if velocity not in ("base", "surface", "average"):
            raise ValueError(
                f"velocity must be 'base', 'surface' or 'average', got "
                f"{velocity!r}")
        self.time = time
        self.p = p
        self.s0 = s0
        self.s_scale = s_scale
        self.eps = eps
        self.velocity = velocity
        self.col_sign = col_sign
        self.row_sign = row_sign

    @property
    def required_times(self):
        return (self.time,)

    def flow_aligned_slope(self, state, bed, dx) -> torch.Tensor:
        """Cell-centered u . grad(B) (m/yr) — the quantity the loss penalizes.
        Exposed so drivers can dump it as a per-iteration diagnostic."""
        if self.velocity == "base":
            u_f, v_f = state.u_base_fine, state.v_base_fine
        elif self.velocity == "surface":
            u_f, v_f = state.u_surf_fine, state.v_surf_fine
        else:
            u_f, v_f = state.u_fine, state.v_fine
        u = (u_f[:, 1:] + u_f[:, :-1]) / 2.0
        v = (v_f[1:, :] + v_f[:-1, :]) / 2.0
        dB_drow, dB_dcol = torch.gradient(bed, spacing=dx)
        return u * self.col_sign * dB_dcol + v * self.row_sign * dB_drow

    def loss(self, *, sim, physical, config, domain, mask, dx, weight):
        state = sim.at(self.time)
        dot = self.flow_aligned_slope(state, physical.bed, dx)
        # One-sided: only ice forced UP bed steps (u.grad(B) > 0) is penalized.
        # Do not write this as sqrt(relu(dot)**2): for 0 < dot < ~3e-23 m/yr
        # (numerically-zero velocities on ice-free cells) the square underflows
        # to exactly 0 in float32 and sqrt's backward divides by zero, seeding
        # NaNs in the bed cotangent (juneau: 1240 cells -> the conditioning
        # PCG rejects the NaN rhs and the bed silently stops updating).
        r = torch.relu(dot) / self.s_scale
        #mag = torch.sqrt(dot ** 2 + self.eps ** 2)
        #r = torch.relu(mag - self.s0) / self.s_scale
        return config.loss_scale * weight * dx ** 2 * (mask * r ** self.p).sum()


# --------------------------------------------------------------------------- #
# Specs: what a domain config declares                                        #
# --------------------------------------------------------------------------- #

def _resolve_time(override: Optional[float], da, *, fallback: float,
                  what: str) -> float:
    if override is not None:
        return float(override)
    nominal, _, _ = read_time_attrs(da, fallback=fallback, what=what)
    return nominal


@dataclass(frozen=True)
class SurfaceSpec:
    weight: LossWeight = 2e-5
    sigma: float = 10.0             # ignored when `noise` is set (noise.sigma)
    nu: float = 1.0                 # pseudo-Huber threshold (NOT noise.nu)
    time: Optional[float] = None    # override; None -> file attr -> t_end
    # Correlated error model: whitened misfit, weight must be 1 (see the
    # module-level note on MaternNoise).
    noise: Optional[MaternNoise] = None

    def build(self, ctx: ObservationBuildContext) -> SurfaceObservation:
        cfg = ctx.config
        time = _resolve_time(self.time, ctx.gridded_data.elevation,
                             fallback=cfg.t_end, what="surface DEM (elevation)")
        sigma, noise_model = self.sigma, None
        if self.noise is not None:
            noise_model = _require_priors(ctx, "SurfaceSpec") \
                .noise_model("srf", self.noise)
            sigma = self.noise.sigma
        return SurfaceObservation(
            S_obs=torch.clamp(ctx.domain.dem, min=0.0), time=time,
            sigma=sigma, nu=self.nu, weight=self.weight,
            noise=self.noise, noise_model=noise_model,
            priors=getattr(ctx, "priors", None))


@dataclass(frozen=True)
class VelocitySpec:
    weight: LossWeight = 2e-5
    sigma: float = 10.0             # ignored when `noise` is set (noise.sigma)
    nu: float = 1.0                 # pseudo-Huber threshold (NOT noise.nu)
    surge_biased: bool = False
    time: Optional[float] = None
    outlier_threshold: Optional[float] = None
    # Beta(alpha, 1) priors on the per-glacier mosaic under-read factor eta
    # (surge_biased only); see VelocityObservation. None = no eta for that
    # class (fitted at eta = 1): use alpha_nonsurge=None to correct only the
    # surge-type glaciers — a finite alpha, however large, leaves a big
    # glacier's speed level nearly free (loss.surge_quadrature).
    alpha_surge: Optional[float] = 2.0
    alpha_nonsurge: Optional[float] = 6.0
    # Two-factor (along-flow) under-read for the surge-type glaciers
    # (2026-11-18): None = off (one factor per glacier, bit-identical). A
    # value gives each surge-type glacier a second factor,
    #     observed = [eta_toe (1 - zeta) + eta_head zeta] * model,
    # zeta its hypsometric position (0 toe, 1 head), eta_head ~
    # Beta(alpha_surge, 1), eta_toe ~ Beta(alpha_surge_toe, 1). The
    # quadrature cannot go below 0.013^(1/alpha) (0.65 at alpha 10, 0.11 at
    # 2, 0.013 at 1): a quiescent tongue can be stagnant, so use ~1-2 here.
    # Needs surge_biased and alpha_surge. See VelocityObservation.
    alpha_surge_toe: Optional[float] = None
    # Profile (optimize) the under-read factors per glacier instead of
    # marginalizing them on the fixed quadrature (2026-11-18; False = the
    # quadrature, bit-identical): loss = min_eta [cost + alpha ln(1/eta)].
    # No quadrature floor and no node locking — see
    # loss.profiled_velocity_log_likelihood. Applies to the single- and the
    # two-factor model; the alphas keep their meaning (alpha nats per e-fold
    # of under-read), and with no floor the toe no longer needs alpha ~ 1-2.
    surge_profile: bool = False
    # Absolute cap (m/yr) on the speed-up a factor may imply: every factor is
    # bounded below by U / (U + surge_max_excess), U the glacier's
    # `surge_excess_quantile` of observed speed (loss.surge_factor_floor).
    # None = no floor (bit-identical). Needs surge_profile.
    surge_max_excess: Optional[float] = None
    surge_excess_quantile: float = 0.99
    # False (historical): v_mask == 0 pixels are observations of ~0 velocity.
    # True: they are undefined and dropped from the misfit.
    mask_unobserved: bool = False
    # Correlated error model per component: whitened misfit, weight must be 1.
    noise: Optional[MaternNoise] = None
    # Per-pixel error stds from the mosaic's `vx_err` / `vy_err` rasters
    # (2026-09-21): sigma_c = max(sigma_floor, err_c, sigma_rel * |v_obs|)
    # per component, times `sigma` / `noise.sigma` as a multiplier (the
    # Matérn member is registered with unit sigma, its nugget is then in
    # units of the per-pixel std — the DhdtSpec convention). The floor
    # covers the mosaic's zero-error pixels (ITS_LIVE reports 0 on most of
    # the ablation zone) and the model's own error on slow ice; `sigma_rel`
    # is the model's structural error on fast ice (resolution, physics).
    # Motivation: with a scalar sigma of 100 m/yr the interior (7-20 m/yr,
    # product error 0-3) is unconstrained, so flux divergence can absorb any
    # accumulation excess and the mass budget is free (inverse_v5).
    per_pixel_error: bool = False
    sigma_floor: float = 5.0
    sigma_rel: float = 0.0
    # radius (km) of the window over which |v_obs| is maximized before the
    # relative term (the model puts a 1 km outlet channel a cell or two off,
    # and on a coarse level smears it over the coarse cell: the quiet
    # neighbours are then scored against the outlet's speed, not their own)
    sigma_rel_km: float = 0.0

    def build(self, ctx: ObservationBuildContext) -> VelocityObservation:
        cfg = ctx.config
        gd = ctx.gridded_data
        sigma, noise_model, sigma_pixel = self.sigma, None, None
        if self.per_pixel_error:
            if "vx_err" not in gd or "vy_err" not in gd:
                raise ValueError("VelocitySpec(per_pixel_error=True) needs vx_err / vy_err "
                                 f"in {cfg.gridded_filename}")
            speed = torch.tensor((gd.vx.values ** 2 + gd.vy.values ** 2) ** 0.5,
                                 dtype=torch.float32, device="cuda").nan_to_num()
            if self.sigma_rel_km:
                speed = _local_max(speed, int(round(self.sigma_rel_km * 1e3 / float(ctx.gridded_data.x[1] - ctx.gridded_data.x[0]))))
            sigma_pixel = tuple(
                torch.maximum(torch.tensor(gd[e].values, dtype=torch.float32, device="cuda").nan_to_num(),
                              torch.clamp(self.sigma_rel * speed, min=self.sigma_floor))
                for e in ("vx_err", "vy_err"))
        if self.noise is not None:
            hp = dataclasses.replace(self.noise, sigma=1.0) if self.per_pixel_error else self.noise
            noise_model = _require_priors(ctx, "VelocitySpec").noise_model("vel", hp)
            sigma = self.noise.sigma
        domain_mask = ctx.domain.domain_mask
        time = _resolve_time(self.time, gd.vx, fallback=cfg.t_end,
                             what="velocity mosaic (vx)")
        u_obs = torch.tensor(gd.vx.values, dtype=torch.float32, device="cuda") \
            .nan_to_num().masked_fill(~domain_mask, 0.0)
        v_obs = torch.tensor(gd.vy.values, dtype=torch.float32, device="cuda") \
            .nan_to_num().masked_fill(~domain_mask, 0.0)
        v_mask = torch.tensor(gd.vmask.values, dtype=torch.float32, device="cuda") \
            .nan_to_num().masked_fill(~domain_mask, 0.0)
        flow_coord = None
        if self.alpha_surge_toe is not None:
            flow_coord = hypsometric_position(ctx.domain.rgi_label, ctx.domain.dem)
        if self.surge_max_excess is not None and not (self.surge_biased and self.surge_profile):
            raise ValueError("VelocitySpec(surge_max_excess=...) needs surge_biased=True and "
                             "surge_profile=True")
        obs = VelocityObservation(
            u_obs=u_obs, v_obs=v_obs, v_mask=v_mask, time=time,
            sigma=sigma, nu=self.nu, surge_biased=self.surge_biased,
            weight=self.weight, outlier_threshold=self.outlier_threshold,
            alpha_surge=self.alpha_surge, alpha_nonsurge=self.alpha_nonsurge,
            mask_unobserved=self.mask_unobserved,
            noise=self.noise, noise_model=noise_model, sigma_pixel=sigma_pixel,
            alpha_surge_toe=self.alpha_surge_toe, flow_coord=flow_coord,
            surge_profile=self.surge_profile)
        if self.surge_max_excess is not None:
            obs.eta_floor, _ = obs.factor_floor(
                ctx.domain.rgi_label, int(ctx.domain.surge_type.shape[0]),
                self.surge_max_excess, self.surge_excess_quantile)
        return obs


@dataclass(frozen=True)
class LogSpeedSpec:
    """Second velocity likelihood on log speed (see LogSpeedObservation); meant
    to sit NEXT TO a VelocitySpec, which keeps the direction and the fast ice.
    Reads the same mosaic (vx, vy, vmask; vx_err / vy_err with
    per_pixel_error)."""
    weight: LossWeight = 1.0
    sigma: float = 0.1              # log-space std (relative error); see noise
    nu: float = 1.0                 # pseudo-Huber threshold on the (whitened) residual
    eps: float = 1.0                # m/yr: below it the misfit turns absolute
    time: Optional[float] = None
    # True: v_mask == 0 pixels (no retrieved motion) carry no misfit. False:
    # they are observations of zero speed, i.e. of U_obs = eps.
    mask_unobserved: bool = True
    # the mosaic's component errors propagated to log speed, max(sigma, err_log)
    per_pixel_error: bool = False
    # Correlated error model: noise.sigma multiplies the per-pixel log std (the
    # Matérn member has unit sigma); whitened misfit, weight must be 1.
    noise: Optional[MaternNoise] = None

    def build(self, ctx: ObservationBuildContext) -> LogSpeedObservation:
        cfg = ctx.config
        gd = ctx.gridded_data
        domain_mask = ctx.domain.domain_mask
        t = lambda da: torch.tensor(da.values, dtype=torch.float32, device="cuda").nan_to_num()
        u_obs = t(gd.vx).masked_fill(~domain_mask, 0.0)
        v_obs = t(gd.vy).masked_fill(~domain_mask, 0.0)
        valid = (t(gd.vmask) if self.mask_unobserved else torch.ones_like(u_obs)) \
            .masked_fill(~domain_mask, 0.0)
        err_log = None
        if self.per_pixel_error:
            if "vx_err" not in gd or "vy_err" not in gd:
                raise ValueError("LogSpeedSpec(per_pixel_error=True) needs vx_err / vy_err "
                                 f"in {cfg.gridded_filename}")
            err_log = torch.hypot(u_obs * t(gd.vx_err), v_obs * t(gd.vy_err)) \
                / (u_obs ** 2 + v_obs ** 2 + self.eps ** 2)
        noise_model = None
        if self.noise is not None:
            noise_model = _require_priors(ctx, "LogSpeedSpec").noise_model(
                "logvel", dataclasses.replace(self.noise, sigma=1.0))
        time = _resolve_time(self.time, gd.vx, fallback=cfg.t_end,
                             what="velocity mosaic (vx)")
        return LogSpeedObservation(
            u_obs=u_obs, v_obs=v_obs, valid=valid, time=time, sigma=self.sigma,
            nu=self.nu, eps=self.eps, weight=self.weight, noise=self.noise,
            noise_model=noise_model, err_log=err_log)


@dataclass(frozen=True)
class ExtentSpec:
    weight: LossWeight = 2e-4
    s_H: float = 10.0
    smb_dt: Optional[float] = None  # None -> config.dt (the historical factor)
    time: Optional[float] = None
    two_sided: bool = False         # False: penalize missing ice only
    # Profiled GP nuisance on the extent logit (see LogitNuisance): sigma in
    # logit units (a margin misplacement δ is ε ≈ δ·|∇H|/s_H), l the
    # along-margin coherence of the extent error; nugget must be 0.
    logit_error: Optional[MaternNoise] = None
    nuisance_inner_steps: int = 2
    # Amplitude bound on the logit-error field (logits): ε = eps_max·tanh(u/
    # eps_max). Below the bound the Gaussian model is unchanged; full class
    # flips become unreachable, so a coherent missing tongue keeps a Brier
    # floor instead of being explained away (the Gaussian cost is linear in
    # area, like the Brier's, so WITHOUT the bound every coherent miss larger
    # than l is absorbed or fought as one block, area-independently). Read as
    # the largest credible outline misplacement: eps_max ≈ 3·δ_max/W_t with
    # W_t the margin transition width (distance for H to reach ~3·s_H).
    # None = unbounded (the historical model).
    eps_max: Optional[float] = None
    # Per-pixel class-probability noise std (the white component of the error
    # model). Setting it replaces the legacy weight·dx²/s_B² scale with
    # 4^L/(2σ_p²) and pins weight == 1 by contract (GlacierProblem raises);
    # the legacy weight corresponds to σ_p = s_B/√(2·weight·dx²).
    sigma_p: Optional[float] = None

    def build(self, ctx: ObservationBuildContext) -> ExtentObservation:
        cfg = ctx.config
        time = _resolve_time(self.time, ctx.gridded_data.rgi_mask,
                             fallback=cfg.t_end, what="RGI extent (rgi_mask)")
        smb_dt = cfg.dt if self.smb_dt is None else self.smb_dt
        if self.sigma_p is not None and not self.sigma_p > 0.0:
            raise ValueError(f"ExtentSpec.sigma_p must be > 0, got {self.sigma_p}")
        nuis = (LogitNuisance(self.logit_error, self.nuisance_inner_steps,
                              eps_max=self.eps_max)
                if self.logit_error is not None else None)
        return ExtentObservation(time=time, s_H=self.s_H, smb_dt=smb_dt,
                                 weight=self.weight, two_sided=self.two_sided,
                                 logit_nuisance=nuis, sigma_p=self.sigma_p)


@dataclass(frozen=True)
class BedSpec:
    weight: LossWeight = 2e-5
    sigma: float = 10.0
    sigma_dem: float = 10.0   # off-ice anchor noise (historically sigma_s)
    nu: float = 1.0

    def build(self, ctx: ObservationBuildContext) -> BedObservation:
        gd = ctx.gridded_data
        fl = ctx.flightlines_df
        if len(fl) == 0:
            # No radar picks: an empty (0, 3) tensor keeps the off-ice DEM
            # anchor alive and skips the pick term (BedObservation.loss).
            flightlines = torch.zeros((0, 3), dtype=torch.float32, device="cuda")
        else:
            flightlines = torch.tensor(
                fl[["x", "y", "bed"]].values, dtype=torch.float32, device="cuda")
        xmin, xmax = gd.x.min().item(), gd.x.max().item()
        ymin, ymax = gd.y.min().item(), gd.y.max().item()
        col_normed = 2.0 * ((flightlines[:, 0] - xmin) / (xmax - xmin)) - 1
        row_normed = -(2.0 * ((flightlines[:, 1] - ymin) / (ymax - ymin)) - 1)
        bed_normed_coords = torch.stack([col_normed, row_normed], dim=-1)
        return BedObservation(
            bed_obs=flightlines[:, 2], bed_normed_coords=bed_normed_coords,
            dem_anchor=ctx.domain.dem, sigma=self.sigma,
            sigma_dem=self.sigma_dem, nu=self.nu, weight=self.weight,
            ny=ctx.ny, nx=ctx.nx)


@dataclass(frozen=True)
class SnowlineSpec:
    weight: LossWeight = 2e-4
    s_smb: float = 0.2
    time: Optional[float] = None
    two_sided: bool = False         # False: penalize missing snow only
    # Profiled GP nuisance on the SMB logit (coherent ELA-displacement error);
    # sigma in logit units (ELA shift ΔELA·|∂smb/∂z|/s_smb); nugget must be 0.
    logit_error: Optional[MaternNoise] = None
    nuisance_inner_steps: int = 2
    # Amplitude bound on the logit-error field (see ExtentSpec.eps_max): the
    # largest credible coherent ELA misplacement in logits; None = unbounded.
    eps_max: Optional[float] = None
    # Per-pixel snow-fraction noise std; same contract as ExtentSpec.sigma_p
    # (legacy weight ↔ σ_p = 0.25/√(2·weight·dx²)).
    sigma_p: Optional[float] = None
    # Composite over a window of seasons: (first year, last year) inclusive,
    # or "file" for the product's time_start..time_end. The model probability
    # is the mean over those years of sigmoid(SMB / s_smb), each year taken
    # from the step ending at year + 1 (the step (y, y+1] carries year y's
    # forcing; the schedule must resolve those years). None: the single
    # nominal epoch (`time`), the historical behaviour.
    window: Optional[object] = None
    # "brier" (the historical probability score) or "hinge": a squared hinge
    # on the SMB sign, zero loss and zero gradient once a cell is right by
    # `margin` (m/yr), quadratic in the violation over s_smb^2 (s_smb is then
    # the per-cell per-season SMB error std), pseudo-Huber beyond `huber`
    # (m/yr of violation; None = pure quadratic). With a window and a file
    # carrying per-year `snow_label` each season is scored against its own
    # label. sigma_p and logit_error do not apply (logit_error raises). See
    # SnowlineObservation.
    loss: str = "brier"
    margin: float = 0.0
    huber: Optional[float] = None
    # How the window's seasons pair with the label (loss="hinge" only).
    # The product is the END-OF-SUMMER SNOWLINE, i.e. the ice-firn interface,
    # which survives several melt seasons and so low-pass filters the model's
    # per-season ELA. "per_season" scores each season against its own label,
    # which asks the model to reproduce a filtered observable at full
    # bandwidth. "mean_prob" averages the model as a PROBABILITY over the
    # window and hinges on the residual against the composite
    # `snow_fraction`, which is the pairing the product justifies and which
    # keeps the saturation the hinge was adopted for (needs sigma_p as the
    # scale; `margin_prob` is the dimensionless tolerance). "mean_smb"
    # averages the SMB instead -- the literal "average the ELA" reading, but
    # it is not satisfiable at the truth and flattens the SMB gradient across
    # the transition band; see SnowlineObservation._hinge_loss. Per-year
    # labels are loaded only for "per_season".
    hinge_window: str = "per_season"
    margin_prob: float = 0.05
    # "mean_prob" only: width of the smooth indicator, a numerical smoothing
    # of 1[b > 0] and NOT an error std. None = s_smb, which is far too wide
    # and manufactures an interior residual the term then chases; ~0.02 m/yr
    # reproduces the hard indicator. See SnowlineObservation.
    prob_scale: Optional[float] = None

    def build(self, ctx: ObservationBuildContext) -> Optional[SnowlineObservation]:
        sd = ctx.snowline_data
        if sd is None:
            return None

        expected = (ctx.ny, ctx.nx)
        if sd.snow_fraction.shape != expected:
            raise ValueError(
                f"snowline grid {tuple(sd.snow_fraction.shape)} does not match "
                f"the cropped model grid {expected}; rebuild "
                f"{ctx.config.snowline_filename} on the DEM grid."
            )

        cfg = ctx.config
        time = _resolve_time(self.time, sd.snow_fraction, fallback=cfg.t_end,
                             what="snowline composite (snow_fraction)")
        domain_mask = ctx.domain.domain_mask
        snow_label = torch.tensor(
            sd.snow_fraction.values, dtype=torch.float32, device="cuda"
        ).nan_to_num().clamp_(0.0, 1.0)
        glacier_fraction = torch.tensor(
            sd.glacier_fraction.values, dtype=torch.float32, device="cuda"
        ).nan_to_num()
        snow_mask = ((glacier_fraction > 0.0) & domain_mask).to(torch.float32)
        snow_label = snow_label.masked_fill(snow_mask == 0.0, 0.0)
        times = None
        if self.window is not None:
            if self.window == "file":
                _, t0, t1 = read_time_attrs(sd.snow_fraction, fallback=time,
                                            what="snowline composite (snow_fraction)")
            else:
                t0, t1 = self.window
            times = [float(y) + 1.0 for y in range(int(round(t0)), int(round(t1)) + 1)]
        labels = None
        if self.loss == "hinge" and self.hinge_window == "per_season" and times is not None \
                and "snow_label" in sd and "year" in sd.snow_label.dims:
            have = {int(y) for y in sd.year.values}
            years = [int(round(t - 1.0)) for t in times]
            missing = [y for y in years if y not in have]
            if missing:
                raise ValueError(f"snowline window years {missing} have no per-year "
                                 f"snow_label in {ctx.config.snowline_filename}")
            labels = [torch.tensor(sd.snow_label.sel(year=y).values, device="cuda")
                      .clamp(0, 100).to(torch.uint8).masked_fill(snow_mask == 0.0, 0)
                      for y in years]
        return SnowlineObservation(
            snow_label=snow_label, snow_mask=snow_mask, time=time, times=times,
            s_smb=self.s_smb, weight=self.weight, two_sided=self.two_sided,
            logit_nuisance=(LogitNuisance(self.logit_error,
                                          self.nuisance_inner_steps,
                                          eps_max=self.eps_max)
                            if self.logit_error is not None else None),
            sigma_p=self.sigma_p, loss=self.loss, margin=self.margin,
            huber=self.huber, labels=labels, hinge_window=self.hinge_window,
            margin_prob=self.margin_prob, prob_scale=self.prob_scale)


@dataclass(frozen=True)
class DhdtSpec:
    weight: LossWeight = 2e-5
    sigma_floor: float = 0.5
    # per-pixel std = max(sigma_floor, product error, sigma_rel * |dh/dt obs|)
    # (times noise.sigma): the relative part is the model's structural error
    # where the signal is large (outlet retreat timing, 1 km resolution),
    # so the floor can be lowered to the interior's firn-level uncertainty
    # without declaring the outlets known to a few cm/yr. 0 = off.
    sigma_rel: float = 0.0
    # radius (km) of the window over which |dh/dt obs| is maximized before
    # the relative term: the reference is the local feature's magnitude
    sigma_rel_km: float = 0.0
    nu: float = 1.0                 # pseudo-Huber threshold (NOT noise.nu)
    t0: Optional[float] = None    # override; None -> file attrs -> legacy mode
    t1: Optional[float] = None
    # Correlated error model: noise.sigma multiplies the per-pixel product
    # error (the Matérn member has unit sigma); whitened misfit, weight must be 1.
    noise: Optional[MaternNoise] = None
    # A second dh/dt product over another window (e.g. the MEaSUREs/ITS_LIVE
    # 1992-2023 record next to ATL15 2019-2026): `filename` names another
    # gridded_dhdt_*.nc under model_inputs (built by make_dhdt.py --name),
    # loaded here on the same crop; `name` keys its loss term, noise model
    # and residuals (must differ from "dhdt"). None -> config.dhdt_filename.
    filename: Optional[str] = None
    name: Optional[str] = None

    def build(self, ctx: ObservationBuildContext) -> Optional[DhdtObservation]:
        name = self.name or "dhdt"
        if self.filename is None:
            dd = ctx.dhdt_data
            filename = ctx.config.dhdt_filename
        else:
            from pathlib import Path
            from .problem import _crop_to_factor, _open_eager   # lazy: problem imports us
            filename = self.filename
            path = Path(ctx.config.base_dir) / "model_inputs" / filename
            if self.name is None:
                raise ValueError(f"DhdtSpec(filename={filename!r}) needs a distinct `name`")
            dd = (_crop_to_factor(_open_eager(path), 2 ** ctx.config.n_levels)
                  if path.exists() else None)
        if dd is None:
            return None
        noise_model = None
        if self.noise is not None:
            noise_model = _require_priors(ctx, "DhdtSpec").noise_model(
                name, dataclasses.replace(self.noise, sigma=1.0))

        expected = (ctx.ny, ctx.nx)
        if dd.dhdt.shape != expected:
            raise ValueError(
                f"dhdt grid {tuple(dd.dhdt.shape)} does not match the cropped "
                f"model grid {expected}; rebuild {filename} "
                f"on the DEM grid."
            )

        cfg = ctx.config
        attrs = getattr(dd.dhdt, "attrs", {})
        legacy = False
        if self.t0 is not None and self.t1 is not None:
            t0, t1 = float(self.t0), float(self.t1)
        elif "time_start" in attrs and "time_end" in attrs:
            t0, t1 = float(attrs["time_start"]), float(attrs["time_end"])
        else:
            # Legacy input file: no window recorded. Fall back to the
            # historical final-step rate so old model_inputs keep working.
            warnings.warn(
                f"dhdt product ({filename}): no time_start/time_end "
                f"attrs; falling back to the legacy final-step rate "
                f"(H(t_end) - H_prev)/dt. Rebuild with preprocessing/"
                f"make_dhdt.py to compare over the true observation window."
            )
            t0, t1 = cfg.t_end - cfg.dt, cfg.t_end
            legacy = True
        if t1 <= t0:
            raise ValueError(f"dhdt window must have t1 > t0, got [{t0}, {t1}]")

        domain_mask = ctx.domain.domain_mask
        dhdt_raw = torch.tensor(dd.dhdt.values, dtype=torch.float32,
                                device="cuda")
        dhdt_err_raw = torch.tensor(dd.dhdt_err.values, dtype=torch.float32,
                                    device="cuda")
        valid = torch.isfinite(dhdt_raw) & torch.isfinite(dhdt_err_raw)
        dhdt_mask = (valid & domain_mask).to(torch.float32)
        dhdt = dhdt_raw.nan_to_num().masked_fill(dhdt_mask == 0.0, 0.0)
        dhdt_err = dhdt_err_raw.nan_to_num().masked_fill(dhdt_mask == 0.0, 0.0)
        return DhdtObservation(
            dhdt=dhdt, dhdt_err=dhdt_err, dhdt_mask=dhdt_mask, t0=t0, t1=t1,
            sigma_floor=self.sigma_floor, nu=self.nu, weight=self.weight,
            legacy_final_step=legacy,
            noise=self.noise, noise_model=noise_model, name=name,
            sigma_rel=self.sigma_rel,
            sigma_rel_radius=int(round(self.sigma_rel_km * 1e3 / float(ctx.gridded_data.x[1] - ctx.gridded_data.x[0]))) if self.sigma_rel_km else 0)


@dataclass(frozen=True)
class SurgeVelocityDhdtSpec:
    """Velocity and dh/dt under a shared per-glacier flux factor
    (`SurgeVelocityDhdtObservation`). Use INSTEAD of separate `VelocitySpec`
    and `DhdtSpec` entries — it wraps one of each:

        SurgeVelocityDhdtSpec(
            velocity=VelocitySpec(noise=MaternNoise(...), nu=3, mask_unobserved=True),
            dhdt=DhdtSpec(noise=MaternNoise(...)),
            alpha_head=1.0, alpha_toe=1.0)

    Surge-type glaciers (RGI surge_type == 3) get (phi_head, phi_toe) in
    (0, 1], priors Beta(alpha_head, 1) / Beta(alpha_toe, 1) profiled in
    ln phi (alpha nats per e-fold); every other glacier the plain
    likelihoods. The wrapped specs supply the data, masks and error models;
    their own surge settings (`surge_biased`, `alpha_surge*`,
    `surge_profile`) are not used, and an `alpha_nonsurge` under
    `surge_biased` is refused rather than silently dropped. `ice_min` (m;
    None = 2 * thklim) is the thickness below which a cell's dh/dt is not
    treated as flux-controlled. `n_bands`: equal-area along-flow bands the
    model's flux divergence is averaged over per glacier (None = pixelwise).
    `max_excess` (m/yr; None = off): absolute cap on the speed-up a factor
    may imply — both factors are bounded below by U / (U + max_excess), U
    the glacier's `excess_quantile` of observed speed
    (`loss.surge_factor_floor`), so a glacier already observed at km/yr
    keeps its velocity constraint while a slow one is unaffected. Without a dh/dt product the term degrades
    to the wrapped velocity observation alone (with a warning). The loss
    term, residual fields and log line are keyed "surge"; "vel" and "dhdt"
    stay reachable through `GlacierProblem.get_observation`.
    """
    velocity: VelocitySpec
    dhdt: DhdtSpec
    alpha_head: float = 1.0
    alpha_toe: float = 1.0
    ice_min: Optional[float] = None
    n_bands: Optional[int] = 20
    max_excess: Optional[float] = None
    excess_quantile: float = 0.99
    weight: LossWeight = 1.0

    def build(self, ctx: ObservationBuildContext):
        if self.velocity.noise is None or self.dhdt.noise is None:
            raise ValueError("SurgeVelocityDhdtSpec: velocity and dhdt both need noise=MaternNoise(...)")
        if self.velocity.surge_biased and self.velocity.alpha_nonsurge is not None:
            raise ValueError("SurgeVelocityDhdtSpec: velocity.alpha_nonsurge is not supported "
                             "(non-surge glaciers get the plain likelihood); set it to None")
        if (self.dhdt.name or "dhdt") != "dhdt":
            raise ValueError("SurgeVelocityDhdtSpec wraps the primary dh/dt product (name 'dhdt')")
        vel = self.velocity.build(ctx)
        dh = self.dhdt.build(ctx)
        if dh is None:
            warnings.warn("SurgeVelocityDhdtSpec: no dh/dt product in this domain; "
                          "falling back to the wrapped velocity observation alone")
            return vel
        validate_noise_weights([vel, dh])
        ice_min = 2.0 * float(ctx.config.thklim) if self.ice_min is None else float(self.ice_min)
        eta_floor = None
        if self.max_excess is not None:
            eta_floor, _ = vel.factor_floor(
                ctx.domain.rgi_label, int(ctx.domain.surge_type.shape[0]),
                self.max_excess, self.excess_quantile)
        return SurgeVelocityDhdtObservation(
            vel=vel, dhdt=dh,
            zeta=hypsometric_position(ctx.domain.rgi_label, ctx.domain.dem),
            alpha_head=self.alpha_head, alpha_toe=self.alpha_toe,
            ice_min=ice_min, weight=self.weight, n_bands=self.n_bands,
            eta_floor=eta_floor)


@dataclass(frozen=True)
class DivideFluxSpec:
    """Opt-in cross-basin flux penalty (see DivideFluxObservation).

    `u_conf` and `buffer_px` shape the divide mask (validate with the
    `divide_mask` field in the observations PVD dump before trusting a run);
    `z_min` optionally restricts the penalty to divides above an elevation,
    for domains where slow quiescent trunks would otherwise keep confluence
    pixels in the mask. `q0`/`q_scale` are in m^2/yr of per-unit-width flux
    (H * speed): the default allowance corresponds to e.g. 300 m of ice
    moving ~15 m/yr.
    """
    weight: LossWeight = 1e-5
    u_conf: float = 30.0            # obs speed (m/yr) marking a confluence
    buffer_px: int = 1
    q0: float = 5e3                 # flux allowance (m^2/yr)
    q_scale: float = 1e4            # residual normalization (m^2/yr)
    z_min: Optional[float] = None   # keep only divides above this elevation
    time: Optional[float] = None    # evaluation epoch; None -> t_end

    def build(self, ctx: ObservationBuildContext) -> Optional["DivideFluxObservation"]:
        cfg = ctx.config
        gd = ctx.gridded_data
        u_obs = torch.tensor(gd.vx.values, dtype=torch.float32,
                             device="cuda").nan_to_num()
        v_obs = torch.tensor(gd.vy.values, dtype=torch.float32,
                             device="cuda").nan_to_num()
        v_mask = torch.tensor(gd.vmask.values, dtype=torch.float32,
                              device="cuda").nan_to_num()
        divide_mask = build_divide_mask(
            ctx.domain.rgi_label, ctx.domain.domain_mask, u_obs, v_obs,
            v_mask, u_conf=self.u_conf, buffer_px=self.buffer_px)
        if self.z_min is not None:
            divide_mask = divide_mask * (ctx.domain.dem > self.z_min)
        if divide_mask.sum() == 0:
            warnings.warn("DivideFluxSpec: divide mask is empty (no "
                          "inter-glacier boundaries survived the filters); "
                          "dropping the term.")
            return None
        time = float(self.time) if self.time is not None else float(cfg.t_end)
        return DivideFluxObservation(
            divide_mask=divide_mask, time=time, q0=self.q0,
            q_scale=self.q_scale, weight=self.weight)


@dataclass(frozen=True)
class BedSlopeSpec:
    """Opt-in flow-aligned bed-slope penalty (see BedSlopeObservation).

    Scaling: `s_scale` sets the m/yr of u.grad(B) that costs O(1) per cell
    (before `weight`); the default corresponds to e.g. 100 m/yr of sliding
    across a 10% bed slope. `s0` is a free allowance below which nothing is
    penalized; `p` is the exponent (p = 2 quadratic, p = 1 an L1-like penalty
    smoothed by `eps`). `velocity` picks base/surface/average model velocity.
    """
    weight: LossWeight = 1e-5
    p: float = 2.0
    s0: float = 0.0                 # deadband on |u.grad(B)| (m/yr)
    s_scale: float = 10.0           # normalization of the excess (m/yr)
    eps: float = 1e-3               # |.| smoothing near zero (m/yr)
    velocity: str = "base"          # "base" | "surface" | "average"
    time: Optional[float] = None    # evaluation epoch; None -> t_end

    def build(self, ctx: ObservationBuildContext) -> "BedSlopeObservation":
        cfg = ctx.config
        gd = ctx.gridded_data
        # Map raster index axes onto geographic +x/+y so the dot product uses
        # the same velocity convention the vx/vy misfit does (north-up files
        # have descending y, hence row_sign = -1).
        col_sign = 1.0 if float(gd.x.values[1] - gd.x.values[0]) > 0 else -1.0
        row_sign = 1.0 if float(gd.y.values[1] - gd.y.values[0]) > 0 else -1.0
        time = float(self.time) if self.time is not None else float(cfg.t_end)
        return BedSlopeObservation(
            time=time, p=self.p, s0=self.s0, s_scale=self.s_scale,
            eps=self.eps, velocity=self.velocity, col_sign=col_sign,
            row_sign=row_sign, weight=self.weight)


def default_observation_specs(config=None) -> tuple:
    """The standard six products with library-default hyperparameters.

    When given a config that still carries the legacy global fields
    (sigma_s, lambda_s, ...), those seed the defaults so pre-migration domain
    configs behave identically; on a migrated config the plain defaults apply.
    """
    g = (lambda name, default: getattr(config, name, default)) if config \
        else (lambda name, default: default)
    # Under bed conditioning the bed data lives in the prior map itself, so
    # the soft likelihood must carry weight 0 (double counting otherwise).
    # The observation object is kept: its diagnostics feed the PVD dump.
    bed_conditioned = bool(getattr(getattr(config, "bed_conditioning", None),
                                   "enabled", False))
    return (
        SurfaceSpec(weight=g("lambda_s", 2e-5), sigma=g("sigma_s", 10.0),
                    nu=g("nu_s", 1.0)),
        VelocitySpec(weight=g("lambda_u", 2e-5), sigma=g("sigma_u", 10.0),
                     nu=g("nu_u", 1.0),
                     surge_biased=g("surge_biased_likelihood", False)),
        ExtentSpec(weight=g("lambda_e", 2e-4), s_H=g("s_H", 10.0)),
        BedSpec(weight=0.0 if bed_conditioned else g("lambda_bed", 2e-5),
                sigma=g("sigma_bed", 10.0),
                sigma_dem=g("sigma_s", 10.0), nu=g("nu_bed", 1.0)),
        SnowlineSpec(weight=g("lambda_snow", 2e-4), s_smb=g("s_smb", 0.2)),
        DhdtSpec(weight=g("lambda_dhdt", 2e-5), sigma_floor=g("sigma_dhdt", 0.5),
                 nu=g("nu_dhdt", 1.0)),
    )
