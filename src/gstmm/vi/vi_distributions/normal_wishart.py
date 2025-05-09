import jax
import jax.numpy as jnp
from jax import random
from gstmm.vi.base import VariationalDistribution
from jax.scipy.special import gammaln, digamma  # trigamma via jax.scipy.special.polygamma(1, x)


class NormalWishartDistribution(VariationalDistribution):
    """Variational posterior
        q(μ, Λ)  where
            Λ  ~ Wishart_d(ν, Ψ)
            μ|Λ ~ N(μ, (κ Λ)^{-1}).

    Following the quotient–natural‑gradient (QNG) formulation in the draft paper:
        • Expectation parameters θ_1 … θ_4 are defined as Appendix A
        • Ordinary gradient wrt θ is already natural in the joint space →
          we implement `compute_update_targets` that maps stochastic
          data‑fit gradients (∇_μ  … ∇_ν) to θ‑space using the chain
          rule (Eqs. (14a)–(14d) in the manuscript) and returns the
          *horizontal* target values.
    """

    def __init__(self, dim: int, *, seed: int = 0,
                 kappa0: float = 1.0,
                 mu0: jnp.ndarray | None = None,
                 Psi0: jnp.ndarray | None = None,
                 nu0: float | None = None):
        self.dim = dim
        self.prng = random.PRNGKey(seed)

        # ---------- initialise standard parameters ----------
        self.kappa = kappa0
        self.mu = jnp.zeros((dim,)) if mu0 is None else mu0
        self.Psi = jnp.eye(dim) if Psi0 is None else Psi0  # scale (inverse‑wishart style)
        self.nu = dim + 2.0 if nu0 is None else nu0        # ensure ν>d+1

    def sample(self, key):
        key, subkey = random.split(key)
        # First draw Λ ~ Wishart(ν, Ψ)
        Lambda = _wishart(subkey, self.nu, self.Psi)
        
        key, subkey = random.split(key)
        # Then draw z ~ N(μ, (κΛ)^{-1})
        precision = self.kappa * Lambda
        cov = jnp.linalg.inv(precision)
        z = random.multivariate_normal(subkey, self.mu, cov)
        
        return z, Lambda
        
    def log_prob(self, samples):
        """Return log q(μ,Λ).  `samples` is tuple (mu, Lambda)."""
        mu, Lambda = samples
        d = self.dim
        # log Wishart density (up to constant)
        log_W = (
            0.5 * (self.nu - d - 1) * jnp.linalg.slogdet(Lambda)[1]
            - 0.5 * jnp.trace(self.Psi @ Lambda)
            - 0.5 * self.nu * _logdet_and_const(self.Psi, d)
        )
        # log Gaussian given Λ
        log_N = (
            -0.5 * d * jnp.log(2 * jnp.pi)
            + 0.5 * jnp.linalg.slogdet(self.kappa * Lambda)[1]
            - 0.5 * (mu - self.mu) @ (self.kappa * Lambda) @ (mu - self.mu)
        )
        return log_W + log_N

    def get_params(self):
        return dict(mu=self.mu, Psi=self.Psi, kappa=self.kappa, nu=self.nu)

    def set_params(self, params):
        self.mu = params['mu']
        self.Psi = params['Psi']
        self.kappa = params['kappa']
        self.nu = params['nu']

    # ------------------------------------------------------------------
    # QNG‑specific helpers ---------------------------------------------
    # ------------------------------------------------------------------
    def compute_update_targets(self, fn_grad, fn_hess, N, mu_sample, Lambda_sample,
                               *, stability_eps: float = 1e-6):
        """Given stochastic gradients wrt *latent* variables (from the model),
        construct the target expectation‑parameter values (θ*) that define the
        horizontal natural‑gradient direction.  This follows Algorithm 2 in the
        notes and Eqs. (16)–(19).

        Parameters
        ----------
        fn_grad  : gradient of −log p(x|z) at the sample (∂/∂z)
        fn_hess  : diag Hessian  (we only need its trace in NW)
        N        : full dataset size (for minibatch scaling)
        mu_sample, Lambda_sample : one MC draw from q.
        """
        d = self.dim
        # ----- 1. data fit contributions (place‑holders: user must supply) -----
        g_mu_data, g_kappa_data, g_Psi_data, g_nu_data = fn_grad  # TODO adjust unpacking
        # The caller (NaturalGradientVI) should produce g_mu_data … g_nu_data
        # already; here we only add *prior* terms per Eqs.(3a–3d).

        mu, Psi, kappa, nu = self.mu, self.Psi, self.kappa, self.nu

        # ----- 2. add prior terms ---------------------------------------------
        g_mu = g_mu_data - nu * Psi @ mu
        g_kappa = g_kappa_data - 0.5 * d * (kappa - 1) / kappa
        g_Psi = g_Psi_data + 0.5 * nu * (jnp.linalg.inv(Psi) - mu[:, None] @ mu[None, :])
        trigamma_d = jax.scipy.special.polygamma(1, nu/2.0)  # scalar for d=1; use multi‑var??
        g_nu = g_nu_data + 0.5 * d - 0.5 * mu @ (Psi @ mu) - 0.25 * (nu - d - 1) * trigamma_d

        # ----- 3. chain‑rule -> expect. params --------------------------------
        # θ3 first (Eq. 10a)
        g_theta3 = -(kappa ** 2) / d * g_kappa
        # θ1 (Eq. 10b)
        g_theta1 = (Psi.T @ g_mu) / nu - 2 * mu * g_theta3
        # θ4 (Eq. 10c)
        denom = d - 0.5 * nu * trigamma_d
        g_theta4 = (jnp.trace(Psi @ g_Psi) - nu * g_nu) / denom
        # θ2 (Eq. 10d)
        g_theta2 = (g_Psi - nu * jnp.outer(g_theta1, mu) - nu * g_theta3 * jnp.outer(mu, mu) - g_theta4 * jnp.linalg.inv(Psi)) / nu

        # Package as dict so NaturalGradientVI can tree‑map mean over samples.
        return {
            'target_theta1': g_theta1,  # actually gradient; NaturalGradientVI linearly interpolates
            'target_theta2': g_theta2,
            'target_theta3': g_theta3,
            'target_theta4': g_theta4,
        }

    def natural_gradient_update(self, avg_targets, beta):
        """Exponential‑family EMA step in expectation space then map back.
        avg_targets keys must match compute_update_targets()."""
        if avg_targets is None:
            return self.get_params()

        # Move θ ← θ + β * gθ   (monotone increase of ELBO)
        theta1 = self.kappa * self.mu           # placeholder mapping – need exact formula
        theta3 = -0.5 * self.kappa              # idem
        theta2 = -0.5 * (self.Psi + self.kappa * jnp.outer(self.mu, self.mu))
        theta4 = 0.5 * (self.nu - self.dim)

        theta1 += beta * avg_targets['target_theta1']
        theta2 += beta * avg_targets['target_theta2']
        theta3 += beta * avg_targets['target_theta3']
        theta4 += beta * avg_targets['target_theta4']

        # Back‑transform (Eq. 5 in notes) --------------------------------------
        self.kappa = -2.0 * theta3 + 1e-8
        self.mu = theta1 / (self.kappa + 1e-8)
        self.Psi = jnp.linalg.inv(-2.0 * theta2 - self.kappa * jnp.outer(self.mu, self.mu))
        self.nu = 2.0 * theta4 + self.dim + 1e-6

        return self.get_params()

# ---------------------------------------------------------------------
# Internal helper – Bartlett decomposition
# ---------------------------------------------------------------------
def _wishart(key, df: float, scale: jnp.ndarray):
    """
    Draw   X ~ Wishart(df, scale)   with  E[X] = df * scale.

    Parameters
    ----------
    key   : PRNGKey
    df    : ν           (must satisfy df > p - 1)
    scale : (p,p) PSD   (this *is not* inverted internally)

    Returns
    -------
    (p,p) positive‑definite matrix
    """
    # Using Bartlett decomposition for Wishart sampling
    dim = scale.shape[0]
    
    # Create a lower triangular matrix A
    A = jnp.zeros((dim, dim))
    
    # Fill diagonal with sqrt of chi-square samples
    key, subkey = random.split(key)
    dfs = df - jnp.arange(dim)
    diag_vals = jnp.sqrt(random.gamma(subkey, dfs/2, shape=(dim,)) * 2)
    
    # Fill lower triangular part with standard normal values
    key, subkey = random.split(key)
    tril_indices = jnp.tril_indices(dim, -1)
    num_tril_elements = tril_indices[0].shape[0]
    tril_vals = random.normal(subkey, shape=(num_tril_elements,))
    
    # Construct A
    A = A.at[jnp.diag_indices(dim)].set(diag_vals)
    A = A.at[tril_indices].set(tril_vals)
    
    # Take cholesky of scale matrix
    L = jnp.linalg.cholesky(scale)
    
    # Final transformation
    return L @ A @ A.T @ L.T


def _logdet_and_const(Psi, d):
    return jnp.linalg.slogdet(Psi)[1] + d * jnp.log(2)
