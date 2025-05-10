import jax
import jax.numpy as jnp
from jax import random
from gstmm.vi.base import VariationalDistribution
from jax.scipy.special import gammaln, digamma  # trigamma via jax.scipy.special.polygamma(1, x)


def mvdigamma(t, d):
    """
    Multivariate digamma function.
    
    Computes the sum of digamma(t + (1-i)/2) for i in 1:d.
    """
    return jnp.sum(digamma(t + (1 - jnp.arange(1, d+1))/2))


def mvtrigamma(t, d):
    """
    Multivariate trigamma function.
    
    Computes the sum of trigamma(t + (1-i)/2) for i in 1:d.
    """
    return jnp.sum(jax.scipy.special.polygamma(1, t + (1 - jnp.arange(1, d+1))/2))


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
          rule (Eqs. (14a)–(14d) in the manuscript) and returns the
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
    def compute_update_targets(self,
                           f_fn, f_grad_fn, f_hess_fn,
                           N, batch_z, batch_Lambda):

        S = batch_z.shape[0]               # minibatch size
        d = self.dim
        scale = N / S

        # ------------------------------------------------------------------
        # 1. evaluate model pieces
        f_vals   = jax.vmap(f_fn)(batch_z)              # (S,)
        grad_f   = jax.vmap(f_grad_fn)(batch_z)         # (S,d)
        hess_f   = jax.vmap(f_hess_fn)(batch_z)         # (S,d,d)

        # ------------------------------------------------------------------
        # 2. likelihood gradients (vectorised MC)
        g_mu_data      = scale * jnp.mean(grad_f, axis=0)
        S_mats         = jax.vmap(jnp.linalg.inv)(batch_Lambda)
        trSH           = jnp.einsum('sii->s', jnp.einsum('sij,sjk->sik', S_mats, hess_f))
        g_kappa_data   = scale * (-0.5 / self.kappa ** 2) * jnp.mean(trSH)
        Psi_inv        = jnp.linalg.inv(self.Psi)
        score_Psi      = 0.5 * (Psi_inv @ batch_Lambda @ Psi_inv) - 0.5 * self.nu * Psi_inv
        score_Psi      = score_Psi.reshape(S, d, d)
        g_Psi_data     = scale * jnp.mean(f_vals[:, None, None] * score_Psi, axis=0)
        g_Psi_data     = 0.5 * (g_Psi_data + g_Psi_data.T)
        logdet_L       = jnp.linalg.slogdet(batch_Lambda)[1]
        digamma_sum    = jnp.sum(digamma((self.nu + 1 - jnp.arange(1, d + 1)) / 2))
        score_nu       = 0.5 * (logdet_L
                                - d * jnp.log(2.)
                                - jnp.linalg.slogdet(self.Psi)[1]
                                - digamma_sum)
        g_nu_data      = scale * jnp.mean(f_vals * score_nu)

        # ------------------------------------------------------------------
        # 3. add **prior** terms (Eqs. 29a–29d)
        g_mu  = g_mu_data  - self.nu * self.Psi @ self.mu
        g_kappa = (g_kappa_data
                - 0.5 * d * (self.kappa - 1.) / self.kappa)
        g_Psi = (g_Psi_data
                + 0.5 * self.nu * (jnp.linalg.inv(self.Psi)
                                    - jnp.outer(self.mu, self.mu)))
        trigamma_d = mvtrigamma(self.nu / 2., d)
        g_nu = (g_nu_data
                + 0.5 * d
                - 0.5 * self.mu @ (self.Psi @ self.mu)
                - 0.25 * (self.nu - d - 1.) * trigamma_d)

        # ------------------------------------------------------------------
        # 4. θ‑space, horizontal projection
        gθ1, gθ2, gθ3, gθ4 = self.chain_rule_standard_to_expectation_parameters(
            g_mu, g_kappa, g_Psi, g_nu
        )
        gθ1, gθ2, gθ3, gθ4 = self.projection_on_horizontal_space(
            gθ1, gθ2, gθ3, gθ4
        )

        return dict(target_theta1=gθ1,
                    target_theta2=gθ2,
                    target_theta3=gθ3,
                    target_theta4=gθ4)
    
    def projection_on_horizontal_space(
        self,
        g_theta1: jnp.ndarray,
        g_theta2: jnp.ndarray,
        g_theta3: float,
        g_theta4: float,
        *,
        eps: float = 1e-12,
    ):
        """
        Orthogonally project the natural gradient (gθ₁ … gθ₄) onto the
        horizontal sub‑space.  All inner products are accumulated in
        float64 to avoid float32 round‑off.
        """
        # λ‑coordinates at the current point
        lam1, lam2, lam3, _ = self.standard_to_natural_parameters(
            self.mu, self.Psi, self.kappa, self.nu
        )

        # promote to f64 just for the scalar contractions
        lam1_f64 = lam1.astype(jnp.float64)
        lam2_f64 = lam2.astype(jnp.float64)
        lam3_f64 = jnp.asarray(lam3, dtype=jnp.float64)

        g1_f64   = g_theta1.astype(jnp.float64)
        g2_f64   = g_theta2.astype(jnp.float64)
        g3_f64   = jnp.asarray(g_theta3, dtype=jnp.float64)

        num = (
            jnp.dot(g1_f64,  lam1_f64)
            - jnp.sum(g2_f64 * lam2_f64)
            + g3_f64 * lam3_f64
        )
        den = (
            jnp.dot(lam1_f64, lam1_f64)
            + jnp.sum(lam2_f64 * lam2_f64)
            + lam3_f64 ** 2
            + eps
        )
        c = num / den                      # float64 scalar

        # back to original dtype
        c = c.astype(g_theta1.dtype)

        g1_h = g_theta1 - c * lam1
        g2_h = g_theta2 + c * lam2         # sign because v₂ = −λ₂
        g3_h = g_theta3 - c * lam3
        g4_h = g_theta4                    # already horizontal

        # keep symmetry
        g2_h = 0.5 * (g2_h + g2_h.T)
        return g1_h, g2_h, g3_h, g4_h
    
    def chain_rule_standard_to_expectation_parameters(self, g_mu, g_kappa, g_Psi, g_nu):
        """Chain rule from standard parameters to expectation parameters.
        
        Maps gradients with respect to standard parameters (mu, kappa, Psi, nu)
        to gradients with respect to expectation parameters (theta1, theta2, theta3, theta4).
        
        Parameters
        ----------
        g_mu : gradient with respect to mu
        g_kappa : gradient with respect to kappa
        g_Psi : gradient with respect to Psi
        g_nu : gradient with respect to nu
        
        Returns
        -------
        Tuple of gradients (g_theta1, g_theta2, g_theta3, g_theta4)
        """
        d = self.dim
        mu, Psi, kappa, nu = self.mu, self.Psi, self.kappa, self.nu
        
        # Calculate multivariate trigamma function using our helper function
        trig_d = mvtrigamma(nu/2, d)
        
        # Compute gradients in expectation parameter space - following Julia implementation exactly
        # g3 = -(κ^2/d) * ∇κ
        g_theta3 = -(kappa**2 / d) * g_kappa
        
        # g1 = (Ψ \ ∇μ) / ν  -  2g3*μ
        # Using solve instead of inverse for numerical stability
        g_theta1 = jnp.linalg.solve(Psi, g_mu) / nu - 2 * g_theta3 * mu
        
        # denom = d - 0.5*ν*trigamma_d(ν/2, d)
        denom = d - 0.5 * nu * trig_d
        
        # g4 = (tr(Ψ*∇Ψ) - ν*∇ν) / denom
        g_theta4 = (jnp.trace(Psi @ g_Psi) - nu * g_nu) / denom
        
        # G2 = (∇Ψ - ν*g1*μ' - ν*g3*μ*μ' - g4*inv(Ψ)) / ν
        Psi_inv = jnp.linalg.inv(Psi)  # Calculate inverse once
        g_theta2 = (g_Psi - nu * jnp.outer(g_theta1, mu) - nu * g_theta3 * jnp.outer(mu, mu) - g_theta4 * Psi_inv) / nu
        
        # G2 = 0.5*(G2 + G2')  # Symmetrize
        g_theta2 = 0.5 * (g_theta2 + g_theta2.T)
        
        return g_theta1, g_theta2, g_theta3, g_theta4

    def natural_to_standard_parameters(self, theta1, theta2, theta3, theta4):
        """Map natural parameters to standard parameters.
        
        Parameters
        ----------
        theta1 : array-like
            First natural parameter
        theta2 : array-like
            Second natural parameter (matrix)
        theta3 : float
            Third natural parameter (scalar)
        theta4 : float
            Fourth natural parameter (scalar)
            
        Returns
        -------
        Tuple of (mu, Psi, kappa, nu) standard parameters
        """
        # Following the Julia implementation:
        # (-(1/2) * η1/η3, cholinv(-2*η2 + (1/2)*η1*η1'/(η3)), -2*η3, length(η1) + 2*η4)
        d = theta1.shape[0]  # dimensionality
        
        # Calculate mu
        mu = -(1/2) * theta1 / theta3
        
        # Calculate Psi
        kronecker_term = jnp.outer(theta1, theta1) / (2 * theta3)
        Psi = jnp.linalg.inv(-2 * theta2 + kronecker_term)
        
        # Calculate kappa and nu
        kappa = -2 * theta3
        nu = d + 2 * theta4
        
        return mu, Psi, kappa, nu
    
    def standard_to_natural_parameters(self, mu, Psi, kappa, nu):
        """Map standard parameters to natural parameters.
        
        Parameters
        ----------
        mu : array-like
            Mean vector
        Psi : array-like
            Scale matrix
        kappa : float
            Precision scaling
        nu : float
            Degrees of freedom
            
        Returns
        -------
        Tuple of (theta1, theta2, theta3, theta4) natural parameters
        """
        # Following the Julia implementation:
        # (λ*μ, (-1/2)*(cholinv(S) + λ*μ*μ'), -λ/2, (ν-length(μ))/2)
        d = mu.shape[0]  # dimensionality
        
        # Calculate theta1
        theta1 = kappa * mu
        
        # Calculate theta2
        Psi_inv = jnp.linalg.inv(Psi)
        outer_term = kappa * jnp.outer(mu, mu)
        theta2 = (-1/2) * (Psi_inv + outer_term)
        
        # Calculate theta3 and theta4
        theta3 = -kappa / 2
        theta4 = (nu - d) / 2
        
        return theta1, theta2, theta3, theta4

    def natural_gradient_update(self, avg_targets, beta):
        """Exponential‑family EMA step in expectation space then map back.
        avg_targets keys must match compute_update_targets()."""
        
        # Get natural parameters from standard parameters
        lambda1, lambda2, lambda3, lambda4 = self.standard_to_natural_parameters(self.mu, self.Psi, self.kappa, self.nu)

        # Update natural parameters
        lambda1 += beta * avg_targets['target_theta1']
        lambda2 += beta * avg_targets['target_theta2']
        lambda3 += beta * avg_targets['target_theta3']
        lambda4 += beta * avg_targets['target_theta4']

        # Map back to standard parameters
        mu, Psi, kappa, nu = self.natural_to_standard_parameters(lambda1, lambda2, lambda3, lambda4)
        
        new_params = {
            'mu': mu,
            'Psi': Psi,
            'kappa': kappa,
            'nu': nu
        }
        self.set_params(new_params)

    def compute_expectation_parameters(self, mu=None, Psi=None, kappa=None, nu=None):
        """Compute expectation parameters from standard parameters.
        
        Parameters
        ----------
        mu : array-like, optional
            Mean parameter. If None, uses self.mu.
        Psi : array-like, optional
            Scale matrix. If None, uses self.Psi.
        kappa : float, optional
            Precision scaling. If None, uses self.kappa.
        nu : float, optional
            Degrees of freedom. If None, uses self.nu.
            
        Returns
        -------
        Tuple of (theta1, theta2, theta3, theta4) expectation parameters.
        """
        d = self.dim
        mu = self.mu if mu is None else mu
        Psi = self.Psi if Psi is None else Psi
        kappa = self.kappa if kappa is None else kappa
        nu = self.nu if nu is None else nu
        
        # Compute expectation parameters
        theta1 = nu * Psi @ mu
        theta2 = nu * Psi
        theta3 = nu * mu @ Psi @ mu + d/kappa
        
        # Multivariate digamma for theta4
        mvdigamma_val = mvdigamma(nu/2, d)
        theta4 = jnp.linalg.slogdet(Psi)[1] + d * jnp.log(2) + mvdigamma_val
        
        return theta1, theta2, theta3, theta4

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
