# Normal-Wishart Variational Family Implementation Plan

This document outlines a pragmatic "construction manual" for adding a Normal-Wishart (NW) variational family that follows the quotient-natural-gradient (QNG) approach. This will allow head-to-head comparisons with Lin et al.'s Student-t approach.

## 0. Bird's-eye view

```
src/
  gstmm/
    vi/
      ├─ base/                     ← already defines the abstract APIs
      ├─ models/                   ← BayesianLogisticRegression lives here
      │    └─ logistic.py
      ├─ vi_distributions/
      │    ├─ __init__.py
      │    ├─ student_t.py         ← Lin 2019 implementation
      │    └─ normal_wishart.py    ← **(you will add)**
      ├─ optim/                    ← **(new; house generic QNG utilities)**
      │    └─ quotient_ng.py
      └─ natgrad/
           └─ __init__.py          ← NaturalGradientVI (reuse)
```

## 1. Mathematical groundwork (before coding)

| What you need | Why |
|---------------|-----|
| Sufficient statistics for the minimal exponential family $q_\lambda(\mu,\Lambda)$ where $\mu \in \mathbb{R}^d$ and $\Lambda$ is a precision matrix. | Lets you express the ELBO in dual coordinates ($\theta$). |
| Expectation parameters $\theta = \nabla_\lambda A(\lambda)$ and the Fisher matrix $F(\lambda)$. | Needed because the ordinary gradient in $\theta$ is already natural. |
| Horizontal projection rule for NW. Concretely you need an explicit expression for $\text{Proj}_{\ker\pi^\perp}(g_\theta)$. For the NW family the kernel corresponds to the "redundant" factor that integrates out to the marginal Normal. | This is the only genuinely geometric part. In practice you'll compute a mask or a small linear solve to drop the fibre component. |
| Closed-form natural-gradient update (targets) for NW. They are the analogue of Eq. (19-21) in Lin (2019). In NW the updates collapse to Bayesian linear-regression lines. | This is what goes into `compute_update_targets()` for the new distribution. |

*(If you want a starting reference: Murphy's "Machine Learning: A Probabilistic Perspective", §4.3 and Appendix B, shows the conjugate algebra.)*

## 2. Class skeletons and file locations

### 2.1 src/gstmm/vi/vi_distributions/normal_wishart.py

```python
import jax
import jax.numpy as jnp
from gstmm.vi.base import VariationalDistribution

class NormalWishartDistribution(VariationalDistribution):
    """
    Variational posterior q(μ, Λ) where
      Λ ~ Wishart(V, ν)      (precision)
      μ | Λ ~ N(m, (κ Λ)^−1) (mean)
    Implements QNG updates as in Alg. 1 of the paper draft.
    """
    def __init__(self, dim, seed=0,
                 κ0=1.0, m0=None, V0=None, ν0=None):
        # Initialize parameters
        pass

    # === mandatory API ===
    def sample(self, n_samples=1, key=None):
        # Implementation details
        pass
        
    def log_prob(self, samples):
        # Implementation details
        pass
        
    def get_params(self):
        # Implementation details
        pass
        
    def set_params(self, params):
        # Implementation details
        pass

    # === QNG‑specific bits (mirrors student_t.py) ===
    def compute_update_targets(self, fn_grad, fn_hessian, N,
                               mu_sample, Lambda_sample):
        """
        Return {'target_m', 'target_kappa', 'target_V', 'target_nu'}
        derived by horizontal‑natural‑gradient theory.
        """
        # Implementation details
        pass

    def natural_gradient_update(self, avg_targets, beta):
        """
        Exponential‑family convex combination between old params
        and horizontal target; see §3.1 of draft.
        """
        # Implementation details
        pass
```

### 2.2 src/gstmm/vi/optim/quotient_ng.py (optional but cleaner)

```python
def project_horizontal(gr_theta, params):
    """
    Remove the component of gr_theta that lies in ker π.
    For NW this corresponds to ...
    Returns the horizontal part only.
    """
    # Implementation details
    pass
```

Both `student_t.py` and `normal_wishart.py` then call this helper.

### 2.3 Small edits

**src/gstmm/vi/vi_distributions/__init__.py**
```python
from .normal_wishart import NormalWishartDistribution
```

**bayesian_logistic.py CLI**
Add `--vi_family {student_t,normal_wishart}` option and branch:

```python
if args.vi_family == "normal_wishart":
    var_dist = NormalWishartDistribution(dim=param_dim, ...)
else:
    var_dist = StudentTDistribution(dim=param_dim, ...)
```

No changes needed in `NaturalGradientVI`—it already defers the heavy lifting to `variational_dist.compute_update_targets()` and `.natural_gradient_update()`.

## 3. Implementation steps & checkpoints

| Step | Code artefact | How to know you're done |
|------|---------------|-------------------------|
| S1: Prove algebra for NW targets and projection. | Jupyter / math doc | Unit test vs closed-form BLR posterior in the Gaussian-likelihood case. |
| S2: Write `NormalWishartDistribution` with plain numpy/JAX ops (no projection yet). | normal_wishart.py | Samples have correct moments; log_prob integrates to 1 (MC check). |
| S3: Add `project_horizontal()` and hook it into S2. | quotient_ng.py | The projected gradient is orthogonal to a basis of ker π (dot-product ≈ 0). |
| S4: Dry-run with synthetic logistic regression (`bayesian_logistic.py --vi_family normal_wishart`). | – | ELBO monotonically increases; no NaN explosions. |
| S5: Benchmark vs Lin's Student-t on Sonar / Breast-Cancer. | notebook or script | Produce table: accuracy, final ELBO, wall-time. |

## 4. Testing & validation utilities

Unit tests in `tests/test_vi.py`:
- log-normaliser gradients (autograd vs manual)
- natural-gradient step equals closed-form Bayesian update when β = 1 and likelihood is Gaussian.

Smoke tests re-use `baseline_logistic.py` data loaders.

## 5. Future-proofing tips

- Keep `NormalWishartDistribution` free of model-specific code (only cares about $f_n(z)$ gradients, and hessians inputs from the model).
- Write `compute_update_targets()` so it can accept a custom projection function—makes it trivial to reuse for, say, matrix-normal Wishart later.
- Unit-test using PyTrees (`jax.tree_util.tree_map`) just like in `StudentTDistribution`; avoids silent shape mismatches. 