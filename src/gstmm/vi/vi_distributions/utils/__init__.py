import jax
import jax.numpy as jnp


def _F_times(theta_fun, lam_flat, v_flat):
    """One JVP gives F(λ)·v without forming F."""
    (_, Jv) = jax.jvp(theta_fun, (lam_flat,), (v_flat,))
    return Jv


def pack(l1, l2, l3, l4):
    return jnp.concatenate([l1.ravel(), l2.ravel(order="F"), jnp.asarray([l3, l4])])


def unpack(flat, d):
    l1 = flat[:d]
    l2 = flat[d : d + d * d].reshape((d, d), order="F")
    l3, l4 = flat[-2:]
    return l1, l2, l3, l4



