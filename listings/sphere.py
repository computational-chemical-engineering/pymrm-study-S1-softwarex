"""Example 2: steady diffusion with first-order reaction in a spherical catalyst particle."""
import numpy as np
from scipy.sparse import eye_array
from scipy.sparse.linalg import spsolve
from pymrm import construct_div, construct_grad, generate_grid, non_uniform_grid


def sphere(n, phi, D=1.0, R=1.0, refined=False):
    k = phi**2 * D / R**2
    r_f = non_uniform_grid(0.0, R, n + 1, 0.1 * R, 0.75) if refined \
        else generate_grid(n, [0.0, R])                        # refined near the surface
    r_c = 0.5 * (r_f[:-1] + r_f[1:])
    bc = ({"a": 1, "b": 0, "d": 0}, {"a": 0, "b": 1, "d": 1})  # symmetry; c(R) = 1
    grad, grad_bc = construct_grad((n,), r_f, r_c, bc=bc, axis=0)
    div = construct_div((n,), r_f, nu=2, axis=0)              # spherical geometry
    c = spsolve(k * eye_array(n, format="csc") - div @ (D * grad),
                (div @ (D * grad_bc)).toarray().ravel())       # linear: one sparse solve
    dcdr_R = (grad[[-1], :] @ c + grad_bc[[-1]].toarray().ravel())[0]
    eta = 3.0 * D * dcdr_R / (k * R)                           # effectiveness factor
    return r_f, r_c, c, eta, bc


def exact(r, phi, R=1.0):
    return (R / r) * np.sinh(phi * r / R) / np.sinh(phi)
