"""Example 2: steady diffusion and reaction, rate phi^2 c / (1 + K c), in a catalyst sphere."""
import numpy as np
from pymrm import construct_div, construct_grad, generate_grid, non_uniform_grid, NumJac, newton


def sphere(n, phi, K=0.0, refined=False):
    r_f = non_uniform_grid(0.0, 1.0, n + 1, 0.1, 0.93) if refined \
        else generate_grid(n, [0.0, 1.0])                      # refined near the surface
    r_c = 0.5 * (r_f[:-1] + r_f[1:])
    shape = (n, 1)                                             # one species
    bc = ({"a": 1, "b": 0, "d": 0}, {"a": 0, "b": 1, "d": 1})  # symmetry; c(1) = 1
    grad, grad_bc = construct_grad(shape, r_f, r_c, bc=bc, axis=0)
    div = construct_div(shape, r_f, nu=2, axis=0)              # spherical geometry
    lin, g_0 = -div @ grad, -(div @ grad_bc).toarray().ravel()  # div(-grad c)

    def rate(c):
        return phi**2 * c / (1 + K * c)

    numjac = NumJac(shape)

    def model(c):
        r, jac_r = numjac(rate, np.reshape(c, shape))
        return lin @ c + g_0 + r.ravel(), lin + jac_r

    sol = newton(model, np.ones(n), tol=1e-12, solver="spsolve", bounds=0.0)  # c >= 0
    assert sol.success
    c = sol.x
    dcdr = (grad[[-1], :] @ c + grad_bc[[-1]].toarray().ravel())[0]
    eta = 3.0 * dcdr * (1 + K) / phi**2                        # effectiveness factor
    return r_f, r_c, c, eta, bc


def exact(r, phi):
    """Profile for K = 0."""
    return np.sinh(phi * r) / (r * np.sinh(phi))
