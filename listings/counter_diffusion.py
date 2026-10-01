
import numpy as np
from pymrm import (construct_grad, construct_div, generate_grid,
                   NumJac, newton)

n, k, D = 200, 200.0, 1.0
shape = (n, 3)                                  # cells x species A, B, C
x_f, x_c = generate_grid(n, [0.0, 1.0], generate_x_c=True)
bc = ({"a": 0, "b": 1, "d": [[1, 0, 0]]},       # x = 0: c_A = 1
      {"a": 0, "b": 1, "d": [[0, 1, 0]]})       # x = 1: c_B = 1
grad, grad_bc = construct_grad(shape, x_f, x_c, bc=bc, axis=0)
div = construct_div(shape, x_f, nu=0, axis=0)
lap = div @ (D * grad)
lap_bc = (div @ (D * grad_bc)).toarray().ravel()

def reaction(c):                                # local term, per cell
    r = k * c[..., 0] * c[..., 1]
    return np.stack([-r, -r, r], axis=-1)

numjac = NumJac(shape)                          # one 3x3 block per cell

def model(c):                                   # residual and Jacobian
    f, jac_r = numjac(reaction, c)
    g = lap @ c.ravel() + lap_bc + f.ravel()
    return g, lap + jac_r

sol = newton(model, np.zeros(shape))
