"""Hand-checkable 5x5 tensor example (25-dimensional linear system).

Two-mode TT rounding is matrix SVD truncation. These two latent states are
chosen to illustrate anchor reconstruction, not a claimed DGMRES trajectory.
"""
import numpy as np


def apply_operator(y):
    z = y.copy()
    z[0, 0] = -y[0, 0] + y[0, 1]
    z[4, 4] = 0.0
    return z


def round_to_tt_rank_four(s):
    u, values, vh = np.linalg.svd(s, full_matrices=False)
    left_core = u[:, :4].reshape(1, 5, 4)
    right_core = (values[:4, None] * vh[:4]).reshape(4, 5, 1)
    x = np.einsum('aib,bjc->aijc', left_core, right_core)[0, :, :, 0]
    return x, values, (left_core, right_core)


def main():
    np.set_printoptions(precision=6, suppress=True)
    s1 = np.array([
        [7.25, 2.25, 4.25, 1.25, 2.0],
        [2.25, 7.25, 1.25, 4.25, 2.0],
        [4.25, 1.25, 7.25, 2.25, 2.0],
        [1.25, 4.25, 2.25, 7.25, 2.0],
        [2.0, 2.0, 2.0, 2.0, 0.0],
    ])
    y1 = s1.copy()
    y1[0, 0] = -5.0
    y2 = y1.copy()
    y2[4, :] *= -1.0
    v = np.array([-1., -1., -1., -1., 8.]) / (2*np.sqrt(17.))
    d = np.diag([1., 1., 1., 1., -1.])
    outputs = []
    for step, y in enumerate((y1, y2), start=1):
        s = apply_operator(y)
        x, values, cores = round_to_tt_rank_four(s)
        assert np.allclose(values, [16, 8, 4, 2, 1])
        assert np.linalg.matrix_rank(s) == 5
        assert np.linalg.matrix_rank(x) == 4
        assert np.isclose(np.linalg.norm(x-s), 1.)
        assert s[4, 4] == 0.
        print(f'Step {step}: latent Y\n{y}')
        print(f'Before output round S\n{s}')
        print(f'Singular values {values}')
        print(f'After output round X\n{x}')
        print('TT core shapes:', [g.shape for g in cores])
        print('Offline null coordinate:', x[4, 4])
        outputs.append(x)
    assert np.allclose(outputs[0], s1 + np.outer(v, v))
    assert np.allclose(outputs[1], d @ outputs[0])
    assert np.isclose(outputs[0][4, 4], 16/17)
    assert np.isclose(outputs[1][4, 4], -16/17)
    target = apply_operator(y2)
    rhs = apply_operator(target)
    print('RHS for which the second unrounded tensor is the Drazin solution:\n', rhs)
    print('All assertions passed. Output rounding error is 1, not 1e-8.')


if __name__ == '__main__':
    main()
