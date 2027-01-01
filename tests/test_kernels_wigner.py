import numpy as np

from cosmobis.kernels import f2
from cosmobis.wigner import w3j_000


def test_f2_limits():
    """F2 in the equilateral and folded limits."""
    # equilateral: mu = -1/2; folded k_a = k_b, mu = -1
    np.testing.assert_allclose(f2(1.0, 1.0, -0.5), 2.0 / 7.0)
    np.testing.assert_allclose(f2(1.0, 1.0, -1.0), 0.0, atol=1e-15)


def test_w3j_values():
    """w3j_000 against tabulated values and parity."""
    np.testing.assert_allclose(w3j_000(1, 1, 0), -1 / np.sqrt(3))
    np.testing.assert_allclose(w3j_000(1, 1, 2), np.sqrt(2 / 15))
    assert w3j_000(1, 1, 1) == 0 and w3j_000(1, 2, 5) == 0


def test_w3j_orthogonality():
    """Orthogonality sum of w3j_000."""
    # sum_l3 (2 l3 + 1) (l1 l2 l3; 0 0 0)^2 = 1
    for l1, l2 in [(10, 7), (150, 151), (300, 20)]:
        l3 = np.arange(abs(l1 - l2), l1 + l2 + 1)
        np.testing.assert_allclose(np.sum((2 * l3 + 1) * w3j_000(l1, l2, l3)**2), 1.0, rtol=1e-12)
