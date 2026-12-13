"""NumPy motion library ported from Python/Orignal/motion.

Changes are compatibility-only (Python 3 / NumPy 2): relative imports,
`np.matmul` instead of the removed `numpy.core.umath_tests.matrix_multiply`,
`int` instead of Python 2 `long`, raw regex strings.  All math is unchanged.

Submodules are intentionally *not* re-exported as classes here: the
original scripts use `Animation` as a module (`Animation.transforms_global`).
"""
