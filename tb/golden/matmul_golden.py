"""matmul_golden.py -- numpy reference model for the systolic array's
INT8 x INT8 -> INT32 matrix multiply.

Author: Mayank Kumar Singh
Date: 2026-07-10
Version: 1.0
"""
import numpy as np

MATRIX_DIM = 8
INT8_MIN = -128
INT8_MAX = 127


def compute(weights: np.ndarray, activations: np.ndarray) -> np.ndarray:
    """Compute the INT8 x INT8 -> INT32 matmul golden reference.

    Matches the weight-stationary systolic array's output exactly (see
    rtl/systolic_array.v's header and docs/systolic_dataflow.md): each
    output element is a sum of MATRIX_DIM products, each product at
    most 127*127 and the sum at most MATRIX_DIM*127*127 = 129,032 in
    magnitude, so INT32 accumulation never overflows or needs
    saturation.

    Args:
        weights: (MATRIX_DIM, MATRIX_DIM) int8 array, row-major.
        activations: (MATRIX_DIM, MATRIX_DIM) int8 array, row-major.

    Returns:
        (MATRIX_DIM, MATRIX_DIM) int32 array equal to weights @
        activations (standard matrix multiplication, no saturation).
    """
    w = weights.astype(np.int32)
    a = activations.astype(np.int32)
    return w @ a


def generate_random_pair(seed=None):
    """Generate a random (weights, activations) INT8 matrix pair.

    Args:
        seed: optional seed for numpy's default_rng, for reproducible
            test vectors.

    Returns:
        Tuple of (weights, activations), each a (MATRIX_DIM,
        MATRIX_DIM) int8 numpy array with elements drawn uniformly from
        [INT8_MIN, INT8_MAX).
    """
    rng = np.random.default_rng(seed)
    weights = rng.integers(INT8_MIN, INT8_MAX, size=(MATRIX_DIM, MATRIX_DIM), dtype=np.int8)
    activations = rng.integers(INT8_MIN, INT8_MAX, size=(MATRIX_DIM, MATRIX_DIM), dtype=np.int8)
    return weights, activations
