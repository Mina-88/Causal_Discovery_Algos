"""
IGCI estimators (math kernels).

This module contains estimators used by IGCI. In particular,
slope_integral_estimator estimates the average log-stretch E[log |f'(X)|]
for a monotone mapping Y ≈ f(X) by averaging
log-absolute local slopes over adjacent samples sorted by X.

Notes
-----
- This is a one-sided score S(X→Y). For direction decisions, call the
logic in `igci.py` to compare S(X→Y) vs S(Y→X).
- Non-monotone functions violate the estimator’s assumptions:
  the function remains numerically correct but the value is not meaningful
  for causal direction.
"""


import numpy as np 

EPSILON = 1e-12

def slope_integral_estimator(x, y):
    """
    Estimate the IGCI mean of slopes from samples.

    Parameters
    x : array_like, shape (n,)
        1D samples of X.
    y : array_like, shape (n,)
        1D samples of Y aligned with x.

    Returns
    float
        The mean of log |diff_y/diff_x| over adjacent points after sorting by x and
        dropping segments with tiny diff_x (≤ EPSILON).

    Behavior & Invariants
    - This is not scale-invariant. If you care about scale, normalize x,y
      before calling.

    """

    x = np.asarray(x, float)
    y = np.asarray(y, float)

    # sort the two lists based on x
    sorted_idx = np.argsort(x)
    x = x[sorted_idx]
    y = y[sorted_idx]

    # find the differences between each point and the next to use later
    diff_x = x[1:] - x[:-1]
    diff_y = y[1:] - y[:-1]

    # keep only safe slopes (not zero or less than epsilon)
    zero_mask = diff_x > EPSILON
    diff_x = diff_x[zero_mask]
    diff_y = diff_y[zero_mask]

    # get the slope values
    slopes = np.log(np.abs(diff_y/diff_x) + EPSILON)

    # aggregate mean
    slopes_mean = np.mean(slopes)

    return slopes_mean

