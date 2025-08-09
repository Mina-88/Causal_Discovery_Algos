"""
igci

This module wraps estimators to make a direction decision.
Currently it uses the slope-based estimator S(X->Y) and compares
S(X->Y) vs S(Y->X). It returns a boolean for "X->Y?"
"""


from .estimators import slope_integral_estimator
import numpy as np



def x_to_y_direction(x, y, method='diff', normalize='minmax'):
    """
    Decide whether X->Y using the slope-based igci score.

    Parameters
    x, y : array_like, shape (n,)
        1D samples.
    method : {'diff'}, optional
        Placeholder for future estimator variants. Only 'diff' is supported.

    Returns
    bool
        True  -> evidence for X->Y (S(X->Y) < S(Y->X)).
        False -> evidence for Y->X.

    Raises
    Exception
        - If either one-sided score is NaN (e.g., constant x or y).
        - If the two scores are exactly equal (tie).

    Notes
    - This function does not normalize data.
    """

    # Some additions to consider: add a tau that is minimum difference for taking a decision
    #                             adding another way of error handling might be better (different value)

    x = np.asarray(x, float)
    y = np.asarray(y, float)

    if normalize == 'minmax':
        x = (x - np.min(x)) / (np.max(x) - np.min(x))
        y = (y - np.min(y)) / (np.max(y) - np.min(y))

    x_y = slope_integral_estimator(x, y)
    y_x = slope_integral_estimator(y, x)

    if np.isnan(x_y) or np.isnan(y_x):
        raise Exception("Calculated mean log slopes is undefined")
    
    if x_y == y_x:
        raise Exception("mean log slopes are identical in both directions")

    return x_y < y_x