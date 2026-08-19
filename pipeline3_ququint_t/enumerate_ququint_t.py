'''
 This file enumerates lattice points in the given sphere using the Schnorr-Euchner variant
 of Kannan-Fincke-Pohst (KFP) enumeration outlined by Pujol and Stéhle (2008). The algorithm is modified
 to enumerate either (v1, v2) candidate pairs or (v3, v4) candidate pairs.
'''

import math
from lattice_helpers import reduced_minkowski_basis, gram_schmidt_coef
import numpy as np

def enumerate_ququint_t_candidates(B, A, P1, P2, initial, embed_1_bound, embed_2_bound, theta = None, epsilon = None, f = None):
    """ Enumerate candidate coefficient vectors within given bounds.
    
    If initial=True, enumerate (v1, v2) candidates and enforce the Householder bound on 
    the first embedding and the per-embedding norm bounds.

    If initial=False, enumerate (v3, v4) candidates, enforcing only the supplied norm bounds 
    on the two embeddings.
    
    Yield valid candidate pairs as they are checked.
    """
    
    if embed_1_bound is None or embed_2_bound is None:
        raise ValueError("Embedding norm bounds are required.")

    if initial and (theta is None or epsilon is None or f is None):
        raise ValueError("theta, epsilon, and f are required for initial enumeration." )

    B_reduced, U_column = reduced_minkowski_basis(B)
    mu, r, b_star = gram_schmidt_coef(B_reduced)

    # State variables for Schnorr-Euchner zig-zag enumeration
    x = np.array((1, 0, 0, 0, 0, 0, 0, 0))
    ch_x = np.array((1, 0, 0, 0, 0, 0, 0, 0))
    ch_2_x = np.array((1, -1, -1, -1, -1, -1, -1, -1))

    c = np.zeros(8)
    y = np.zeros(8)
    l = np.zeros(9)
    n = np.zeros(8)

    if initial:
        # Householder lower bound required only when enumerating (v1, v2)
        r1 = (1 - epsilon**2/2)*5**(math.ceil(f/2))

    else:
        r1 = None

    tol = 1e-12 * max(1.0, A)

    i = 0
    while True:

        n[i] = x[i] - c[i]
        y[i] = abs(n[i])
        l[i] = l[i+1] + (y[i]**2)*r[i]

        if l[i] <= A + tol and i == 0:
            x_orig = U_column@x.copy()

            # Satisfies all applicable bounds
            if check(P1, P2, x_orig, B, theta, embed_1_bound, embed_2_bound, tol, r1):
                yield x_orig

            ch_2_x[i] *= -1
            ch_x[i] = -ch_x[i] + ch_2_x[i]
            x[i] = x[i] + ch_x[i]

        elif l[i] <= A + tol and i > 0:

            #  y3 and y4 pruning bound applies only during the initial (v1, v2) search
            # Descend to the next coordinate if this branch can still satisfy the additional y3 and y4 pruning bounds
            if not initial or branch_satisfies_y3_y4_bounds(P1, i, A, l, b_star, n, r1, 5**(math.ceil(f/2)), tol):
                i -= 1
                c[i] = -sum(x[j] * mu[j, i] for j in range(i + 1, 8))
                x[i] = round(c[i])
                ch_x[i] = 0

                if c[i] < x[i]:
                    ch_2_x[i] = 1

                else:
                    ch_2_x[i] = -1

            else: # prune this branch and advance to the next Schnorr-Euchner candidate
                if i < 7:
                    i += 1

                ch_2_x[i] *= -1
                ch_x[i] = -ch_x[i] + ch_2_x[i]
                x[i] = x[i] + ch_x[i]

        elif l[i] > A + tol and i==7: # enumeration is complete
            return

        else: # prune this branch and advance to the next Schnorr-Euchner candidate
            if i < 7:
                i += 1

            ch_2_x[i] *= -1
            ch_x[i] = -ch_x[i] + ch_2_x[i]
            x[i] = x[i] + ch_x[i]

def check(P1, P2, x, B, theta, embed_1_bound, embed_2_bound, tol, r1 = None):
    """ Checks if the candidate pair encoded by x satisfies
    per-embedding norm bounds for both (v1, v2) and (v3, v4) cases, and additionally
    checks if it satisfies the Householder bound for the (v1, v2) case.
    """

    y = np.asarray(B @ x, dtype=float)

    embed_1 = P1 @ y
    embed_2 = P2 @ y

    if embed_1 @ embed_1 > embed_1_bound + tol or embed_2 @ embed_2 > embed_2_bound + tol:
        return False

    if r1 is not None:
        u = (1 / math.sqrt(2)) * np.array((math.cos(theta), math.sin(theta), -1, 0))

        if u @ embed_1 < r1 - tol:
            return False

    return True

def branch_satisfies_y3_y4_bounds(P1, i, A, l, b_star, n, r1, r2, tol):
    """ Check and return whether a partial (v1, v2) branch can still satisfy the
    y3 and y4 bounds implied by the Householder bound.

    This is a pruning test only: returning True does not guarantee that
    the branch contains a valid lattice point.
    """

    if A - l[i] < - tol:
        return False

    # Max norm available to the unfixed entries
    remaining = math.sqrt(max(A - l[i], 0.0))

    # Contribution to the lattice vector from entries already fixed
    # at the current branch level
    fixed = np.zeros(8)
    for j in range(i, 8):
        fixed += n[j] * b_star[:, j]

    # Fixed components of y3 and y4 in this branch
    fixed_embed_1 = P1 @ fixed
    fixed_y3 = fixed_embed_1[2]
    fixed_y4 = fixed_embed_1[3]

    # From the Householder bounds, |y4| <= sqrt(r2^2 - r1^2).
    bound = math.sqrt(max(r2**2 - r1**2, 0.0))

    # Intersect the y4 values reachable from this branch with the
    # Householder bound interval [-bound, bound].
    y4_lower = max(fixed_y4 - remaining, -bound)
    y4_upper = min(fixed_y4 + remaining, bound)

    if y4_lower > y4_upper + tol: # Not possible to end up with y4 within necessary bound
        return False

    if y4_lower <= 0.0 <= y4_upper:
        minimum_abs_y4 = 0.0

    else:
        # Choose the smallest achievable |y4|, so we have the largest
        # possible range for y3
        minimum_abs_y4 = min(abs(y4_lower), abs(y4_upper))

    # Given the smallest achievable y4, determine the remaining allowable
    # contribution from y3
    y3_radicand = bound**2 - minimum_abs_y4**2

    if y3_radicand < -tol: # y3 must be real
        return False

    root = math.sqrt(max(y3_radicand, 0.0))

    y3_lower = (-r1 - root)/math.sqrt(2)
    y3_upper = (-r1 + root)/math.sqrt(2)

    # Not possible to end up with y3 within necessary bound
    if (fixed_y3 + remaining < y3_lower - tol or fixed_y3 - remaining > y3_upper + tol):
        return False

    return True
