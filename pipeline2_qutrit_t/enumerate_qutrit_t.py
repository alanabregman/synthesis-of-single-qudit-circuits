'''
Enumerates qutrit Clifford+T Householder-search lattice points using the
Schnorr-Euchner variant of Kannan-Fincke-Pohst enumeration described by Pujol and Stehlé (2008).

The search is conducted in the 12-dimensional real Minkowski embedding lattice of pairs of elements
of the ninth cyclotomic ring under Householder hyperplane and norm bounds.
'''

import math

import numpy as np
from fpylll import IntegerMatrix, LLL
from lattice_helpers import reduced_minkowski_basis, gram_schmidt_coef

# Projection matrices selecting the first, second, and third embedding blocks
# from the 12-dimensional Minkowski lattice vector
P1 = np.array([[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
               [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
               [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
               [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0]])

P2 = np.array([[0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
               [0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
               [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],
               [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0]])

P3 = np.array([[0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
               [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
               [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0],
               [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]])

def enumerate_qutrit_t_candidates(B, theta, epsilon, f):
    """ Enumerate candidate coefficient vectors within given bounds.
    Yield valid candidate pairs as they are checked.
    """

    B_reduced, U_column = reduced_minkowski_basis(B)
    mu, r, b_star = gram_schmidt_coef(B_reduced)

    # State variables for Schnorr-Euchner zig-zag enumeration
    x = np.array((1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0))
    ch_x = np.array((1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0))
    ch_2_x = np.array((1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1))

    c = np.zeros(12)
    y = np.zeros(12)
    l = np.zeros(13)
    n = np.zeros(12)

    r1 = 3 ** (math.ceil(f / 2)) * (1 - (epsilon ** 2) / 2)
    r2 = 3 ** math.ceil(f / 2)
    A = 3*r2**2
    tol = 1e-12 * max(1.0, A)

    i = 0
    while True:
        n[i] = x[i] - c[i]
        y[i] = abs(n[i])
        l[i] = l[i+1] + (y[i]**2)*r[i]
        
        if l[i] <= A + tol and i == 0:
            x_orig = U_column@x.copy()

            if check(x_orig, B, theta, r1, r2, tol): # Satisfies all Householder and embedding norm bounds
                yield x_orig

            ch_2_x[i] *= -1
            ch_x[i] = -ch_x[i] + ch_2_x[i]
            x[i] = x[i] + ch_x[i]
        
        elif l[i] <= A + tol and i > 0:
            if branch_satisfies_y3_y4_bounds(i, A, l, b_star, n, r1, r2, tol):  # Descend to the next
                # Coordinate if this branch can still satisfy the additional y3 and y4 pruning bounds
                
                i -= 1
                c[i] = -sum(x[j] * mu[j, i] for j in range(i + 1, 12))
                x[i] = round(c[i])
                ch_x[i] = 0

                if c[i] < x[i]:
                    ch_2_x[i] = 1

                else:
                    ch_2_x[i] = -1
            
            else:  # Prune this branch and advance to the next Schnorr-Euchner candidate
                if i < 11:
                    i += 1

                ch_2_x[i] *= -1
                ch_x[i] = -ch_x[i] + ch_2_x[i]
                x[i] = x[i] + ch_x[i]
        
        elif l[i] > A + tol and i==11: # Enumeration is complete
            return
        
        else: # Prune this branch and advance to the next Schnorr-Euchner candidate
            if i < 11:
                i += 1

            ch_2_x[i] *= -1
            ch_x[i] = -ch_x[i] + ch_2_x[i]
            x[i] = x[i] + ch_x[i]

def check(x, B, theta, r1, r2, tol):
    """ Checks if the candidate pair encoded by x satisfies
    per-embedding norm bounds and the Householder bound on embedding 1.
    """

    u = (1/math.sqrt(2))*np.array((math.cos(theta), math.sin(theta), -1, 0))
    y = np.asarray(B @ x, dtype=float)

    embed_1 = P1 @ y
    embed_2 = P2 @ y
    embed_3 = P3 @ y

    if (embed_1 @ embed_1 > r2**2 + tol or 
        embed_2 @ embed_2 > r2**2 + tol or 
        embed_3 @ embed_3 > r2**2 + tol):
        return False

    if u @ embed_1 < r1 - tol:
        return False
    return True

def branch_satisfies_y3_y4_bounds(i, A, l, b_star, n, r1, r2, tol):
    """ Check and return whether the given partial branch can still satisfy the
    y3 and y4 bounds implied by the Householder bound.

    This is a pruning test only: returning True does not guarantee that
    the branch contains a valid lattice point.
    """
    
    if A - l[i] < - tol:
        return False

    remaining = math.sqrt(max(A - l[i], 0.0)) # Max norm available to the unfixed entries

    # Contribution to the lattice vector from entries already fixed
    # at the current branch level
    fixed = np.zeros(12)
    for j in range(i, 12):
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
        minimum_abs_y4 = min(abs(y4_lower), abs(y4_upper),)

    # Given the smallest achievable y4, determine the remaining allowable
    # contribution from y3
    y3_radicand = bound**2 - minimum_abs_y4**2

    if y3_radicand < -tol: # y3 has to be real
        return False

    root = math.sqrt(max(y3_radicand, 0.0))
    y3_lower = (-r1 - root)/math.sqrt(2)
    y3_upper = (-r1 + root)/math.sqrt(2)

    # Not possible to end up with y3 within necessary bound
    if (fixed_y3 + remaining < y3_lower - tol or fixed_y3 - remaining > y3_upper + tol):
        return False

    return True
