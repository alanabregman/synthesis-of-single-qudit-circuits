'''
 This file enumerates lattice points in the given sphere using the Schnorr Euchner version
 of Fincke Pohst enumeration outlined by Pujol and Stehle.

 Date 04/08/2026
 @author Alana Bregman
'''

import math

import numpy as np
from fpylll import IntegerMatrix, LLL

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


def reduced_minkowski_basis(B, scale=10**12):
    dim = B.shape[1]

    # convert the basis columns to rows
    int_rows = np.rint(scale * B.T).astype(object)

    basis = IntegerMatrix(dim, dim)
    transform = IntegerMatrix.identity(dim)

    for i in range(dim):
        for j in range(dim):
            basis[i, j] = int(int_rows[i, j])

    LLL.reduction(basis,U=transform)

    U_row = np.empty((dim, dim), dtype=object)

    for i in range(dim):
        for j in range(dim):
            U_row[i, j] = int(transform[i, j])

    # Convert row-basis transformation back to column-basis
    U_column = U_row.T

    B_reduced = B @ U_column

    return B_reduced, U_column

def gram_schmidt_coef(B_reduced):
    mu = np.zeros((len(B_reduced), len(B_reduced[0])))
    r = np.zeros((len(B_reduced)))
    b_star = np.zeros((len(B_reduced), len(B_reduced)))

    for i in range(len(B_reduced)):
        proj = np.zeros(len(B_reduced))
        for j in range(i):
            mu[i][j] = np.dot(B_reduced[:,i], b_star[:,j])/r[j]
            proj += mu[i][j]*b_star[:,j]
        b_star[:,i] = B_reduced[:,i] - proj
        r[i] = np.dot(b_star[:,i], b_star[:,i])

    return mu, r, b_star

def enumerate_T_candidates(B, theta, epsilon, f):
    B_reduced, U_column = reduced_minkowski_basis(B)
    mu, r, b_star = gram_schmidt_coef(B_reduced)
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
            if check(x_orig, B, theta, r1, r2, tol):
                yield x_orig
            ch_2_x[i] *= -1
            ch_x[i] = -ch_x[i] + ch_2_x[i]
            x[i] = x[i] + ch_x[i]
        elif l[i] <= A + tol and i > 0:
            if branch_satisfies_y3_y4_bounds(i, A, l, b_star, n, r1, r2, tol):
                i -= 1
                c[i] = -sum(x[j] * mu[j, i] for j in range(i + 1, 12))
                x[i] = round(c[i])
                ch_x[i] = 0
                if c[i] < x[i]:
                    ch_2_x[i] = 1
                else:
                    ch_2_x[i] = -1
            else:
                if i < 11:
                    i += 1
                ch_2_x[i] *= -1
                ch_x[i] = -ch_x[i] + ch_2_x[i]
                x[i] = x[i] + ch_x[i]
        elif l[i] > A + tol and i==11:
            return
        else:
            if i < 11:
                i += 1
            ch_2_x[i] *= -1
            ch_x[i] = -ch_x[i] + ch_2_x[i]
            x[i] = x[i] + ch_x[i]

def check(x, B, theta, r1, r2, tol):
    u = (1/math.sqrt(2))*np.array((math.cos(theta), math.sin(theta), -1, 0))
    y = np.asarray(B @ x, dtype=float)
    embed_1 = P1 @ y
    embed_2 = P2 @ y
    embed_3 = P3 @ y
    if embed_1 @ embed_1 > r2**2 + tol or embed_2 @ embed_2 > r2**2 + tol or embed_3 @ embed_3 > r2**2 + tol:
        return False
    if u @ embed_1 < r1 - tol:
        return False
    return True

def branch_satisfies_y3_y4_bounds(i, A, l, b_star, n, r1, r2, tol):
    if A - l[i] < - tol:
        return False

    remaining = math.sqrt(max(A - l[i], 0.0))

    fixed = np.zeros(12)
    for j in range(i, 12):
        fixed += n[j] * b_star[:, j]

    fixed_embed_1 = P1 @ fixed
    fixed_y3 = fixed_embed_1[2]
    fixed_y4 = fixed_embed_1[3]
    bound = math.sqrt(max(r2**2 - r1**2, 0.0))

    y4_lower = max(fixed_y4 - remaining, -bound)
    y4_upper = min(fixed_y4 + remaining, bound)
    if y4_lower > y4_upper + tol:
        return False
    if y4_lower <= 0.0 <= y4_upper:
        minimum_abs_y4 = 0.0
    else:
        minimum_abs_y4 = min(abs(y4_lower), abs(y4_upper),)

    y3_radicand = bound**2 - minimum_abs_y4**2
    if y3_radicand < -tol:
        return False

    root = math.sqrt(max(y3_radicand, 0.0))
    y3_lower = (-r1 - root)/math.sqrt(2)
    y3_upper = (-r1 + root)/math.sqrt(2)
    if (fixed_y3 + remaining < y3_lower - tol or fixed_y3 - remaining > y3_upper + tol):
        return False

    return True
