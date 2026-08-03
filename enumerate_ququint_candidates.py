import math

import numpy as np
from fpylll import IntegerMatrix, LLL

P1 = np.array([[1, 0, 0, 0, 0, 0, 0, 0],
               [0, 1, 0, 0, 0, 0, 0, 0]
               [0, 0, 0, 0, 1, 0, 0, 0]
               [0, 0, 0, 0, 0, 1, 0, 0]])

P2 = np.array([[0, 0, 1, 0, 0, 0, 0, 0],
               [0, 0, 0, 1, 0, 0, 0, 0]
               [0, 0, 0, 0, 0, 0, 1, 0]
               [0, 0, 0, 0, 0, 0, 0, 1]])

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

    return mu, r

def enumerate_ququint_candidates(B, theta, epsilon, f):
    B_reduced, U_column = reduced_minkowski_basis(B)
    mu, r = gram_schmidt_coef(B_reduced)
    x = np.array((1, 0, 0, 0, 0, 0, 0, 0))
    ch_x = np.array((1, 0, 0, 0, 0, 0, 0, 0))
    ch_2_x = np.array((1, -1, -1, -1, -1, -1, -1, -1))
    A = 2*5**(math.ceil(f/2))
    c = np.zeros(8)
    y = np.zeros(8)
    l = np.zeros(9)
    tol = 1e-12 * max(1.0, A)
    candidates = []
    i = 0
    while True:
        y[i] = abs(x[i] - c[i])
        l[i] = l[i+1] + (y[i]**2)*r[i]
        if l[i] <= A + tol and i == 0:
            x_orig = U_column@x.copy()
            if check(x_orig, B, theta, epsilon, f):
                candidates.append(x_orig)
            ch_2_x[i] *= -1
            ch_x[i] = -ch_x[i] + ch_2_x[i]
            x[i] = x[i] + ch_x[i]
        elif l[i] <= A + tol and i > 0:
            i -= 1
            c[i] = -sum(x[j] * mu[j, i] for j in range(i + 1, 8))
            x[i] = round(c[i])
            ch_x[i] = 0
            if c[i] < x[i]:
                ch_2_x[i] = 1
            else:
                ch_2_x[i] = -1
        elif l[i] > A - tol and i==7:
            return candidates
        else:
            i += 1
            ch_2_x[i] *= -1
            ch_x[i] = -ch_x[i] + ch_2_x[i]
            x[i] = x[i] + ch_x[i]

def check(x, B, theta, epsilon, f):
    tol = 1e-12
    u = (1/math.sqrt(2))*np.array((math.cos(theta/2), math.sin(-theta/2), -1, 0))
    y = B @ x
    embed_1 = P1 @ y
    embed_2 = P2 @ y
    if embed_1.T @ embed_1 > 5**(2*math.ceil(f/2)) + tol or embed_2.T @ embed_2 > 5 ** (2 * math.ceil(f / 2)) + tol:
        return False
    if u.T @ embed_1 < (1 - epsilon**2/(2*math.sqrt(2)))*5**(math.ceil(f/2)):
        return False
    return True