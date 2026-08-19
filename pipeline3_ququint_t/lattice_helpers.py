"""
This file contains two helpers for the lattice enumeration algorithms in pipelines 2 and 3:
1. A helper that implements LLL reduction of a real Minkowski lattice basis using fpylll.
2. A helper that retrieves the Gram-Schmidt data of a reduced basisl used in
 Schnorr-Euchner  KFP enumeration.
"""

from fpylll import IntegerMatrix, LLL
import numpy as np

def reduced_minkowski_basis(B, scale=10**12):
    """ LLL-reduce a column-basis matrix B.
    Returns:
         B_reduced  the reduced matrix
         U_column   the unimodular transformation
         such that B_reduced = B @ U_column.

    If x is a coordinate vector in the reduced basis, we have that
    U_column @ x gives the corresponding coordinates in the original basis.

    fpylll expects an integer row basis, so the floating-point Minkowski
    basis is first scaled and transposed.
    """

    dim = B.shape[1]

    # Convert the basis columns to rows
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
    """ Compute Gram-Schmidt data for the columns of B_reduced.

    Returns:
        mu[i, j]  Gram-Schmidt coefficient of basis vector i along b*_j
        r[i]      squared norm ||b*_i||^2
        b_star    matrix whose columns are the orthogonalized basis vectors

    This data is used to evaluate partial norms and centers during our lattice enumeration.
    """
    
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