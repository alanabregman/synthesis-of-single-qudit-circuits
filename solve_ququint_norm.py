'''
 This file implements a qutrit norm solving algorithm for a ninth cyclotomic polynomial

 Date 05/08/2026
 @author Alana Bregman
'''

from sage.all import CyclotomicField, Integer, ZZ
from enumerate_ququint_candidates import reduced_minkowski_basis, gram_schmidt_coef
import numpy as np

K = CyclotomicField(5)
zeta = K.gen()

F, F_to_K = K.maximal_totally_real_subfield()

# Solves for possible v5 in the fifth cyclotomic ring with given norm
def solve_ququint_norm(norm_K):

    if norm_K!= norm_K.conjugate():
        raise ArithmeticError("Residual is not in the real subfield")

    norm_F = F_to_K.preimage(norm_K)

    if norm_F == 0:
        return K(0)

     try:
        solvable, candidate = norm_F.is_norm(K,element=True,)
    except (ValueError, TypeError, NotImplementedError):
        return None

    if not solvable:
        return None

    v5 = K(candidate)
    if not v5.is_integral():
        return None

    if v5 * v5.conjugate() != norm_K:
        raise ArithmeticError("Incorrect norm solution")

    return v5
