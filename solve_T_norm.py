'''
 This file enumerates lattice points in the given sphere using the Schnorr Euchner version
 of Fincke Pohst enumeration outlined by Pujol and Stehle.

 Date 04/08/2026
 @author Alana Bregman
'''
from sage.all import CyclotomicField, Integer, ZZ

K = CyclotomicField(9)
zeta = K.gen()

F, F_to_K = K.maximal_totally_real_subfield()

def solve_T_norm(v1, v2, f):

    norm_K = 3**f - v1 * v1.conjugate() - v2 * v2.conjugate()
    if norm_K!= norm_K.conjugate():
        raise ArithmeticError("Residual is not in the real subfield")

    norm_F = F_to_K.preimage(norm_K)

    if norm_F == 0:
        return K(0)

    solvable, candidate = norm_F.is_norm(K,element=True,)

    if not solvable:
        return None

    v3 = K(candidate)
    if not v3.is_integral():
        return None

    if v3 * v3.conjugate() != norm_K:
        raise ArithmeticError("Incorrect norm solution")

    return v3
