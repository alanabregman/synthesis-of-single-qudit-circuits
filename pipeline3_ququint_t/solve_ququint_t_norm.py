'''
 This file implements a ququint norm solving algorithm to find a
 polynomial in the fifth cyclotomic ring, Z[5], with desired norm using SageMath functions.
'''

from sage.all import CyclotomicField

K = CyclotomicField(5)
F, F_to_K = K.maximal_totally_real_subfield()

def solve_ququint_t_norm(norm_K):
    """
    Solves for v5 in the fifth cyclotomic ring, K, with given norm
    :param norm_K: target norm
    :return: v5 in K with target norm, or None
    """
    
    if norm_K!= norm_K.conjugate():
        raise ArithmeticError("Residual is not in the real subfield")

    norm_F = F_to_K.preimage(norm_K)
    if norm_F == 0:
        return K(0)

    solvable, candidate = norm_F.is_norm(K,element=True) # There is a polynomial in the ring with the desired norm
    
    if not solvable: # There is no polynomial in the ring with the desired norm
        return None

    v5 = K(candidate)
    if not v5.is_integral():
        return None

    if v5 * v5.conjugate() != norm_K:
        raise ArithmeticError("Incorrect norm solution")

    return v5
