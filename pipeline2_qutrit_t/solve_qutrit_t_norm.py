'''
 This file implements a qutrit norm solving algorithm to find a 
 polynomial in the ninth cyclotomic ring with desired norm using SageMath functions.
'''

from sage.all import CyclotomicField

K = CyclotomicField(9)
ZETA = K.gen()
F, F_to_K = K.maximal_totally_real_subfield()

def solve_qutrit_t_norm(v1, v2, f):
    """
    Solves for possible v3 in the ninth cyclotomic ring, K, with norm set by given v1, v2
    :return: v3 in K with target norm, or None
    """
    
    norm_K = 3**f - v1 * v1.conjugate() - v2 * v2.conjugate() # Desired norm
    if norm_K!= norm_K.conjugate():
        raise ArithmeticError("Residual is not in the real subfield")

    norm_F = F_to_K.preimage(norm_K)

    if norm_F == 0: 
        return K(0)

    solvable, candidate = norm_F.is_norm(K,element=True,) # There is a polynomial with the desired norm

    if not solvable: # There is no polynomial with the desired norm
        return None

    v3 = K(candidate)
    if not v3.is_integral(): 
        return None

    if v3 * v3.conjugate() != norm_K:
        raise ArithmeticError("Incorrect norm solution")

    return v3
