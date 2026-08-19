'''
 This file implements the qutrit Householder Search algorithm given theta, epsilon error, and c
 defined by Gustafson et al. (2025). It returns a matrix that approximates the rotation matrix defined by theta within epsilon
 error, taking into account the contraction factor c.
'''

import math
import numpy as np
from enumerate_qutrit_r import enumerate_qutrit_r_candidates
from solve_qutrit_r_norm import solve_qutrit_r_norm

# definitions
CHI = 1j*math.sqrt(3)
OMEGA = np.exp(2*((math.pi*(1j))/3))
X01 = np.array([[0,1,0], 
                [1,0,0], 
                [0,0,1]],  
                dtype=complex)

def householder_search_qutrit_r(theta: float, epsilon: float, c: float):
    """
    :param theta: angle of the rotation matrix we approximate
    :param epsilon: error value, epsilon > 0
    :param c: contraction factor, 0 < c <= 1, c < 1 -> enlarge search space
    :return: a matrix approximating R(theta) within epsilon error, with all entries in the
    third cyclotomic field K localized by CHI
    """

    if not 0 < c <= 1:
        raise ValueError("c must satisfy 0 < c <= 1.")
    if epsilon <= 0:
        raise ValueError("Epsilon must be positive.")

    Rz = np.array([[np.exp((-1j)*theta/2), 0, 0], [0, np.exp((1j)*theta/2), 0], [0, 0, 1]])
    eps_prime = epsilon/(2*math.sqrt(2)*c) # Consider contraction factor and epsilon' derived by Gustafson et al. (2025)
    f = 0
    # Gamma = math.pow(-1, math.ceil(f/2))*(chi**(f%2)), but we won't actually divide by it due to floating point error
    
    while True:

        sign = ((-1) ** math.ceil(f / 2))
        candidates = enumerate_qutrit_r_candidates(theta / 2, eps_prime, f)
        
        for y in candidates:
            
            # Round the sums of elements of y to account for floating point error (because their sums are always integers)
            x = [int(round(y[0] + y[1])), int(round(2 * y[1])), int(round(y[2] + y[3])),
                 int(round(2 * y[3]))]  # a0, a1, b0, b1
            
            if f % 2 == 0:  # f even means gamma = -1 or 1, so only the sign changes when dividing by gamma
                v1_a0 = sign * x[0]
                v1_a1 = sign * x[1]
                v2_b0 = sign * x[2]
                v2_b1 = sign * x[3]
            
            elif ((x[0] + x[1]) % 3 == 0 and (
                    x[2] + x[3]) % 3 == 0):   # Means divisible by gamma = chi
                ''' The above check for divisibility by chi was derived using modular arithmetic. 
                When f is odd, gamma = sign*chi, so the y coordinates represent coefficients of 
                v_i' = sign*chi * v_i. Expressing v_i'/chi in the cyclotomic-integer basis gives 
                coefficients whose numerators are the expressions checked above. These must
                all be divisible by 3 for v_i'/chi = sign*v_i to remain in the third cyclotomic ring.
                The integer divisions by 3 below then give the sign*v_i/chi coefficients.
                 '''
                 
                v1_a0 = sign * (2 * x[1] - x[0]) // 3
                v1_a1 = sign * (x[1] - 2 * x[0]) // 3
                v2_b0 = sign * (2 * x[3] - x[2]) // 3
                v2_b1 = sign * (x[3] - 2 * x[2]) // 3
            
            else:
                continue

            # Calculate float values of v1 and v2
            v1 = v1_a0 + v1_a1 * OMEGA
            v2 = v2_b0 + v2_b1 * OMEGA

            # Calculate what the norm ov v3 must be
            norm = 3 ** f - v1_a0 ** 2 + v1_a0 * v1_a1 - v1_a1 ** 2 - v2_b0 ** 2 + v2_b0 * v2_b1 - v2_b1 ** 2  # 3^f - norms of v1 and v2
            v3 = solve_qutrit_r_norm(norm)

            if v3 is not None:  # v3 with necessary norm exists
                v3_c0 = int(v3[0])
                v3_c1 = int(v3[1])

                # Double check total norm is correct
                norm_check = (v1_a0 ** 2 - v1_a0 * v1_a1 + v1_a1 ** 2 + v2_b0 ** 2 - v2_b0 * v2_b1 + v2_b1 ** 2 + v3_c0 ** 2 - v3_c0 * v3_c1 + v3_c1 ** 2)
                if norm_check != 3 ** f:
                    raise ArithmeticError("Exact normalization failed")
                
                v3 = v3_c0 + v3_c1 * OMEGA # Calculate float value of v3

                v = (1 / (CHI ** f)) * np.array([v1, v2, v3]) # Make our unit vector v

                V = np.dot(X01, np.identity(3) - 2 * np.outer(v, np.conjugate(v)))  # Make our approximate matrix V
                
                if np.linalg.norm(V - Rz, 'fro') <= epsilon:  # Check if V is within epsilon error of Rz

                    vvdag_cof = np.array(  # Calculate coefficients of v_vdagger
                        [[(v1_a0 ** 2 + v1_a1 ** 2, v1_a1 * v1_a0, v1_a1 * v1_a0),
                          (v1_a0 * v2_b0 + v1_a1 * v2_b1, v2_b0 * v1_a1, v1_a0 * v2_b1),
                          (v1_a0 * v3_c0 + v1_a1 * v3_c1, v3_c0 * v1_a1, v1_a0 * v3_c1)],

                         [(v2_b0 * v1_a0 + v2_b1 * v1_a1, v1_a0 * v2_b1, v2_b0 * v1_a1),
                          (v2_b0 ** 2 + v2_b1 ** 2, v2_b1 * v2_b0, v2_b1 * v2_b0),
                          (v2_b0 * v3_c0 + v2_b1 * v3_c1, v2_b1 * v3_c0, v3_c1 * v2_b0)],

                         [(v3_c0 * v1_a0 + v3_c1 * v1_a1, v1_a0 * v3_c1, v3_c0 * v1_a1),
                          (v3_c0 * v2_b0 + v3_c1 * v2_b1, v2_b0 * v3_c1, v3_c0 * v2_b1),
                          (v3_c0 ** 2 + v3_c1 ** 2, v3_c1 * v3_c0, v3_c1 * v3_c0)]], dtype=object)

                    identity_cof = np.zeros((3, 3, 3), dtype=object)
                    identity_cof[0, 0, 0] = 3 ** f
                    identity_cof[1, 1, 0] = 3 ** f
                    identity_cof[2, 2, 0] = 3 ** f

                    # Coefficients of the numerator of R_v = I - 2*vvdagger
                    reflection_cof = identity_cof - 2 * vvdag_cof

                    # Coefficients after multiplying by X01
                    V_cof = reflection_cof[[1, 0, 2], :, :]

                    return V, V_cof, f  # V approximates Rz - return coefficients! (And f)

        f += 1 # No viable V for current f - increase and try again
