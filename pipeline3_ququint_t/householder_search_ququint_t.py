'''
 This file implements a generalization of the Householder Search algorithm given in
 Gustafson et al. (2025) for given theta, epsilon error, and c.
It returns a matrix with entries in the chi-localized fifth cyclotomic ring that approximates
the rotation matrix defined by theta within epsilon error, taking into account the contraction factor c.
'''

import math
import numpy as np
from enumerate_ququint_t import enumerate_ququint_t_candidates
from solve_ququint_t_norm import solve_ququint_t_norm
from sage.all import CyclotomicField, ComplexField, ZZ

CHI = math.sqrt(5)
B_T5 = np.array([[1, math.cos(2 * math.pi / 5), math.cos(4 * math.pi / 5), math.cos(6 * math.pi / 5), 0, 0, 0, 0],
                 [0, math.sin(2*math.pi/5), math.sin(4*math.pi/5), math.sin(6*math.pi/5), 0, 0, 0, 0],
                 [1, math.cos(4*math.pi/5), math.cos(8*math.pi/5), math.cos(2*math.pi/5), 0, 0, 0, 0],
                 [0, math.sin(4*math.pi/5), math.sin(8*math.pi/5), math.sin(2*math.pi/5), 0, 0, 0, 0],
                 [0, 0, 0, 0, 1, math.cos(2*math.pi/5), math.cos(4*math.pi/5), math.cos(6*math.pi/5)],
                 [0, 0, 0, 0, 0, math.sin(2*math.pi/5), math.sin(4*math.pi/5), math.sin(6*math.pi/5)],
                 [0, 0, 0, 0, 1, math.cos(4 * math.pi / 5), math.cos(8 * math.pi / 5), math.cos(2 * math.pi / 5)],
                 [ 0, 0, 0, 0, 0, math.sin(4 * math.pi / 5), math.sin(8 * math.pi / 5), math.sin(2 * math.pi / 5)]
                 ])

# Projection matrices selecting the first and second embedding blocks
# from the 8-dimensional Minkowski lattice vector
P1 = np.array([[1, 0, 0, 0, 0, 0, 0, 0],
               [0, 1, 0, 0, 0, 0, 0, 0],
               [0, 0, 0, 0, 1, 0, 0, 0],
               [0, 0, 0, 0, 0, 1, 0, 0]])

P2 = np.array([[0, 0, 1, 0, 0, 0, 0, 0],
               [0, 0, 0, 1, 0, 0, 0, 0],
               [0, 0, 0, 0, 0, 0, 1, 0],
               [0, 0, 0, 0, 0, 0, 0, 1]])

X01 = np.array([[0,1,0,0,0], 
                [1,0,0,0,0], 
                [0,0,1,0,0], 
                [0,0,0,1,0], 
                [0,0,0,0,1]],  
                dtype=complex)

TOL = 1e-12
COMPLEX = ComplexField(100)
K = CyclotomicField(5)
OMEGA = K.gen()

def householder_search_ququint_t(theta: float, epsilon: float, c: float):
    """
    :param theta: angle of the rotation matrix we approximate
    :param epsilon: error value, epsilon > 0
    :param c: contraction factor, 0 < c <= 1, c < 1 -> enlarge search space
    :return: a matrix approximating R(theta) within epsilon error, with all entries in the 
    fifth cyclotomic field K localized by CHI
    """

    if not 0 < c <= 1:
        raise ValueError("c must satisfy 0 < c <= 1.")

    if epsilon <= 0:
        raise ValueError("Epsilon must be positive.")

    Rz = np.array([[np.exp((-1j)*theta/2), 0, 0, 0, 0], [0, np.exp((1j)*theta/2), 0, 0, 0], [0, 0, 1, 0, 0], [0,0,0,1,0], [0,0,0,0,1]])
    eps_prime = epsilon/(2*math.sqrt(2)*c) # Consider contraction factor
    f = 0

    # Gamma = CHI**(f%2), but we won't actually divide by it due to floating point error
    while True:
        r2 = 5 ** (math.ceil(f / 2))

        for y in enumerate_ququint_t_candidates(B=B_T5, A=2 * r2 ** 2,P1=P1, P2=P2, initial= True, embed_1_bound=r2 ** 2, embed_2_bound=r2 ** 2, theta=theta / 2, epsilon=eps_prime, f=f):
            y = [int(value) for value in y]

            if f % 2 == 0:  # f even means gamma = 1, so dividing by gamma doesn't change anything
                v1_coeff = [value for value in y[:4]]
                v2_coeff = [value for value in y[4:8]]

            elif ((2*y[1] - y[0] - 2*y[3]) % 5 == 0 and (2*y[2] + y[1] - 2*y[3]) % 5 == 0 # f odd means gamma = chi
            and (2*y[1] + y[2] - 2*y[0]) % 5 == 0 and (2*y[2] - y[3] - 2*y[0]) % 5 == 0
            and (2*y[5] - y[4] - 2*y[7]) % 5 == 0 and (2*y[6] + y[5] - 2*y[7]) % 5 == 0
            and (2*y[5] + y[6] - 2*y[4]) % 5 == 0 and (2*y[6] - y[7] - 2*y[4]) % 5 == 0):  # Means divisible by chi
                '''
                The above check for divisibility by chi was derived using modular arithmetic. 
                When f is odd, gamma = chi, so the y coordinates represent coefficients of 
                v_i' = chi * v_i. Expressing v_i'/chi in the cyclotomic-integer basis gives 
                coefficients whose numerators are the expressions checked above. These must
                all be divisible by 5 for v_i'/chi = v_i to remain in the fifth cyclotomic ring.
                The integer divisions by 5 below then give the v_i/chi coefficients.
                '''
                
                v1_coeff = [0]*4
                v2_coeff = [0]*4
                v1_coeff[0] = (2 * y[1] - y[0] - 2 * y[3]) // 5
                v1_coeff[1] = (2 * y[2] + y[1] - 2 * y[3]) // 5
                v1_coeff[2] = (2 * y[1] + y[2] - 2 * y[0]) // 5
                v1_coeff[3] = (2 * y[2] - y[3] - 2 * y[0]) // 5
                v2_coeff[0] = (2 * y[5] - y[4] - 2 * y[7]) // 5
                v2_coeff[1] = (2 * y[6] + y[5] - 2 * y[7]) // 5
                v2_coeff[2] = (2 * y[5] + y[6] - 2 * y[4]) // 5
                v2_coeff[3] = (2 * y[6] - y[7] - 2 * y[4]) // 5

            else:
                continue

            # Calculate what the sum of norms of v3,4,5 should be to make bounds for v3,4 enumeration
            v1_sage = sum(ZZ(v1_coeff[k]) * OMEGA ** k for k in range(4))
            v2_sage = sum(ZZ(v2_coeff[k]) * OMEGA ** k for k in range(4))
            remaining = 5**f - v1_sage * v1_sage.conjugate() - v2_sage * v2_sage.conjugate()

            # Embed remaining into Minkowski lattice type coordinates
            coefficients = list(K(remaining))
            coefficients += [0] * (4 - len(coefficients))
            for coefficient in coefficients:
                if coefficient.denominator() != 1:
                    raise ArithmeticError("Residual has nonintegral power-basis coefficients")
            remaining_coeffs = np.array([int(coefficient) for coefficient in coefficients], dtype=float)

            # Treat remaining as the first element of the pair (remaining, 0)
            remaining_pair_coeffs = np.concatenate([remaining_coeffs, np.zeros(4)])

            # Map into the Minkowski lattice coordinates
            remaining_y = B_T5 @ remaining_pair_coeffs

            # Extract the first and second embedding blocks
            rem_1_vec = P1 @ remaining_y
            rem_2_vec = P2 @ remaining_y
            rem_1 = rem_1_vec[0]
            rem_2 = rem_2_vec[0]

            if rem_1 < -TOL or rem_2 < -TOL:
                continue

            rem_1 = max(rem_1, 0.0)
            rem_2 = max(rem_2, 0.0)

            # For each viable v1,2 pair we look at viable v3,4 and then for each viable v3,4 check if there is viable v5
            for y34 in enumerate_ququint_t_candidates(B=B_T5, A=rem_1 + rem_2, P1=P1, P2=P2, initial =False, embed_1_bound=rem_1, embed_2_bound=rem_2):
                y34 = [int(value) for value in y34]

                v3_coeff = [value for value in y34[:4]]
                v4_coeff = [value for value in y34[4:8]]

                v3_sage = sum(ZZ(v3_coeff[k]) * OMEGA ** k for k in range(4))
                v4_sage = sum(ZZ(v4_coeff[k]) * OMEGA ** k for k in range(4))

                norm = remaining - v3_sage * v3_sage.conjugate() - v4_sage * v4_sage.conjugate()

                v5_sage = solve_ququint_t_norm(norm)

                if v5_sage is None: # viable v5 does not exist for these v1,2,3,4
                    continue

                if (v1_sage * v1_sage.conjugate() + v2_sage * v2_sage.conjugate() + v3_sage * v3_sage.conjugate()
                        + v4_sage * v4_sage.conjugate() + v5_sage * v5_sage.conjugate() != 5 ** f):
                    raise ArithmeticError("Exact normalization failed")

                v1 = complex(COMPLEX(v1_sage))
                v2 = complex(COMPLEX(v2_sage))
                v3 = complex(COMPLEX(v3_sage))
                v4 = complex(COMPLEX(v4_sage))
                v5 = complex(COMPLEX(v5_sage))

                v = (1 / (CHI ** f)) * np.array([v1, v2, v3, v4, v5])  # Make our unit vector v
                V = np.dot(X01, np.identity(5) - 2 * np.outer(v, np.conjugate(v)))  # Make our approximate matrix V
                
                if np.linalg.norm(V - Rz, 'fro') <= epsilon:  # Check if V within epsilon error of Rz
                    
                    exact_entries = [v1_sage, v2_sage, v3_sage, v4_sage, v5_sage]
                    reflection_cof = np.zeros((5, 5, 4), dtype=object, )
                    
                    for row in range(5): # Make our coefficient matrix
                        for column in range(5):
                            numerator_entry = (-2 * exact_entries[row] * exact_entries[column].conjugate())
                            
                            if row == column:
                                numerator_entry += 5 ** f
                            
                            coefficients = list(K(numerator_entry))
                            
                            # Adds back any ommitted trailing zero coefficients
                            coefficients += [0] * (4 - len(coefficients))
                            
                            for k in range(4):
                                coefficient = coefficients[k]
                                
                                if coefficient.denominator() != 1:
                                    raise ArithmeticError(f"Nonintegral reflection numerator coefficient: {coefficient}")
                                reflection_cof[row, column, k,] = int(coefficient)

                    # Left multiplication by X01 swaps rows 0 and 1.
                    V_cof = reflection_cof[[1, 0, 2, 3, 4], :, :]

                    return V, V_cof, f
        f += 1 # No viable V for current f - increase and try again
