'''
 This file implements a ququint Householder Search algorithm given theta, epsilon error, and c based on the
 generalisation of the qutrit Householder Search Algorithm defined by Gustafson et al.
 It returns a matrix that approximates the rotation matrix defined by theta with epsilon
 precision, taking into account the contraction factor c.

 Date 25/07/2026
 @author Alana Bregman
'''

import math
import numpy as np
from enumerate_ququint_candidates import enumerate_ququint_candidates
from solve_ququint_norm import solve_ququint_norm
from sage.all import CyclotomicField, ComplexField, identity_matrix, matrix, vector, ZZ

# definitions
chi = math.sqrt(5)
B2 = np.array([[1, math.cos(2*math.pi/5), math.cos(4*math.pi/5), math.cos(6*math.pi/5), 0, 0, 0, 0],
               [0, math.sin(2*math.pi/5), math.sin(4*math.pi/5), math.sin(6*math.pi/5), 0, 0, 0, 0],
               [1, math.cos(4*math.pi/5), math.cos(8*math.pi/5), math.cos(2*math.pi/5), 0, 0, 0, 0],
               [0, math.sin(4*math.pi/5), math.sin(8*math.pi/5), math.sin(2*math.pi/5), 0, 0, 0, 0],
               [0, 0, 0, 0, 1, math.cos(2*math.pi/5), math.cos(4*math.pi/5), math.cos(6*math.pi/5)],
               [0, 0, 0, 0, 0, math.sin(2*math.pi/5), math.sin(4*math.pi/5), math.sin(6*math.pi/5)],
               [0, 0, 0, 0, 1, math.cos(4 * math.pi / 5), math.cos(8 * math.pi / 5), math.cos(2 * math.pi / 5)],
               [ 0, 0, 0, 0, 0, math.sin(4 * math.pi / 5), math.sin(8 * math.pi / 5), math.sin(2 * math.pi / 5)]
               ])
w = np.exp(2*((math.pi*(1j))/5))
X01 = np.array([[0,1,0,0,0], [1,0,0,0,0], [0,0,1,0,0], [0,0,0,1,0], [0,0,0,0,1]],  dtype=complex)

def householder_search_ququints(theta: float, epsilon: float, c: float):
    if c>1 or c<=0:
        print("Illegal c value.")
        return None
    Rz = np.array([[np.exp((-1j)*theta/2), 0, 0, 0, 0], [0, np.exp((1j)*theta/2), 0, 0, 0], [0, 0, 1, 0, 0], [0,0,0,1,0], [0,0,0,0,1]])
    eps_prime = epsilon/(2*math.sqrt(2)*c) # consider contraction factor
    f = 0
    v_found = False
    complex_field = ComplexField(100)
    K = CyclotomicField(5)
    F, F_to_K = K.maximal_totally_real_subfield()
    zeta = K.gen()
    # gamma = chi**(f%2), but we won't actually divide by it due to floating point error
    while not v_found:
        r2 = 5 ** (math.ceil(f / 2))
        for y in enumerate_ququint_candidates(B2, 2*r2**2, True, r2**2, r2**2, theta/2, eps_prime, f):
            if f % 2 == 0:  # f even means gamma = 1
                v1_coeff = [int(value) for value in y[:4]]
                v2_coeff = [int(value) for value in y[4:8]]
            elif ((2*y[1] - y[0] - 2*y[3]) % 5 == 0 and (2*y[2] + y[1] - 2*y[3]) % 5 == 0
            and (2*y[1] + y[2] - 2*y[0]) % 5 == 0 and (2*y[2] - y[3] - 2*y[0]) % 5 == 0
            and (2*y[5] - y[4] - 2*y[7]) % 5 == 0 and (2*y[6] + y[5] - 2*y[7]) % 5 == 0
            and (2*y[5] + y[6] - 2*y[4]) % 5 == 0 and (2*y[6] - y[7] - 2*y[4]) % 5 == 0):  # means divisible by gamma = chi
                # below is equivalent to dividing by gamma, but without possible floating point errors
                v1_coeff = np.zeros(4)
                v2_coeff = np.zeros(4)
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
            v1_sage = sum(ZZ(v1_coeff[k]) * zeta ** k for k in range(4))
            v2_sage = sum(ZZ(v2_coeff[k]) * zeta ** k for k in range(4))
            remaining = 5**f - v1_sage * v1_sage.conjugate() - v2_sage * v2_sage.conjugate()
            remaining_F = F_to_K.preimage(remaining)
            real_places = F.real_embeddings(prec=100)
            rem_1 = float(real_places[0](remaining_F))
            rem_2 = float(real_places[1](remaining_F))
            tol = 1e-12
            if rem_1 < -tol or rem_2 < -tol:
                continue
            rem_1 = max(rem_1, 0.0)
            rem_2 = max(rem_2, 0.0)
            # For each viable v1,2 pair we look at viable v3,4 and then for each viable v3,4 check if viable v5
            for y34 in enumerate_ququint_candidates(B=B2, A=rem_1 + rem_2, initial =False,embed_1_bound=rem_1,embed_2_bound=rem_2,):
                v3_coeff = [int(value) for value in y34[:4]]
                v4_coeff = [int(value) for value in y34[4:8]]
                v3_sage = sum(ZZ(v3_coeff[k]) * zeta ** k for k in range(4))
                v4_sage = sum(ZZ(v4_coeff[k]) * zeta ** k for k in range(4))
                norm = remaining - v3_sage * v3_sage.conjugate() - v4_sage * v4_sage.conjugate()
                v5_sage = solve_ququint_norm(norm)
                if v5_sage is None: # viable v5 does not exist for these v1,2,3,4
                    continue
                if (v1_sage * v1_sage.conjugate() + v2_sage * v2_sage.conjugate() + v3_sage * v3_sage.conjugate()
                        + v4_sage * v4_sage.conjugate() + v5_sage * v5_sage.conjugate() != 5 ** f):
                    raise ArithmeticError("Exact normalisation failed")

                v1 = complex(complex_field(v1_sage))
                v2 = complex(complex_field(v2_sage))
                v3 = complex(complex_field(v3_sage))
                v4 = complex(complex_field(v4_sage))
                v5 = complex(complex_field(v5_sage))

                v = (1 / (chi ** f)) * np.array([v1, v2, v3, v4, v5])  # make our unit vector v
                V = np.dot(X01, np.identity(5) - 2 * np.outer(v, np.conjugate(v)))  # make our approximate matrix V
                if np.linalg.norm(V - Rz, 'fro') <= epsilon:  # check if V within epsilon error of Rz
                    exact_entries = [v1_sage, v2_sage, v3_sage, v4_sage, v5_sage]
                    reflection_cof = np.zeros((5, 5, 4), dtype=object, )
                    for row in range(5): # make our coefficient matrix
                        for column in range(5):
                            numerator_entry = (-2 * exact_entries[row] * exact_entries[column].conjugate())
                            if row == column:
                                numerator_entry += 5 ** f
                            coefficients = list(K(numerator_entry))

                            # Adds back any ommitted trailing zeros
                            coefficients += [0] * (4 - len(coefficients))

                            for k in range(4):
                                coefficient = coefficients[k]
                                if coefficient.denominator() != 1:
                                    raise ArithmeticError(
                                        "Nonintegral reflection numerator "f"coefficient: {coefficient}")
                                reflection_cof[row, column, k,] = int(coefficient)

                    # Left multiplication by X01 swaps rows 0 and 1.
                    V_cof = reflection_cof[[1, 0, 2, 3, 4], :, :]

                    return V, V_cof, f
        f += 1 # no viable V for current f - increase and try again
