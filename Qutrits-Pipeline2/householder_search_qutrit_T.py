'''
 This file implements the qutrit Householder Search algorithm given theta, epsilon error, and c
 defined by Gustafson et al.. It returns a matrix that approximates the rotation matrix defined by theta with epsilon
 precision, taking into account the contraction factor c.

 Date 25/07/2026
 @author Alana Bregman
'''

import math
import numpy as np
from enumerate_qutrit_T import enumerate_qutrit_T_candidates
from solve_qutrit_T_norm import solve_qutrit_T_norm
from sage.all import CyclotomicField, ComplexField, ZZ

# definitions
CHI = 1j*math.sqrt(3)
B_T3 = np.array([[1, math.cos(2 * math.pi / 9), math.cos(4 * math.pi / 9), math.cos(2 * math.pi / 3), math.cos(8 * math.pi / 9), math.cos(10 * math.pi / 9), 0, 0, 0, 0, 0, 0],
                 [0, math.sin(2*math.pi/9),math.sin(4*math.pi/9), math.sin(2*math.pi/3), math.sin(8*math.pi/9), math.sin(10*math.pi/9), 0,0,0,0,0,0],
                 [1, math.cos(4 * math.pi / 9), math.cos(8 * math.pi / 9), math.cos(4 * math.pi / 3),math.cos(16 * math.pi / 9), math.cos(2 * math.pi / 9), 0, 0, 0, 0, 0, 0],
                 [0, math.sin(4 * math.pi / 9), math.sin(8 * math.pi / 9), math.sin(4 * math.pi / 3),math.sin(16 * math.pi / 9), math.sin(2 * math.pi / 9), 0, 0, 0, 0, 0, 0],
                 [1, math.cos(8*math.pi/9),math.cos(16*math.pi/9), math.cos(8*math.pi/3), math.cos(14*math.pi/9), math.cos(4*math.pi/9), 0,0,0,0,0,0],
                 [0, math.sin(8*math.pi/9),math.sin(16*math.pi/9), math.sin(8*math.pi/3), math.sin(14*math.pi/9), math.sin(4*math.pi/9), 0,0,0,0,0,0],
                 [0,0,0,0,0,0, 1, math.cos(2*math.pi/9),math.cos(4*math.pi/9), math.cos(2*math.pi/3), math.cos(8*math.pi/9), math.cos(10*math.pi/9)],
                 [0,0,0,0,0,0, 0, math.sin(2*math.pi/9),math.sin(4*math.pi/9), math.sin(2*math.pi/3), math.sin(8*math.pi/9), math.sin(10*math.pi/9)],
                 [0, 0, 0, 0, 0, 0, 1, math.cos(4 * math.pi / 9), math.cos(8 * math.pi / 9), math.cos(4 * math.pi / 3),math.cos(16 * math.pi / 9), math.cos(2 * math.pi / 9)],
                 [0, 0, 0, 0, 0, 0, 0, math.sin(4 * math.pi / 9), math.sin(8 * math.pi / 9), math.sin(4 * math.pi / 3),math.sin(16 * math.pi / 9), math.sin(2 * math.pi / 9)],
                 [0, 0, 0, 0, 0, 0, 1, math.cos(8*math.pi/9),math.cos(16*math.pi/9), math.cos(8*math.pi/3), math.cos(14*math.pi/9), math.cos(4*math.pi/9)],
                 [0, 0, 0, 0, 0, 0, 0, math.sin(8*math.pi/9),math.sin(16*math.pi/9), math.sin(8*math.pi/3), math.sin(14*math.pi/9), math.sin(4*math.pi/9)]
                 ])
X01 = np.array([[0,1,0], [1,0,0], [0,0,1]],  dtype=complex)
K = CyclotomicField(9)
ZETA = K.gen()
complex_field = ComplexField(100)

def householder_search_qutrit_T(theta: float, epsilon: float, c: float):
    if not 0 < c <= 1:
        raise ValueError("c must satisfy 0 < c <= 1.")
    if epsilon <= 0:
        raise ValueError("Epsilon must be positive.")
    Rz = np.array([[np.exp((-1j)*theta/2), 0, 0], [0, np.exp((1j)*theta/2), 0], [0, 0, 1]])
    eps_prime = epsilon/(2*math.sqrt(2)*c) # consider contraction factor
    f = 0
    # gamma = math.pow(-1, math.ceil(f/2))*(chi**(f%2)), but we won't actually divide by it due to floating point error
    while True:
        sign = ((-1) ** math.ceil(f / 2))
        candidates = enumerate_qutrit_T_candidates(B_T3, theta / 2, eps_prime, f)
        for y in candidates:
            y = [int(value) for value in y]
            if f % 2 == 0:  # f even means gamma = -1 or 1, so only the sign changes when dividing by gamma
                v1_coeff = [value * sign for value in y[:6]]
                v2_coeff = [value * sign for value in y[6:12]]
            elif ((y[3] + y[0]) % 3 == 0 and (y[4] + y[1]) % 3 == 0 and (y[5] + y[2]) % 3 == 0
                  and (y[9] + y[6]) % 3 == 0 and (y[10] + y[7]) % 3 == 0 and (
                          y[11] + y[8]) % 3 == 0):  # means divisible by gamma = chi
                # Divide exactly by CHI in the cyclotomic-integer coefficient basis, avoiding floating point errors from division by sqrt(-3)
                v1_coeff = [0] * 6
                v2_coeff = [0] * 6
                for i in range(3):
                    v1_coeff[i] = sign * (2 * y[i + 3] - y[i]) // 3
                    v2_coeff[i] = sign * (2 * y[i + 9] - y[i + 6]) // 3
                for i in range(3):
                    v1_coeff[i + 3] = sign * (y[i + 3] - 2 * y[i]) // 3
                    v2_coeff[i + 3] = sign * (y[i + 9] - 2 * y[i + 6]) // 3
            else:
                continue
            v1_sage = sum(ZZ(v1_coeff[k]) * ZETA ** k for k in range(6))
            v2_sage = sum(ZZ(v2_coeff[k]) * ZETA ** k for k in range(6))
            v3_sage = solve_qutrit_T_norm(v1_sage, v2_sage, f)
            if v3_sage is None:
                continue
            if (v1_sage * v1_sage.conjugate() + v2_sage * v2_sage.conjugate() + v3_sage * v3_sage.conjugate() != 3 ** f):
                raise ArithmeticError("Exact normalization failed")

            v1 = complex(complex_field(v1_sage))
            v2 = complex(complex_field(v2_sage))
            v3 = complex(complex_field(v3_sage))

            v = (1 / (CHI ** f)) * np.array([v1, v2, v3])  # make our unit vector v
            V = np.dot(X01, np.identity(3) - 2 * np.outer(v, np.conjugate(v)))  # make our approximate matrix V
            if np.linalg.norm(V - Rz, 'fro') <= epsilon:  # check if V within epsilon error of Rz
                exact_entries = [v1_sage, v2_sage, v3_sage]
                reflection_cof = np.zeros((3, 3, 6), dtype=object, )
                for row in range(3):
                    for column in range(3):
                        numerator_entry = (-2 * exact_entries[row] * exact_entries[column].conjugate())
                        if row == column:
                            numerator_entry += 3 ** f
                        coefficients = list(K(numerator_entry))

                        # Adds back any ommitted trailing zeros
                        coefficients += [0] * (6 - len(coefficients))

                        for k in range(6):
                            coefficient = coefficients[k]
                            if coefficient.denominator() != 1:
                               raise ArithmeticError(f"Nonintegral reflection numerator coefficient: {coefficient}")
                            reflection_cof[row, column, k,] = int(coefficient)

                # Left multiplication by X01 swaps rows 0 and 1.
                V_cof = reflection_cof[[1, 0, 2], :, :]

                return V, V_cof, f
        f += 1 # no viable V for current f - increase and try again