'''
 This file implements the qutrit Householder Search algorithm given theta, epsilon error, and c
 defined by Gustafson et al.. It returns a matrix that approximates the rotation matrix defined by theta with epsilon
 precision, taking into account the contraction factor c.

 Date 25/07/2026
 @author Alana Bregman
'''

import math
import numpy as np
from enumerate_candidates import enumerate_candidates
from enumerate_T_candidates import enumerate_T_candidates
from solve_norm import solve_norm
from solve_T_norm import solve_T_norm
from sage.all import CyclotomicField, ComplexField, identity_matrix, matrix, vector, ZZ

# definitions
chi = 1j*math.sqrt(3)
B2 = np.array([[1, -1/2, 0, 0], [0, (math.sqrt(3))/2, 0, 0], [0,0, 1, -1/2], [0,0,0, (math.sqrt(3))/2]])
B_T = np.array([[1, math.cos(2*math.pi/9),math.cos(4*math.pi/9), math.cos(2*math.pi/3), math.cos(8*math.pi/9), math.cos(10*math.pi/9), 0,0,0,0,0,0],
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
w = np.exp(2*((math.pi*(1j))/3))
z = np.exp(2*((math.pi*(1j))/9))
X01 = np.array([[0,1,0], [1,0,0], [0,0,1]],  dtype=complex)

def householder_search(theta: float, epsilon: float, c: float, T: bool):
    if c>1 or c<=0:
        print("Illegal c value.")
        return None
    Rz = np.array([[np.exp((-1j)*theta/2), 0, 0], [0, np.exp((1j)*theta/2), 0], [0, 0, 1]])
    eps_prime = epsilon/(2*math.sqrt(2)*c) # consider contraction factor
    f = 0
    v_found = False
    # gamma = math.pow(-1, math.ceil(f/2))*(chi**(f%2)), but we won't actually divide by it due to floating point error
    while not v_found:
        sign = ((-1) ** math.ceil(f / 2))
        if not T:
            candidates = enumerate_candidates(theta/2, eps_prime, f)
            for y in candidates:
                # round the sums of elements of y to account for floating point error (because their sums are always integers)
                x = [int(round(y[0] + y[1])), int(round(2 * y[1])), int(round(y[2] + y[3])),
                     int(round(2 * y[3]))]  # a0, a1, b0, b1
                if f % 2 == 0:  # f even means gamma = -1 or
                    v1_a0 = sign * x[0]
                    v1_a1 = sign * x[1]
                    v2_b0 = sign * x[2]
                    v2_b1 = sign * x[3]
                elif ((x[0] + x[1]) % 3 == 0 and (
                        x[2] + x[3]) % 3 == 0):  # a0+a1 = 0 mod 3, means divisible by gamma = chi
                    # below is equivalent to dividing by gamma, but without possible floating point errors
                    v1_a0 = sign * (2 * x[1] - x[0]) // 3
                    v1_a1 = sign * (x[1] - 2 * x[0]) // 3
                    v2_b0 = sign * (2 * x[3] - x[2]) // 3
                    v2_b1 = sign * (x[3] - 2 * x[2]) // 3
                else:
                    continue
                v1 = v1_a0 + v1_a1 * w
                v2 = v2_b0 + v2_b1 * w
                norm = 3 ** f - v1_a0 ** 2 + v1_a0 * v1_a1 - v1_a1 ** 2 - v2_b0 ** 2 + v2_b0 * v2_b1 - v2_b1 ** 2  # 3^f - norms of v1 and v2
                v3 = solve_norm(norm)
                if v3 is not None:  # viable v3 with norm equal to norm variable exists
                    v3_c0 = int(v3[0])
                    v3_c1 = int(v3[1])
                    v3 = v3_c0 + v3_c1 * w
                    v = (1 / (chi ** f)) * np.array([v1, v2, v3])  # make our unit vector v
                    V = np.dot(X01, np.identity(3) - 2 * np.outer(v, np.conjugate(v)))  # make our approximate matrix V
                    if np.linalg.norm(V - Rz, 'fro') <= epsilon:  # check if V within epsilon error of Rz
                        vvdag_cof = np.array(  # coefficients of v_vdagger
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
                        # coefficients after multiplying by X01
                        V_cof = reflection_cof[[1, 0, 2], :, :]
                        return V, V_cof, f  # V approximates Rz - return coefficients! (And f)
        else:
            candidates = enumerate_T_candidates(B_T, theta / 2, eps_prime, f)
            for y in candidates:
                if f % 2 == 0:  # f even means gamma = -1 or
                    v1_coeff = [int(value) * sign for value in y[:6]]
                    v2_coeff = [int(value) * sign for value in y[6:12]]
                elif ((y[3] + y[0]) % 3 == 0 and (y[4] + y[1]) % 3 == 0 and (y[5] + y[2]) % 3 == 0
                      and (y[9] + y[6]) % 3 == 0 and (y[10] + y[7]) % 3 == 0 and (y[11] + y[8]) % 3 == 0):  # means divisible by gamma = chi
                    # below is equivalent to dividing by gamma, but without possible floating point errors
                    v1_coeff = np.zeros(6)
                    v2_coeff = np.zeros(6)
                    for i in range(3):
                        v1_coeff[i] = sign * (2*y[i+3] - y[i]) // 3
                        v2_coeff[i] = sign * (2 * y[i + 9] - y[i + 6]) // 3
                    for i in range(3):
                        v1_coeff[i+3] = sign * (y[i+3] - 2*y[i]) // 3
                        v2_coeff[i] = sign * (y[i + 9] - 2 * y[i + 6]) // 3
                else:
                    continue

                K = CyclotomicField(9)
                zeta = K.gen()
                v1_sage = sum(ZZ(v1_coeff[k]) * zeta ** k for k in range(6))
                v2_sage = sum(ZZ(v2_coeff[k]) * zeta ** k for k in range(6))
                v3_sage = solve_T_norm(v1_sage, v2_sage, f)
                if v3_sage is None:
                    continue
                if (v1_sage * v1_sage.conjugate()+ v2_sage * v2_sage.conjugate()+ v3_sage * v3_sage.conjugate() != 3 ** f):
                    raise ArithmeticError("Exact normalisation failed")
                complex_field = ComplexField(100)

                v1 = complex(complex_field(v1_sage))
                v2 = complex(complex_field(v2_sage))
                v3 = complex(complex_field(v3_sage))

                v = (1 / (chi ** f)) * np.array([v1, v2, v3])  # make our unit vector v
                V = np.dot(X01, np.identity(3) - 2 * np.outer(v, np.conjugate(v)))  # make our approximate matrix V
                if np.linalg.norm(V - Rz, 'fro') <= epsilon:  # check if V within epsilon error of Rz
                    exact_entries = [v1_sage, v2_sage, v3_sage]
                    reflection_cof = np.zeros((3, 3, 6),dtype=object,)
                    for row in range(3):
                        for column in range(3):
                            numerator_entry = (-2 * exact_entries[row]* exact_entries[column].conjugate())
                            if row == column:
                                numerator_entry += 3 ** f
                            coefficients = list(K(numerator_entry))

                            # Adds back any ommitted trailing zeros
                            coefficients += [0] * (6 - len(coefficients))

                            for k in range(6):
                                coefficient = coefficients[k]
                                if coefficient.denominator() != 1:
                                    raise ArithmeticError("Nonintegral reflection numerator "f"coefficient: {coefficient}")
                                reflection_cof[row,column,k,] = int(coefficient)

                    # Left multiplication by X01 swaps rows 0 and 1.
                    V_cof = reflection_cof[[1, 0, 2], :, :]

                    return V, V_cof, f


        f += 1 # no viable V for current f - increase and try again
