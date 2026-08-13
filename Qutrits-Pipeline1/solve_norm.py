'''
 This file implements the qutrit norm solving algorithm given a desired norm defined by Gustafson et al.
 It returns the eisenstein integer which has the input norm, if it exists.

 Date 25/07/2026
 @author Alana Bregman
'''

import math
import numpy as np

w = np.exp(2*math.pi*(1j)/3)

def solve_norm(norm):
    if norm < 0:
        return None
    q = 0
    while q <= 0.5*math.floor(2*math.sqrt(norm/3)):
        rad = norm - 3*q**2
        if rad < -1e-12: # make sure the radicand isn't negative, within floating point error
            q += 1/2
            continue
        p = math.sqrt(max(rad, 0))
        # Check if p +- q are integers within floating point error
         if math.isclose(q+p, round(q+p), abs_tol=1e-10):
            return np.array([int(round(p + q)), int(round(2*q))], dtype=int)
        elif math.isclose(q-p, round(q-p), abs_tol=1e-10):
            return np.array([int(round(q-p)), int(round(2*q))], dtype=int)
        q += 1/2
    return None
