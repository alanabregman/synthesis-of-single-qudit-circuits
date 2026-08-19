'''
 This file implements the qutrit norm solving algorithm to find a desired norm in the third cyclotomic ring
 which was defined by Gustafson et al. (2025).
 It returns the Eisenstein integer which has the input norm, if it exists.
'''

import math
import numpy as np

def solve_qutrit_r_norm(norm):
    """
    Solves for possible v3 in the third cyclotomic ring with given norm
    :param norm: target norm
    :return: v3 in the third cyclotomic ring with target norm, or None
    """
    
    if norm < 0:
        return None
    q = 0

    while q <= 0.5*math.floor(2*math.sqrt(norm/3)): # Search within bounds derived in Gustafson et al. (2025)
        rad = norm - 3*q**2

        if rad < -1e-12: # Make sure the radicand isn't negative, within floating point error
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
