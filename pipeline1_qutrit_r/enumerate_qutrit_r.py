'''
 This file implements the method of lattice point enumeration for a given theta, epsilon error, and f
 defined by Gustafson et al. (2025). Geometrically, it yields lattice points inside a hypersphere and 
 above a hyperplane defined by the given theta, epsilon, and f parameters.
'''

import math

TOL = 1e-12  # Used to check if a radicand is actually negative or there's just floating point error

def enumerate_qutrit_r_candidates(theta, epsilon, f: int):
    """ Enumerate candidate coefficient vectors within bounds defined by given parameters.
    Yield valid candidate pairs as they are checked.
    """
    
    r1 = 3**(math.ceil(f/2))*(1-(epsilon**2)/2)
    r2 = 3**math.ceil(f/2)
    
    # Our first bound is on q2; this doesn't depend on other p and q values
    q2 = 0.5 * math.ceil((-2)*math.sqrt((r2**2-r1**2)/3) - TOL)
    while q2 <= 0.5*math.floor(2*(math.sqrt(r2**2-r1**2)/3) + TOL):
        rad = r2**2 - r1**2 - 3*q2**2
        
        if rad < -1*TOL: # If the radicand is negative then this q2 isn't valid (p and q aren't imaginary)
            q2 += 1/2
            continue
        rad = max(rad, 0)

        p2 = 0.5 * math.ceil((2)*((1/math.sqrt(2))*(-r1 - math.sqrt(rad))) - TOL) # depends on q2
        
        while p2 <= 0.5*math.floor((2)*((1/math.sqrt(2))*(-r1 + math.sqrt(rad))) + TOL):
            lam1 = math.sqrt(2)*r1 + p2
            lam2sqrd = r2**2-3*q2**2-p2**2
            rad2 = lam2sqrd - lam1**2
            
            if rad2 < -1*TOL: # Again, if the radicand is negative then this p2 is not valid
                p2 += 1/2
                continue
            
            rad2 = max(rad2, 0)
            
            # If cos is negative then the bounds flip
            q1_bound_1 = (lam1*math.sin(theta)-math.sqrt(rad2)*math.cos(theta))/math.sqrt(3)
            q1_bound_2 = (lam1*math.sin(theta)+math.sqrt(rad2)*math.cos(theta))/math.sqrt(3)

            q1 = 0.5*math.ceil(2 * min(q1_bound_1, q1_bound_2) - TOL)
            while q1 <= 0.5*math.floor(2*max(q1_bound_1, q1_bound_2) + TOL):
                rad3 = lam2sqrd - 3*q1**2
                
                if rad3 < -1 * TOL: # Same idea
                    q1 += 1/2
                    continue
                
                rad3 = max(rad3, 0)
                
                if math.cos(theta) > TOL:
                    p1 = 0.5 * math.ceil(2 * max(-1*math.sqrt(rad3), (lam1-math.sqrt(3)*q1*math.sin(theta))/math.cos(theta)) - TOL) # depends on q1
                    
                    while p1 <= 0.5*math.floor(2*(math.sqrt(rad3)) + TOL):
                        
                        # Check if pi+qi are integers within floating point error
                        if math.isclose(p1 + q1, round(p1 + q1), abs_tol=1e-10) and math.isclose(p2 + q2, round(p2 + q2), abs_tol=1e-10):
                            yield [p1, q1, p2, q2]

                        p1 += 1/2
                
                elif math.cos(theta) < -TOL: # Inequality changes directions when dividing by a negative number
                    p1 = 0.5 * math.ceil(-2*math.sqrt(rad3) - TOL)
                    
                    while p1 <= 0.5*math.floor(2 * min(math.sqrt(rad3), (lam1-math.sqrt(3)*q1*math.sin(theta))/math.cos(theta)) + TOL):
                        
                        # Check if pi+qi are integers within floating point error
                        if math.isclose(p1 + q1, round(p1 + q1), abs_tol=1e-10) and math.isclose(p2 + q2, round(p2 + q2), abs_tol=1e-10):
                            yield [p1, q1, p2, q2]

                        p1 += 1/2
                
                else: # cos = 0, cannot divide by 0, inequality doesn't depend on p1, so all p1 within norm range work or none work
                    if math.sqrt(3)*q1*math.sin(theta) >= lam1 - TOL: # Dictates whether all p1 or no p1 work
                        p1 = 0.5 * math.ceil(-2*math.sqrt(rad3)- TOL) 
                        
                        while p1 <= 0.5*math.floor(2*math.sqrt(rad3) + TOL):
                            
                            if math.isclose(p1 + q1, round(p1 + q1), abs_tol=1e-10) and math.isclose(p2 + q2, round(p2 + q2), abs_tol=1e-10):
                                yield [p1, q1, p2, q2]

                            p1 += 1 / 2
                q1 += 1/2
            p2 += 1/2
        q2 += 1/2
    return
