# def decomposition(V):
#     """Takes V in U(3,R_3,chi) and returns decomposition into (C+R)3 gates"""
# v = topleft(V)
# S = []
# s = sde(v)

# while s > 0:
#     state = False
#     for a,b,c,d,e in product(range(3),range(3),range(3),range(3),range(2)):
#       cand_V = mult([H,D(a,b,c),R(e),X(d),V])
#       v_cand = topleft(cand_V)
#   
#       if sde(v_cand) == s-1:
#           S.extend([X(-d),R(-e),D(-1),H])
#           V = cand_V
#           v = v_cand
#           s = sde(v)
#           break
#     else:
#        raise RuntimeError(f"No reducing gate found at sde={s}")
#
#     if C == V:
#       S.extend(gates)
#       break
# else:
#   raise KeyError("V has sde 0 but not found in T_D")    

# return S

from itertools import product

from instantiations import (Omega3,
    H, mult, topleft, f_of,
    D_gate, R_gate, X_gate, to_key
)
from clifford_table import T_D

# create a converter that accesses the list of outputs from householder and grabs the coefficient matrix

def converter(V_cof, f):
    """acts on V_cof and f and returns the exact matrix V as an Omega3 Object"""

    V = tuple(
        tuple(
            Omega3(entry[0] - entry[2], entry[1] - entry[2], 2 * f).reduce()
            for entry in row
        )
        for row in V_cof
    )
    return V
            
def CR_decomposition(V):
    """Takes V in U(3,R_3,chi) and returns decomposition into (C+R)3 gates"""

    # V = converter(V)

    v = topleft(V)
    S_out = []
    f = f_of(v)
    R_count_body = 0
    R_count_tail = 0

    while f > 0:
        for a,b,c,d,e in product(range(3),range(3),range(3),range(3), range(2)):
           cand_V = mult([H, D_gate(a,b,c), R_gate(e), X_gate(d),V])
           v_cand = topleft(cand_V)

           if f_of(v_cand) == f-1:
            if d != 0:
                S_out.append(("X", (3-d)%3))
            if e != 0:
                R_count_body += 1
                S_out.append(("R"))  
            S_out.append(("D", (3-a)%3 , (3-b)%3, (3-c)%3))
            S_out.append(("H3"))

            V = cand_V
            v = v_cand
            f = f_of(v)
            break
           
        else:
            raise RuntimeError(f"No reducing gate found at f={f}")
    # print(V)
    key = to_key(V)
    # print(key)
    if key not in T_D:
        raise KeyError("V has f=0 but not found in T_D")
    for name in T_D[key]:
        if name == "R":
            R_count_tail += 1
        S_out.append(name)

    return S_out, R_count_body, R_count_tail 
