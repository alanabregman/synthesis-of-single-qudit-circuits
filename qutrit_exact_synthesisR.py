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
    H, S, mult, mult2, topleft, f_of,
    D_gate, R_gate, X_gate, D_inverse, IDENTITY,
    H2, X, Z, H3
)
from clifford_table import T_D

# create a converter that accesses the list of outputs from householder and grabs the coefficient matrix

def converter(result):
    V_cof = result[1]
    f = result[2]
    V = tuple(
        tuple(
            Omega3(entry[0] - entry[2], entry[1] - entry[2], 2 * f).reduce()
            for entry in row
        )
        for row in V_cof
    )
    return V

def decomposition(V):
    """Takes V in U(3,R_3,chi) and returns decomposition into (C+R)3 gates"""
    v = topleft(V)
    S_out = []
    f = f_of(v)

    while f > 0:
        for a,b,c,d,e in product(range(3),range(3),range(3),range(3), range(2)):
           cand_V = mult([H, D_gate(a,b,c), R_gate(e), X_gate(d),V])
           v_cand = topleft(cand_V)

           if f_of(v_cand) == f-1:
               S_out.append(("X",(-d) % 3))
               S_out.append(("R", e))
               S_out.append(("D_inv", a, b, c))
               S_out.append(("H_inv",))

               V = cand_V
               v = v_cand
               f = f_of(v)
               break
        else:
            raise RuntimeError(f"No reducing gate found at f={f}")

    if V not in T_D:
        raise KeyError("V has f=0 but not found in T_D")
    for name in T_D[V]:
        S_out.append((name,))

    return S_out                
