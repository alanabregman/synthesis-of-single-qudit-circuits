from qutrit_exact_synthesisR import decomposition
from instantiations import Omega3
from instantiations import (
    H, S, mult, mult2, topleft, f_of,
    D_gate, R_gate, X_gate, D_inverse, IDENTITY,
    H2, X, Z, H3
)
from clifford_table import T_D
#testing!

# round trip decompose test
def decompose_self_test():
    import random
    random.seed(0)

    gates = {
        "H": H,
        "S": S,
        "X1": X_gate(1),
        "D_test": D_gate(2, 1, 0),
        "R1": R_gate(1),
    }
    word = [random.choice(list(gates.values())) for _ in range(6)]
    V = mult(word)

    S_out = decomposition(V)
    print("decomposed into", len(S_out), "gates:", S_out)

    # replay S_out and check we recover V
    lookup = {
        "H": H, "S": S,
        "D_inv": None,   # needs params, handled specially below
        "X": None,       # needs params
        "R": None,       # needs params
    }
    
    rebuilt = IDENTITY
    for entry in S_out:
        name = entry[0]
        if name == "H":
            gate = H
        elif name == "S":
            gate = S
        elif name == "H2":
            gate = H2
        elif name == "H_inv":
            gate = H3
        elif name == "Z":
            gate = Z
        elif name == "D100":
            gate = D_gate(1, 0, 0)
        elif name == "X" and len(entry) == 1:
            gate = X
        elif name == "R" and len(entry) == 1:
            gate = R_gate(1)
        elif name == "X":
            gate = X_gate(entry[1])
        elif name == "R":
            gate = R_gate(entry[1])
        elif name == "D_inv":
            gate = D_inverse(entry[1], entry[2], entry[3])
        else:
            raise ValueError(f"unknown gate entry in S_out: {entry}")
        rebuilt = mult2(rebuilt, gate)   

    assert rebuilt == V, "decompose round-trip failed!"
    print("decompose round trip check passed")

#more tests
#Y = XR
Y = ((Omega3(0,0,0), Omega3(0,0,0), Omega3(-1,0,0)),
    (Omega3(1,0,0), Omega3(0,0,0), Omega3(0,0,0)),
    (Omega3(0,0,0), Omega3(1,0,0), Omega3(0,0,0))
     )

print(decomposition(Y))