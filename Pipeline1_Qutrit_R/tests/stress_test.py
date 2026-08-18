'''This file implements a round-trip decomposition stress-test on the (C+R) exact synthesis algorithm to verify ouputs match inputs.
one can change input wordlength and call the function appropriately to verify instantiations are also correct'''


from qutrit_r_exact_synthesis import decomposition
from instantiations import Omega3
from instantiations import (
    H, S, mult, mult2, topleft, f_of,
    D_gate, R_gate, X_gate, D_inverse, IDENTITY,
    H2, X, Z, H3
)
from clifford_table import T_D
#testing!
import random
# round trip decompose test


def decomposition_round_trip():
#generate some random V out of the gate set
    a = random.randint(0,2)
    b = random.randint(0,2)
    c = random.randint(0,2)
    d = random.randint(0,2)
    gates = [H, S, H2, X, Z, R_gate(1), H3, D_gate(a,b,c), X_gate(d)]
    wordlength = 5
    word = []
    for i in range(wordlength):
        word.append(gates[random.randint(0,8)])
    V = mult(word)
    # print(V)

    dec = decomposition(V)
    name_list = dec[0] #list of names, not gates

    gate_list = []

    for name in name_list:
        gate_name = name[0]
        if gate_name == "D":
            a0 = name[1]
            b0 = name[2]
            c0 = name[3]
            gate_list.append(D_gate(a0,b0,c0))
        elif gate_name == "H":
            if name[1] == "2":
                gate_list.append(H2)
            elif name[1] == "3":
                gate_list.append(H3)
        elif gate_name == "R":
            gate_list.append(R_gate(1))   
        elif gate_name == "X":
            d0 = name[1]
            gate_list.append(X_gate(d0))
        elif gate_name == "Z":
            gate_list.append(Z)


    V0 = mult(gate_list)
    # print("name list length:", len(name_list))
    # print("gate list length:",len(gate_list))

    assert V == V0, "round trip failed :("
    print("round trip passed!")

    #check R counts still match

    # R_count_names = 0
    # for i in name_list:
    #     if i == "R":
    #         R_count_names +=1
    # print(R_count_names)
    # print(dec[1])
    # print(name_list)
    # assert R_count_names == dec[1]


# decomposition_round_trip()


    


# more tests
#Y = XR
# Y = ((Omega3(0,0,0), Omega3(0,0,0), Omega3(-1,0,0)),
#     (Omega3(1,0,0), Omega3(0,0,0), Omega3(0,0,0)),
#     (Omega3(0,0,0), Omega3(1,0,0), Omega3(0,0,0))
#      )
