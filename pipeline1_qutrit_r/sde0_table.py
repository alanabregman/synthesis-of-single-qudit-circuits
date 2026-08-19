'''this file is used to build the sde=0 table for lookup at the end of the (C+R) exact synthesis algorithm. it is implemented in a way such 
that the lookup word will contain at most one R gate'''

import pickle
import os
from collections import deque
from instantiations import IDENTITY, H2, X, Z, R_gate, mult2, D_gate

CACHE_PATH = "t_d_cache.pkl"

def build_T_D():
    T_D = {IDENTITY: []}
    queue = deque([IDENTITY])
    generators = [(("H2"), H2), #X_01
                  (("X", 1), X), #X 3 level "shift"
                  (("Z"), Z), #D(0,1,2) "clock"
                  (("R"), R_gate(1)), 
                  (("D",1,0,0), D_gate(1,0,0))]
    while queue:
        M = queue.popleft()
        word_so_far = T_D[M]
        for name, G in generators:
            new_M = mult2(M, G)
            if new_M not in T_D:
                T_D[new_M] = word_so_far + [name]
                queue.append(new_M)
    return T_D

def load_T_D():
    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH, "rb") as f:
            return pickle.load(f)
    T_D = build_T_D()
    with open(CACHE_PATH, "wb") as f:
        pickle.dump(T_D, f)
    return T_D

T_D = load_T_D()
