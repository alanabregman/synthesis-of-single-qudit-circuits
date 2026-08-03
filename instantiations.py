# contains instantiations of gates, data class Omega3 to allow aritmetic with ring elements
# contains self tests to test identities from Gustafson 2025 (Eqn. 9, 10)




from dataclasses import dataclass



#==========================================================================#

#general arithmetic functions

def topleft(M):
    """returns first entry of a 3x3 matrix M"""
    return M[0][0]

def mult2(A, B):
    """Multiply two 3x3 matrices together."""
    result = []
    for i in range(3):
        row = []
        for j in range(3):
            entry = A[i][0] * B[0][j] + A[i][1] * B[1][j] + A[i][2] * B[2][j]
            row.append(entry)
        result.append(row)
    return tuple(tuple(r) for r in result)

def mult(matrices):
    """Multiply a list of 3x3 matrices together"""
    result = matrices[0]
    for M in matrices[1:]:
        result = mult2(result,M)
    return result

def times_chi(a, b):
    """Multiply (a + b*omega) by chi = 1 - omega."""
    return a + b, 2*b - a


#class to simplify, add, multiply individual ring elements

@dataclass(frozen=True)
class Omega3:
    a: int
    b: int
    f: int 
    #element (a+bw)/(1-w)^f

    def reduce(self):
        a,b,f = self.a, self.b, self.f
        while f>0 and (a+b) % 3 == 0:
            a, b = (2*a - b) // 3, (a + b) // 3
            f -= 1
        return Omega3(a,b,f)

    def sde(self):
        """smallest f such that self * chi^f is integral."""
        return self.reduce().f

    def __add__(self, other):
        a1, b1, f1 = self.a, self.b, self.f
        a2, b2, f2 = other.a, other.b, other.f
        while f1 < f2:
            a1, b1 = times_chi(a1,b1)
            f1 += 1
        while f2 < f1:
            a2, b2 = times_chi(a2,b2)
            f2 += 1
        return Omega3(a1 + a2, b1 + b2, f1).reduce()

    def __mul__(self, other):
        a1, b1, f1 = self.a, self.b, self.f
        a2, b2, f2 = other.a, other.b, other.f
        a3 = a1*a2 - b1*b2
        b3 = a1*b2 + a2*b1 - b1*b2
        f3 = f1 + f2
        return Omega3(a3, b3, f3).reduce()

def f_of(u): 
    """calculates sde without needing dot method"""
    return u.sde()


#gate constructions

#constants:
ZERO = Omega3(0,0,0)
ONE = Omega3(1,0,0)
NEG_ONE = Omega3(-1,0,0)
OMEGA = Omega3(0,1,0) #just omega

#powers of omega

def omega_pow(n):
    """omega^n for any int n, reduces mod 3"""
    n %= 3
    if n==0:
        return ONE
    if n==1:
        return OMEGA
    return OMEGA * OMEGA

#diagonal matrix shape

def diag3(d0,d1,d2):
    """builds a 3x3 diagonal matrix from the omega3 entries"""
    return ( 
        (d0, ZERO, ZERO),
        (ZERO, d1, ZERO),
        (ZERO,ZERO,d2),
    )

#gates

IDENTITY = diag3(ONE,ONE,ONE)

def D_gate(a,b,c):
    """D(a,b,c) = diag(w^a, w^b, w^c)"""
    return diag3(omega_pow(a),omega_pow(b),omega_pow(c))

def R_gate(eps):
    """R^eps: identity if eps==0, else diag(1,1,-1)"""
    if eps == 0:
        return IDENTITY
    return diag3(ONE,ONE,NEG_ONE)

def S_gate():
    """S = diag(1,w,1)"""
    return diag3(ONE,OMEGA,ONE)

def X_gate(delta):
    """X^delta, cyclic shift gate w/delta in {0,1,2}"""
    X_base = (
        (ZERO, ZERO, ONE),
        (ONE, ZERO, ZERO),
        (ZERO, ONE, ZERO),
    )
    result = IDENTITY

    for _ in range(delta % 3):
        result = mult2(result, X_base)
    return result

Z = D_gate(0,1,2)

H_PREFACTOR = Omega3(-1, -1, 1)

def H_gate():
    """H = -1/chi * Vandermonde(w)"""
    w = OMEGA
    w2 = OMEGA * OMEGA
    V = (
        (ONE, ONE, ONE),
        (ONE, w, w2),
        (ONE, w2, w),
    )
    return tuple(
        tuple(H_PREFACTOR * entry for entry in row)
        for row in V
    )

def H_self_test(): #check the H gate has order 4
    H = H_gate()
    H2 = mult2(H,H)
    H4 = mult2(H2, H2)
    print(H4)

def D_inverse(a,b,c):
    return D_gate((-a)%3, (-b)%3, (-c)%3)

#powers of gates
#H
H = H_gate()
H2 = mult2(H,H)
H3 = mult2(H2, H) #H_dagger

#S
S = S_gate()
S2 = mult2(S,S)

#two level rotations
X_12 = H2
X_01 = mult([H, S2, H2, S, H3])

#X gate
X = X_gate(1)

#checking identities from the paper to make sure instantiations r correct
def X_self_test():
    X_word = mult([H3,S,H2,S2,H3])
    X_direct = X

    assert X_word == X_direct, "Eq. 9 doesn't match definition"
    print("X check passed")

def D_121_self_test():
    D_121_word = mult([X_01, S,X, S, X_12,S2])
    D_121_direct = D_gate(1,2,1)

    assert D_121_word == D_121_direct, "Eq. 10 doesn't match defintion"
    print("D_121 check passed")

def D_inv_self_test():
    D_inv = D_inverse(1,2,1)
    D = D_gate(1,2,1)
    I = mult2(D_inv, D)

    assert I == IDENTITY, "D_inverse is not an inverse!"
    print("D_inv check passed")

def omega3_self_test(): #check if reducing works to get 1/1
    chi = Omega3(1,2,0)
    one = Omega3(1, 0, 0)
    assert (chi * one).reduce() == chi.reduce()
    assert chi.sde() == 0
    reduced = Omega3(1,2,1).reduce()
    print(reduced)

def Z_self_test():
    Z2 = mult2(Z,Z)
    Z3 = mult2(Z2, Z)
    assert Z3 == IDENTITY, "wrong Z"
    print("passed")

#stuff for T_D
def to_key(M):
    """Canonical hashable form of a matrix, for use as a T_D key."""
    return tuple(tuple(row) for row in M)
