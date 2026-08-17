"""
Sawicki-Karnas universality check for S = {X, Z, F, Rz^(0,1)(theta)} in SU(5)
================================================================================

This implements STEP 1 of the algorithm from Sawicki & Karnas,
"Criteria for universality of quantum gates" (arXiv:1610.00547):

  Step 1: Build the adjoint representation Ad_U for every gate U in S,
          stack them into the matrix M_S (their eq. 10), and check that
          the kernel of M_S is exactly 1-dimensional. This is the
          NECESSARY condition for universality (their Lemma 2):
          nothing but scalar multiples of the identity can commute with
          Ad_U for every U in S.

Step 2 (Theorem 1) is not computed here -- it's a spectrum check, and for
our Rz^(0,1)(theta) gate it's satisfied "for free" whenever theta/pi is
irrational, since the paper's "exceptional spectra" are always finite-order
roots of unity (rational multiples of pi). See the chat explanation for why.
"""

import numpy as np

d = 5  # qudit dimension -> we're checking universality in SU(5)

# =================================================================
# PART 1: Build an orthonormal basis of su(d), the Lie algebra of SU(d)
# =================================================================
# su(d) = traceless anti-Hermitian d x d matrices, a real vector space of
# dimension d^2 - 1 = 24 for d=5. We build it via the standard
# "generalized Gell-Mann matrices" (Hermitian, traceless), normalized so
# that tr(H_i H_j) = 2 * delta_ij -- this is the convention that makes
# X_i = i*H_i an ORTHONORMAL basis of su(d) under the paper's inner
# product (X|Y) = -1/2 tr(XY) (see their eq. right after eq. 1).

def gellmann_basis(d):
    basis = []

    # --- "symmetric" generators: couple basis states j,k (real off-diagonal) ---
    # These are the Hermitian generators of amplitude-MIXING (rotation-like)
    # two-level unitaries between levels j and k -- i.e. the "root direction"
    # matrices E_jk + E_kj discussed earlier in the conversation.
    for j in range(d):
        for k in range(j+1, d):
            m = np.zeros((d, d), dtype=complex)
            m[j, k] = 1
            m[k, j] = 1
            basis.append(m)

    # --- "antisymmetric" generators: couple basis states j,k (imaginary off-diagonal) ---
    # The other half of each two-level "root space" pair (sine-like vs cosine-like
    # mixing between levels j,k).
    for j in range(d):
        for k in range(j+1, d):
            m = np.zeros((d, d), dtype=complex)
            m[j, k] = -1j
            m[k, j] = 1j
            basis.append(m)

    # --- diagonal generators: span the Cartan subalgebra (phase directions) ---
    # These are the (d-1) independent "diagonal phase rotation" generators --
    # e.g. the generator of your Rz^(0,1)(theta) gate lives in the real span
    # of these matrices.
    for l in range(1, d):
        m = np.zeros((d, d), dtype=complex)
        for i in range(l):
            m[i, i] = 1
        m[l, l] = -l
        m = m * np.sqrt(2.0 / (l * (l + 1)))  # normalization -> tr(H_l^2) = 2
        basis.append(m)

    return basis

H = gellmann_basis(d)
assert len(H) == d*d - 1  # = 24 for d=5: this is dim(su(5))

# Sanity check: confirm tr(H_i H_j) = 2 delta_ij (Gell-Mann normalization),
# which is what guarantees X_i = i*H_i is orthonormal under the paper's inner product.
G = np.array([[np.trace(H[i] @ H[j]).real for j in range(len(H))] for i in range(len(H))])
assert np.allclose(G, 2*np.eye(len(H)), atol=1e-8), "Gell-Mann normalization failed"


# =================================================================
# PART 2: The adjoint representation Ad_U  (paper's eq. 3-4)
# =================================================================
def Ad(U):
    """
    Returns the (d^2-1) x (d^2-1) REAL orthogonal matrix Ad_U in SO(d^2-1)
    representing conjugation by U, i.e. Ad_U : X -> U X U^{-1} for X in su(d),
    expressed in the orthonormal basis X_i = i*H_i.

    Formula (derived from the paper's eq. 4, adapted to our Hermitian basis):
        (Ad_U)_{ij} = (1/2) * tr( H_i  U  H_j  U^dagger )

    Note: Ad_U depends only on U up to an overall global phase (a phase
    cancels in U (.) U^{-1}), so U need not literally have det(U)=1 for
    this function to be correct -- convenient, since our Clifford gates
    X, Z, F below are not normalized to SU(d) by default.
    """
    Ui = np.linalg.inv(U)
    n = len(H)
    A = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            A[i, j] = 0.5 * np.trace(H[i] @ U @ H[j] @ Ui).real
    return A


# =================================================================
# PART 3: Build the actual gates in S
# =================================================================
omega = np.exp(2j * np.pi / d)  # primitive d-th root of unity

# --- Shift ("X") operator: cyclic permutation |k> -> |k+1 mod d> ---
# This is a pure permutation matrix -- a Clifford (Pauli) generator.
X = np.zeros((d, d), dtype=complex)
for k in range(d):
    X[(k+1) % d, k] = 1

# --- Clock ("Z") operator: diagonal phases omega^k -- the other Pauli generator ---
Z = np.diag([omega**k for k in range(d)])

# --- Fourier ("F", Hadamard analog) operator ---
# THE key Clifford gate: conjugation by F swaps clock-type (diagonal) generators
# with shift-type (off-diagonal) generators. This is what drags a purely diagonal
# generator (like Rz01's) OFF the Cartan subalgebra and into the off-diagonal
# "root direction" generators -- the mechanism discussed earlier in the chat.
F = np.array([[omega**(j*k) for k in range(d)] for j in range(d)], dtype=complex) / np.sqrt(d)

# --- Your two-level diagonal rotation Rz^(0,1)(theta) ---
theta = 1.0  # radians. theta/pi is irrational (since 1/pi is irrational),
             # which automatically avoids ALL "exceptional spectra" from
             # Theorem 1 (those are always rational-angle roots of unity).
Rz01 = np.diag([np.exp(-1j*theta/2), np.exp(1j*theta/2), 1, 1, 1])

S = {
    "X (shift)": X,
    "Z (clock)": Z,
    "F (Fourier)": F,
    "Rz01(theta)": Rz01,
}

print("Gate set S:", list(S.keys()))
print()


# =================================================================
# PART 4: STEP 1 of the algorithm -- the necessary condition (Lemma 2)
# =================================================================
# Build M_S from the paper's eq. (10):
#   M_S = stack over all U_k in S of  ( I (kron) Ad_{U_k}  -  Ad_{U_k^dagger} (kron) I )
#
# This matrix acts on vec(L), the "vectorized" form of a (24x24) candidate
# commutant matrix L. Solving M_S . vec(L) = 0 finds every L that commutes
# with Ad_U for EVERY gate U in S (paper's identity right before eq. 10).
#
# Lemma 2: universality requires this kernel to be exactly 1-dimensional
# (i.e. only L = lambda*I commutes with everything -- no larger symmetry
# is left over that could obstruct density in SU(5)).

n = d*d - 1  # 24 = dimension of su(5)

blocks = []
for name, U in S.items():
    AdU = Ad(U)                    # Ad_{U_k}
    AdUdag = Ad(U.conj().T)        # Ad_{U_k^dagger}  (U^dagger = complex-conjugate transpose)
    # kron(I, AdU) - kron(AdUdag, I): exactly the paper's block-row formula.
    block = np.kron(np.eye(n), AdU) - np.kron(AdUdag, np.eye(n))
    blocks.append(block)

M_S = np.vstack(blocks)   # stack all block-rows -> shape (4*576, 576) = (2304, 576)
print("M_S shape:", M_S.shape)

# The kernel of M_S is found via SVD: singular values ~0 correspond to
# kernel directions (this is standard numerical linear algebra practice,
# far more numerically stable than computing rank/nullspace directly).
svals = np.linalg.svd(M_S, compute_uv=False)
tol = 1e-9 * svals.max()
kernel_dim = np.sum(svals < tol)

print(f"Smallest singular values: {svals[-5:]}")
print(f"Kernel dimension of M_S: {kernel_dim}")

if kernel_dim == 1:
    # This is exactly Lemma 2's condition: C(Ad_S) = {lambda I}.
    print("\n=> NECESSARY CONDITION SATISFIED: C(Ad_S) = {lambda I}.")
    print("   Combined with theta/pi irrational (non-exceptional spectrum,")
    print("   Theorem 1's sufficient condition), this PROVES:")
    print("   closure(<X, Z, F, Rz01(theta)>) = SU(5).")
else:
    print("\n=> NECESSARY CONDITION FAILS: S is NOT universal.")


# =================================================================
# PART 5: Control tests -- confirming the check is doing real work
# =================================================================
# Re-run the same Step-1 check on various SUBSETS of S, to confirm the
# result changes in exactly the way the theory predicts (e.g. bare Pauli
# gates X,Z alone should fail badly, since <X,Z> is only a finite group).

print("\n" + "="*60)
print("CONTROL TESTS: subsets that should behave differently")
print("="*60)

def necessary_condition_kernel(gate_dict):
    """Same Step-1 computation as above, packaged for reuse on any gate subset."""
    blocks = []
    for name, U in gate_dict.items():
        AdU = Ad(U)
        AdUdag = Ad(U.conj().T)
        block = np.kron(np.eye(n), AdU) - np.kron(AdUdag, np.eye(n))
        blocks.append(block)
    M = np.vstack(blocks)
    sv = np.linalg.svd(M, compute_uv=False)
    tol = 1e-9 * sv.max()
    return int(np.sum(sv < tol)), sv[-3:]

tests = {
    # Bare Pauli group only: expect a LARGE kernel (finite group -> lots of
    # matrices commute with its adjoint action).
    "Only X, Z (Pauli only, no Fourier/Rz)": {"X": X, "Z": Z},

    # A single diagonal gate alone: expect a HUGE kernel (a lone torus
    # element is stabilized by almost everything -- purely Cartan-subalgebra).
    "Only Rz01(theta) alone": {"Rz01": Rz01},

    # Full single-qudit Clifford group (still finite, per Gottesman-Knill):
    # expect kernel > 1, since Clifford alone can never be dense in SU(5).
    "X, Z, F (full single-qudit Clifford, no Rz)": {"X": X, "Z": Z, "F": F},

    # Just F + the non-Clifford rotation, NO permutation gates at all:
    # expect this to already PASS -- F alone is enough to drag Rz01's
    # generator off the Cartan subalgebra into every root direction.
    "F, Rz01(theta) only (no X,Z)": {"F": F, "Rz01": Rz01},

    "Full set: X,Z,F,Rz01(theta)": S,
}

for label, gates in tests.items():
    kdim, tail = necessary_condition_kernel(gates)
    verdict = "PASSES (kernel=1)" if kdim == 1 else f"FAILS (kernel={kdim})"
    print(f"{label:45s} -> {verdict}")
