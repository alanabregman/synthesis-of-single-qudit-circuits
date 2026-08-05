""" Exact Single-Qutrit Clifford+T Synthesis

We implement the T-optimal exact synthesis algorithm outlined in Prakash et al., 2018.
We do not do anything uniquely novel theoretically in qutrits, rather we just code
up their algorithm to then compare to the ququint place. Because of how they defined
the T gate using the 9th primitive root of unity zeta_9 = exp(2*pi*i/9), we want
exact arithmetic within Z[zeta_9, 1/3] and not floating-point arithmetic. Thus, we
have matrices as "tensors" where entry A_ij = [a_0 ... a_9] correspond to coefficients
for the full 9th cyclotomic polynomial a_0 + a_1 zeta_9 + ... + a_9 zeta_9^8.
Recall chi = 1 - zeta_9 when looking at d_chi(M). Now, recall that the minimal polynomial
of zeta_9 is Phi_9(x) = x^6 + x^3 + 1 as the 9th cyclotomic polynomial. Then:
Phi_9(zeta_9) -> zeta^6 = -zeta^3 - 1, preventing powers greater than zeta_9^5.

We define H = (-i/sqrt(3)) F = F / (1 + 2*omega) when utilizing the Quadratic Gauss
Sum, where F lies in Z[omega], omega = zeta_9^3 as the 3rd primitive root of unity.
We can modify where 1 + 2 omega = i*sqrt(3), so -i/sqrt(3) = 1/(1 + 2*omega) = -(1 + 2 omega)/3
Thus H, and hence all the generators, lie in Z[zeta_9, 1/3]
---------------------------------
The normal form has the mathcal(H) term different for qutrits as outlined in Prakash et al. 2018,
than ququints. Let H'_i = S^i H S H for i in {0,1,2}.  Then the qutrit normal form is the following:

    (T^n0 H'_{i0})(T^n1 H'_{i1}) ... (T^nr H'_{ir}) T^a P,

where n0 = 0, 1, or 2; subsequent n's = 1 or 2; a = 0, 1, or 2; and P = <S, X, V_{-1}>
By looking at the orders of the generators, |P| = 6*9 = 2*(3^3) = 54. So have a lookup table with:

    P = V_{-1}^v S^s X^x Z^z,

with v in {0,1} and s,x,z in {0,1,2}
"""

from __future__ import annotations
from dataclasses import dataclass
from itertools import product
from typing import Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple
import cmath

Coeff6 = Tuple[int, int, int, int, int, int]

# Reduce integer polynomial mod Phi_9(x)
# Stores 6-tuple and d_chi
def _reduce_mod_phi9(coefficients: Sequence[int]) -> Coeff6:

    # Places integer into a list
    work = list(int(c) for c in coefficients)

    # If shorter than expect, then the other terms are 0
    if len(work) < 6:
        work.extend([0] * (6 - len(work)))

    # (Deg 5 polynomial) * (Deg 5 polynomial) <= Deg 10
    # Appending 0 for 11th term for multiplication later
    if len(work) < 11:
        work.extend([0] * (11 - len(work)))

    # Recall that a zero of Phi_9(x) has x^6 = -x^3 - 1
    # So multiplying by x^(d-6) gets x^d = -x^(d-3) - x^(d-6), d > 5
    # len(work) = 11, so start at 10 and -1, stopping before 5
    for degree in range(len(work) - 1, 5, -1):
        coefficient = work[degree]

        # If coeff = 0, skip, otherwise utilize modulus
        if coefficient:
            work[degree] = 0                  # Force term to 0
            work[degree - 3] -= coefficient   # 3 degrees down
            work[degree - 6] -= coefficient   # 6 degrees down
    return tuple(work[:6])  # Finally, force the 6 tuple

# Again, we want exact arithmetic, so store tuple as [a0 a1 ... a6] and denominator as k
# Thus, we can reconstruct as (a0 + a1 zeta_9 + ... + a6 zeta_9^5) / 3^k
@dataclass(frozen=True, slots=True)
class Zeta9:

    coefficients: Coeff6
    denominator_power: int = 0

    def __post_init__(self) -> None:

        # Ensure d_chi is nonnegative
        if self.denominator_power < 0:
            raise ValueError("denominator_power must be nonnegative.")

        # Convert coefficients to int and ensure 6 entries
        coefficients = tuple(int(c) for c in self.coefficients)
        if len(coefficients) != 6:
            raise ValueError("Exactly six coefficients are required.")

        # Get d_chi and remove as much 3 from the numerator to simplify
        exponent = int(self.denominator_power)
        while exponent > 0 and all(c % 3 == 0 for c in coefficients):
            coefficients = tuple(c // 3 for c in coefficients)
            exponent -= 1

        # Make coefficients and exponent immutable again
        # self.coefficients = coefficients would break otherwise
        object.__setattr__(self, "coefficients", coefficients)
        object.__setattr__(self, "denominator_power", exponent)

    # Any integer only needs to be in the first slot as zeta_9^0 = 1
    @classmethod
    def integer(cls, value: int) -> "Zeta9":
        return cls((int(value), 0, 0, 0, 0, 0), 0)

    # cls refers to its own class Zeta9
    # Reduce exponent mod9; if zeta_j, j < 6, then ok
    # If k = 6, 7, 8, then reduce them as manually outlined above
    @classmethod
    def basis(cls, exponent: int) -> "Zeta9":
        exponent %= 9
        if exponent < 6:
            coefficients = [0] * 6
            coefficients[exponent] = 1
            return cls(tuple(coefficients))  # type: ignore[arg-type]
        if exponent == 6:
            return cls((-1, 0, 0, -1, 0, 0))
        if exponent == 7:
            return cls((0, -1, 0, 0, -1, 0))
        return cls((0, 0, -1, 0, 0, -1))  # exponent == 8

    # zero = all coeffs is 0
    @property
    def is_zero(self) -> bool:
        return all(c == 0 for c in self.coefficients)

    # "is_integral" means if 3^k = 1, so k = 0
    @property
    def is_integral(self) -> bool:
        return self.denominator_power == 0

    # Does exact addition
    def __add__(self, other: object) -> "Zeta9":

        # If other is integer, convert to first entry
        if isinstance(other, int):
            other = Zeta9.integer(other)
        if not isinstance(other, Zeta9):
            return NotImplemented

        # Choose common denominator
        exponent = max(self.denominator_power, other.denominator_power)

        # Scale the one with the smaller denominator power
        left_scale = 3 ** (exponent - self.denominator_power)
        right_scale = 3 ** (exponent - other.denominator_power)

        # Then actually add coefficients together per term
        return Zeta9(
            tuple(
                left_scale * a + right_scale * b
                for a, b in zip(self.coefficients, other.coefficients)
            ),
            exponent,
        )

    # Same addition in reverse e.g. if a is cyclotomic, then does 2 + a = a__radd__(2)
    def __radd__(self, other: object) -> "Zeta9":
        return self.__add__(other)

    # Negate whatever's "negatively added" for subtraction below
    def __neg__(self) -> "Zeta9":
        return Zeta9(tuple(-c for c in self.coefficients), self.denominator_power)

    # Code turns a - b = a + (-b) when accounting for integer inputs
    def __sub__(self, other: object) -> "Zeta9":
        if isinstance(other, int):
            other = Zeta9.integer(other)
        if not isinstance(other, Zeta9):
            return NotImplemented
        return self + (-other)

    # Reversed subtraction e.g. if int - cyclotomic
    def __rsub__(self, other: object) -> "Zeta9":
        if isinstance(other, int):
            return Zeta9.integer(other) - self
        return NotImplemented

    # Multiply by convoluting coefficients and adding denominator exponents
    def __mul__(self, other: object) -> "Zeta9":
        if isinstance(other, int):
            other = Zeta9.integer(other)
        if not isinstance(other, Zeta9):
            return NotImplemented
        convolution = [0] * 11

        # Observe index i corresponds to ith term zeta_9^i
        for i, left in enumerate(self.coefficients):
            if left == 0:
                continue
            for j, right in enumerate(other.coefficients):
                if right:
                    convolution[i + j] += left * right

        # Now reduce to powers of zeta_9^5 or lower after multiplication
        return Zeta9(
            _reduce_mod_phi9(convolution),
            self.denominator_power + other.denominator_power,
        )

    # Reverse multiplication
    def __rmul__(self, other: object) -> "Zeta9":
        return self.__mul__(other)

    # Does a**exp
    def __pow__(self, exponent: int) -> "Zeta9":

        # Recall a bar(a) = |a|^2, so if a bar(a) = 1, then a^(-1) = bar(a)
        # So determine if norm is 1, then return a^(-1) = bar(a)
        if exponent < 0:
            norm = self * self.conjugate()
            if norm != ONE:
                raise ValueError("Negative power requires a norm-one unit.")
            return self.conjugate() ** (-exponent)
        result = ONE       # Stores answer
        base   = self      # Tracks successive powers
        power  = exponent
        while power != 0:  # Instead of 13 pairwise multiplication, use powers of 2
            if power & 1:              # If odd e.g. a^13
                result = result * base # Store a, else store 1
            base = base * base # a -> a^2 -> a^4 -> a^8
            power >>= 1        # Divides power by 2
        return result

    # Recall complex conjugation has zeta_9^k -> zeta_9^(9-k)
    def conjugate(self) -> "Zeta9":
        a0, a1, a2, a3, a4, a5 = self.coefficients
        # Since we only encode up to zeta_9^5 we can manually derive the explicit form
        # of bar(a0 + a1 zeta_9 + ... + a5 zeta_9^5) to be listed below
        return Zeta9(
            (
                a0 - a3,
                -a2,
                -a1,
                -a3,
                -a2 + a5,
                -a1 + a4,
            ),
            self.denominator_power,
        )

    # Return smallest k s.t. chi^k a in Z[zeta_9], but chi^(k-1)a is not
    def chi_denominator_exponent(self) -> int:
        if self.is_zero or self.is_integral:
            return 0
        current = self
        # Like the proof in ququints to show 5 = u chi^4 for some unit u in Z[omega], omega
        # the fifth root of unity, we can similarly show 3 = u chi^6 with omega = e^(2*pi*i/3)
        # So if initially k, only need up to 6k
        for exponent in range(1, 6 * self.denominator_power + 1):
            current = current * CHI
            if current.is_integral:
                return exponent
        raise ArithmeticError("Failed to clear 3^k denominator with chi.")

    # Represents Zeta9 via floating point for approx., NOT for exact synthesis
    def to_complex(self) -> complex:
        zeta = cmath.exp(2j * cmath.pi / 9)
        numerator = sum(c * zeta**j for j, c in enumerate(self.coefficients))
        return numerator / (3**self.denominator_power)

    # Converts cyclotomic polynomial entries into readable text
    def algebraic_string(self, variable: str = "zeta") -> str:
        terms: List[str] = []

        # Get exp and coefficient per term
        for exponent, coefficient in enumerate(self.coefficients):
            if coefficient == 0:  # Shouldn't be in output
                continue
            if exponent == 0:     # zeta^0 = 1
                monomial = "1"
            elif exponent == 1:   # zeta^1 = zeta
                monomial = variable
            else:                 # f-string
                monomial = f"{variable}^{exponent}"
            if coefficient == 1:  # If coef = 1, leave 1*zeta as zeta
                term = monomial
            elif coefficient == -1: # If coef = -1, leave -1*zeta as -zeta
                term = f"-{monomial}"
            else:                 # Write coeff and zeta^power term
                term = f"{coefficient}*{monomial}"
            terms.append(term)    # Append all terms together
        numerator = " + ".join(terms).replace("+ -", "- ") if terms else "0"
        if self.denominator_power == 0:
            return numerator      # Write out full entry
        return f"({numerator})/3^{self.denominator_power}"

ZERO  = Zeta9.integer(0)
ONE   = Zeta9.integer(1)
ZETA  = Zeta9.basis(1)
OMEGA = Zeta9.basis(3)
CHI   = ONE - ZETA

# Now with exact cyclotomic arithmetic defined, we want to make the matrices themselves
# For qutrits, we want a 3x3 over Z[zeta_9, 1/3] and manipulate them accordingly
@dataclass(frozen=True, slots=True)
class Matrix3:
    rows: Tuple[
        Tuple[Zeta9, Zeta9, Zeta9],
        Tuple[Zeta9, Zeta9, Zeta9],
        Tuple[Zeta9, Zeta9, Zeta9],
    ]

    # Put cyclotomic polynomial or integer into matrix
    @classmethod
    def from_rows(cls, rows: Sequence[Sequence[object]]) -> "Matrix3":
        def coerce(value: object) -> Zeta9:
            if isinstance(value, Zeta9):
                return value
            if isinstance(value, int):
                return Zeta9.integer(value)
            raise TypeError(f"cannot coerce {type(value).__name__} to Zeta9")

        converted = tuple(tuple(coerce(value) for value in row) for row in rows)
        return cls(converted)

    # Identity for cyclotomic-friendly arithmetic
    @classmethod
    def identity(cls) -> "Matrix3":
        return cls.from_rows(((1, 0, 0), (0, 1, 0), (0, 0, 1)))

    # Matrix multiplication
    def __matmul__(self, other: "Matrix3") -> "Matrix3":
        if not isinstance(other, Matrix3):
            return NotImplemented

        # ij = ith row dot product jth column
        # Notice how each entry has their own internal 3^k denominator
        return Matrix3.from_rows(
            [
                [
                    sum(
                        (self.rows[i][k] * other.rows[k][j] for k in range(3)),
                        ZERO,
                    )
                    for j in range(3)
                ]
                for i in range(3)
            ]
        )

    # Does aA by scaling all entries' coeffs by a, a being an integer
    def scalar_multiply(self, scalar: Zeta9) -> "Matrix3":
        return Matrix3.from_rows(
            [[scalar * self.rows[i][j] for j in range(3)] for i in range(3)]
        )

    # Recall adjoint(A) = (bar(A))^T
    def adjoint(self) -> "Matrix3":
        return Matrix3.from_rows(
            [[self.rows[j][i].conjugate() for j in range(3)] for i in range(3)]
        )

    # Does A^exponent
    def power(self, exponent: int) -> "Matrix3":

        # If A^(-exp), do (A^(-1))^exp = (bar(A)^T)^exp
        if exponent < 0:
            return self.adjoint().power(-exponent)

        # Otherwise, initialize and do the same multiplication trick as defined
        # for the Zeta9 class via powers of 2 e.g. A^(15) = A^8A^7 = A^8A^4A^3 = A^8A^4A^2A
        result = IDENTITY
        base   = self
        power  = exponent
        while power:
            if power & 1:
                result = result @ base
            base = base @ base
            power >>= 1
        return result

    # Determine d_chi(A), which is the highest denominator_exponent out of all the entries
    # Recall d_chi(A) = k means chi^k A lies in Z[zeta_9]
    def chi_denominator_exponent(self) -> int:
        return max(
            entry.chi_denominator_exponent()
            for row in self.rows
            for entry in row
        )

    # Unitary means U^(-1)U = I, where U^(-1) = adjoint(U)
    def is_unitary(self) -> bool:
        return self.adjoint() @ self == IDENTITY

    # Retrieves index of first nonzero entry
    def first_nonzero_position(self) -> Tuple[int, int]:
        for i in range(3):
            for j in range(3):
                if not self.rows[i][j].is_zero:
                    return i, j
        raise ValueError("The zero matrix has no nonzero entry.")

    # Coverts matrix into 1 immutable tuple that uniquely records all 9 exact entries
    # So tuples each entry and merges them so they can be looked-up later
    # That means matrices are deemed the same if they exactly have the same tuple
    def exact_key(self) -> Tuple[Tuple[Coeff6, int], ...]:
        return tuple(
            (entry.coefficients, entry.denominator_power)
            for row in self.rows
            for entry in row
        )

    # We have matrices up to a global phase, so we need A, lambda A to have equal keys.
    def projective_key(self) -> Tuple[Tuple[Coeff6, int], ...]:

        # Get the 1st nonzero position index and retrieve entry
        i, j = self.first_nonzero_position()
        pivot = self.rows[i][j]

        # Normally, a^(-1) isn't bar(a) unless a bar(a) = 1 as the norm
        if pivot * pivot.conjugate() != ONE:
            raise ValueError("Projective key requires a norm-one pivot.")

        # Then scale the entire matrix by bar(pivot)
        # Say B = aA, a bar(a) = 1. If p_A is the 1st nonzero entry of A, then
        # the 1st nonzero entry of B is p_B = a*p_A. We normalize B via bar(p_B)B
        # So then bar(p_B)B = bar(p_B)aA = bar(a)bar(p_A)aA = bar(p_A)A
        # Thus, both matrices are the same if A.projective_key() = (aA).projective_key()
        normalized = self.scalar_multiply(pivot.conjugate())
        return normalized.exact_key()

    # Recall to_complex converts into floating-point a + bi
    def to_complex(self) -> Tuple[Tuple[complex, complex, complex], ...]:
        return tuple(tuple(entry.to_complex() for entry in row) for row in self.rows)


IDENTITY = Matrix3.identity()

# If it's a diagonal matrix, only hardcode the 3 entries
def _diagonal(a: Zeta9, b: Zeta9, c: Zeta9) -> Matrix3:
    return Matrix3.from_rows(((a, 0, 0), (0, b, 0), (0, 0, c)))


# The primary component of the Hadamard (H) gate
_FOURIER = Matrix3.from_rows(
    [[OMEGA ** (row * column) for column in range(3)] for row in range(3)]
)

# Initializes outer -i/sqrt(3) for exact-friendly arithmetic
_I_SQRT3 = -(ONE + 2 * OMEGA) * Zeta9((1, 0, 0, 0, 0, 0), 1)

# Now make Hadamard (H) gate
H = _FOURIER.scalar_multiply(_I_SQRT3)
S = _diagonal(ONE, OMEGA, ONE)              # By definition in Prakash et al., 2018
T = _diagonal(ZETA, ONE, ZETA.conjugate())  # Additionally via def, noting zeta_9^(-1) = zeta_9^8 = -zeta_9^5 - zeta_9^2
X = Matrix3.from_rows(((0, 0, 1), (1, 0, 0), (0, 1, 0)))            # Phase gate
V_MINUS_ONE = Matrix3.from_rows(((1, 0, 0), (0, 0, 1), (0, 1, 0)))  # C_NOT gate
Z = _diagonal(ONE, OMEGA, OMEGA**2)         # The pauli Z gate

# In qutrits, H block is a bit different, also note I excluded
# In ququints, H block is just S^m H for m in Z_5
H_PRIME: Tuple[Matrix3, Matrix3, Matrix3] = tuple(
    S.power(index) @ H @ S @ H for index in range(3)
)

# Initialize all necessary gates for H, T blocks and generating mathcal(P)
BASE_GATES: Mapping[str, Matrix3] = {
    "I": IDENTITY,
    "H": H,
    "S": S,
    "S^2": S.power(2),
    "T": T,
    "T^2": T.power(2),
    "X": X,
    "X^2": X.power(2),
    "Z": Z,
    "Z^2": Z.power(2),
    "V": V_MINUS_ONE,
    "V_-1": V_MINUS_ONE,
    "H'_0": H_PRIME[0],
    "H'_1": H_PRIME[1],
    "H'_2": H_PRIME[2],
}

# Represents one element in mathcal(P)
@dataclass(frozen=True, slots=True)
class PElement:

    # Has 4 inputs corresponding to V_(-1)^v S^s X^x Z^z
    v: int
    s: int
    x: int
    z: int
    matrix: Matrix3

    # Symbolic description of element
    def compact_tokens(self) -> Tuple[str, ...]:
        tokens: List[str] = []
        if self.v:
            tokens.append("V_-1")
        if self.s:
            tokens.append("S" if self.s == 1 else "S^2")
        if self.x:
            tokens.append("X" if self.x == 1 else "X^2")
        if self.z:
            tokens.append("Z" if self.z == 1 else "Z^2")
        return tuple(tokens)

# Represents two cases: there's no last H, so it's the form T^(m_i)P
# where m_i in Z_3, thus m_i = 0 just means it got to the end,
# or m_i isn't 0, so the last TH block is removed, leaving P
@dataclass(frozen=True, slots=True)
class TerminalElement:
    t_power: int
    p_element: PElement
    matrix: Matrix3

    # Again, symbolic description of element
    def compact_tokens(self) -> Tuple[str, ...]:
        tokens: List[str] = []
        if self.t_power:
            tokens.append("T" if self.t_power == 1 else "T^2")
        tokens.extend(self.p_element.compact_tokens())
        return tuple(tokens)

# When looking at the normal form, can group via T^{m_i} H_{n_i}
# Then continuously remove the last element
# Recall in qutrits, the last H block is optional
# There's only 3^2 = 9 possible candidates, so elaborate them
@dataclass(frozen=True, slots=True)
class LeftFactor:
    t_power: int
    h_prime_index: int
    matrix: Matrix3
    inverse: Matrix3

    # Again, symbolically represent them
    def compact_tokens(self) -> Tuple[str, ...]:
        tokens: List[str] = []
        if self.t_power:
            tokens.append("T" if self.t_power == 1 else "T^2")
        tokens.append(f"H'_{self.h_prime_index}")
        return tuple(tokens)

#
@dataclass(frozen=True, slots=True)
class SynthesisResult:
    left_factors: Tuple[LeftFactor, ...]
    terminal: TerminalElement
    global_phase: Zeta9
    initial_denominator_exponent: int

    # Counts # of nontrivial TH blocks, thus mathcal(H)' blocks, removed
    @property
    def h_prime_count(self) -> int:
        return len(self.left_factors)

    # T-count, where we aim to minimize through qutrit exact synthesis
    # Recall T^2 can be reformulated into just 1 T, so only count T^2 as +1
    @property
    def t_count(self) -> int:
        count = sum(factor.t_power != 0 for factor in self.left_factors)
        count += self.terminal.t_power != 0
        return int(count)

    # Return results into tuple of readable gates
    def compact_tokens(self) -> Tuple[str, ...]:
        tokens: List[str] = []

        # Keep extending tuple via left factors
        for factor in self.left_factors:
            tokens.extend(factor.compact_tokens())

        # Then add last terminal element to tuple
        tokens.extend(self.terminal.compact_tokens())
        return tuple(tokens)

    # Converts word decomposition tuple to str
    def compact_word(self) -> str:
        tokens = self.compact_tokens()
        return " ".join(tokens) if tokens else "I"

    # Expand H_i = S^i HSH, and Z as well if desired
    def primitive_tokens(self, *, expand_z: bool = False) -> Tuple[str, ...]:
        output: List[str] = []

        # If exp == 1, leave as is to read, else add ^# to fstring
        def append_power(name: str, exponent: int) -> None:
            exponent %= 3
            if exponent == 1:
                output.append(name)
            elif exponent == 2:
                output.append(f"{name}^2")

        # Add T, S, H appropriately per left factor
        for factor in self.left_factors:
            append_power("T", factor.t_power)
            append_power("S", factor.h_prime_index)
            output.extend(("H", "S", "H"))

        # Add T, V_(-1), S, X appropriately at the end
        append_power("T", self.terminal.t_power)
        if self.terminal.p_element.v:
            output.append("V_-1")
        append_power("S", self.terminal.p_element.s)
        append_power("X", self.terminal.p_element.x)

        # If asked to expand Z, then do so into H and S
        z_power = self.terminal.p_element.z % 3
        if z_power and not expand_z:
            append_power("Z", z_power)
        elif z_power:
            # Z = H^2 S^{-1} H^2 S = H^2 S^2 H^2 S
            for _ in range(z_power):
                output.extend(("H", "H", "S^2", "H", "H", "S"))
        return tuple(output)

    # Remake original by phase * prod_i (left-factor)_i * terminal-element
    def reconstructed_matrix(self) -> Matrix3:
        matrix = IDENTITY
        for factor in self.left_factors:
            matrix = matrix @ factor.matrix
        matrix = matrix @ self.terminal.matrix
        return matrix.scalar_multiply(self.global_phase)

    # Print out phase, normal form, d_chi(M), H', and T count
    def summary(self) -> str:
        phase = self.global_phase.algebraic_string()
        return (
            f"normal form: {self.compact_word()}\n"
            f"global phase: {phase}\n"
            f"d_chi(input): {self.initial_denominator_exponent}\n"
            f"H'-count: {self.h_prime_count}\n"
            f"T-count: {self.t_count}"
        )

# A matrix failed (C+T)_3 exact synthesis
class SynthesisError(ValueError):
    """A matrix failed the Clifford+T qutrit exact synthesis reduction."""

# Perform (C+T)_3 qutrit exact synthesis
class QutritExactSynthesizer:

    # Initialize mathcal(P) [54], terminal elements [3*54], left factor candidates [9] = 4*54+9 = 225 total
    def __init__(self) -> None:
        self.p_elements = self._build_p_subgroup()
        self.terminals = self._build_terminal_table()
        self.left_factors = tuple(
            LeftFactor(
                t_power       = t_power,
                h_prime_index = h_index,
                matrix        = T.power(t_power) @ H_PRIME[h_index],
                inverse       = (T.power(t_power) @ H_PRIME[h_index]).adjoint(),
            )
            for t_power in range(3)
            for h_index in range(3)
        )

    # Actually build mathcal(P) as a lookup table
    @staticmethod
    def _build_p_subgroup() -> Tuple[PElement, ...]:
        by_exact_matrix: Dict[Tuple[Tuple[Coeff6, int], ...], PElement] = {}

        # Make matrix = V_(-1)^v S^s X^x Z^z for given exponents
        for v, s, x, z_power in product(range(2), range(3), range(3), range(3)):
            matrix = (
                V_MINUS_ONE.power(v)
                @ S.power(s)
                @ X.power(x)
                @ Z.power(z_power)
            )

            # Store element key
            element = PElement(v=v, s=s, x=x, z=z_power, matrix=matrix)
            key = matrix.exact_key()
            if key in by_exact_matrix:
                raise ArithmeticError("P-subgroup enumeration produced a collision.")
            by_exact_matrix[key] = element
        if len(by_exact_matrix) != 54:
            raise ArithmeticError(f"Expected 54 elements in P, but there's {len(by_exact_matrix)}.")
        return tuple(by_exact_matrix.values())

    # Now build terminal elements as a lookup table up to a projective key
    def _build_terminal_table(
        self,
    ) -> Mapping[Tuple[Tuple[Coeff6, int], ...], TerminalElement]:
        table: Dict[Tuple[Tuple[Coeff6, int], ...], TerminalElement] = {}

        # Recall T^(m_i)P has m_i = 0, 1, 2
        # Additionally, recall that we allow B "=" A up to a scalar
        for t_power in range(3):
            for p_element in self.p_elements:
                matrix   = T.power(t_power) @ p_element.matrix
                terminal = TerminalElement(t_power, p_element, matrix)
                key      = matrix.projective_key()
                if key in table:
                    raise ArithmeticError(
                        "Terminal representatives are not projectively unique."
                    )
                table[key] = terminal
        if len(table) != 162:
            raise ArithmeticError(f"Expected 162 terminal elements, but there's {len(table)}.")
        return table

    # Takes M in (C+T)_5 and exactly synthesizes
    def synthesize(
        self,
        matrix: Matrix3,
        *,
        check_unitary: bool = True,
    ) -> SynthesisResult:

        # First check properties of matrices in (C+T)_5
        if check_unitary and not matrix.is_unitary():
            raise SynthesisError("The input matrix is not exactly unitary.")

        # Computes d_chi(M)
        current          = matrix
        initial_exponent = current.chi_denominator_exponent()
        exponent         = initial_exponent
        factors: List[LeftFactor] = []

        # Recall d_chi(M) = h(M) + 2 in qutrits, so removing the last H_i gives 3 -> 0
        while exponent > 0:
            # If at end, use finalize, else iterate with exponent - 1
            target_exponent = 0 if exponent == 3 else exponent - 1

            # Try all 9 candidates and if remainder R has target d_chi(R), success!
            matches: List[Tuple[LeftFactor, Matrix3]] = []
            for factor in self.left_factors:
                remainder = factor.inverse @ current
                if remainder.chi_denominator_exponent() == target_exponent:
                    matches.append((factor, remainder))

            # If there's >1 matches, uniqueness is contradicted and M isn't in (C+T)_3
            # So halt algorithm and print errors
            if len(matches) != 1:
                candidate_names = [
                    f"T^{factor.t_power} H'_{factor.h_prime_index}"
                    for factor, _ in matches
                ]
                raise SynthesisError(
                    "Denominator reduction failed at "
                    f"d_chi={exponent}: expected one reducing left factor, "
                    f"found {len(matches)} ({candidate_names})."
                )

            # Else, store syllable, shorten word, and keep going at it
            factor, current = matches[0]
            factors.append(factor)
            exponent = target_exponent

        # When while loop ends, lookup last element via key up to a global phase
        try:
            terminal = self.terminals[current.projective_key()]
        except (KeyError, ValueError) as exc:
            raise SynthesisError(
                "Reduction reached denominator exponent zero, but the residual "
                "matrix is not projectively equal to any T^a P terminal."
            ) from exc

        # Actually get global phase from projective key
        # Say current = a*terminal key, then at the pivot, current_ij = a*terminal_ij
        # With norm 1, then a = current_ij bar(terminal_ij)
        pivot_position = terminal.matrix.first_nonzero_position()
        i, j           = pivot_position
        terminal_pivot = terminal.matrix.rows[i][j]
        if terminal_pivot * terminal_pivot.conjugate() != ONE:
            raise ArithmeticError("Terminal pivot is not a norm-one unit.")
        global_phase = current.rows[i][j] * terminal_pivot.conjugate()

        # Returns left factors, terminal element, global phase, and d_chi(M)
        result = SynthesisResult(
            left_factors = tuple(factors),
            terminal     = terminal,
            global_phase = global_phase,
            initial_denominator_exponent = initial_exponent,
        )

        # Test if original matrix = phase * prod_i (left-factors)_i * terminal-element
        if result.reconstructed_matrix() != matrix:
            raise ArithmeticError("Internal reconstruction check failed.")
        return result

# Makes lookup tables only once
DEFAULT_SYNTHESIZER = QutritExactSynthesizer()

# Multiply gate sequence left -> right
def evaluate_tokens(tokens: Iterable[str]) -> Matrix3:
    matrix = IDENTITY
    for raw_token in tokens:
        token = raw_token.strip()
        if not token:
            continue
        try:
            gate = BASE_GATES[token]
        except KeyError as exc:
            raise KeyError(
                f"Unknown gate token {token!r}; available tokens: "
                f"{', '.join(sorted(BASE_GATES))}"
            ) from exc
        matrix = matrix @ gate
    return matrix

# For seq coeffs and denominator_power, turn into Zeta9 class
def exact_entry(coefficients: Sequence[int], denominator_power: int = 0) -> Zeta9:
    """Convenience constructor for (sum c_j*zeta^j)/3^denominator_power."""
    if len(coefficients) != 6:
        raise ValueError("exact_entry requires six coefficients.")
    return Zeta9(tuple(int(c) for c in coefficients), denominator_power)

# Construct matrix from ((six coeffs), denominator power) via class Matrix3
def matrix_from_coefficients(
    rows: Sequence[Sequence[Tuple[Sequence[int], int]]],
) -> Matrix3:
    return Matrix3.from_rows(
        [
            [exact_entry(coefficients, exponent) for coefficients, exponent in row]
            for row in rows
        ]
    )

# Modify Qutrit Householder Approximate Synthesis outputs for our inputs
# So far, approximate synthesis has (a + b*omega + c*omega^2 / 3^denominator_power
# As omega = zeta_9^3, then omega^2 = zeta_9^6 = -zeta_9^3 - 1, so
# that means we substitute = (a-c) + (b-c)*zeta_9^3
def matrix_from_householder(V_cof: Sequence[Sequence[Sequence[float]]], denominator_power: int,
                            *, tolerance: float = 1e-9) -> Matrix3:
    rows = []
    for i in range(3):
        row = []
        for j in range(3):

            # Get coefficients of diagonal matrix and ensure it's an integer
            raw_coefficients = V_cof[i][j]
            rounded = tuple(
                int(round(float(value)))
                for value in raw_coefficients
            )

            for value, integer_value in zip(raw_coefficients, rounded):
                if abs(float(value) - integer_value) > tolerance:
                    raise ValueError(
                        f"V_cof[{i}][{j}] needs to be an integer, but "
                        f"value {value!r} has too large a floating point error from {integer_value!r}."
                    )

            a, b, c = rounded

            coefficients = (a-c, 0, 0, b-c, 0, 0)
            row.append((coefficients, denominator_power))
        rows.append(row)
    return matrix_from_coefficients(rows)


# Look at (1) is zeta^6 formula correct, (2) is (1 + 2 omega)^2 = -3
# (3) Is H, S, T unitary, (4) d_chi(H) = 3, (5) ???, (6) |mathcal(P)| = 54, |terminals| = 164
def _self_test() -> None:
    assert ZETA**6 == -(ONE + ZETA**3)
    assert (ONE + 2 * OMEGA) ** 2 == Zeta9.integer(-3)
    assert H.is_unitary() and S.is_unitary() and T.is_unitary()
    assert H.chi_denominator_exponent() == 3

    # Zeta9((1, 0, 0, 0, 0, 0), 1) = 1/3, and recall 3 = uchi^6, so d_chi(3) = 6
    assert Zeta9((1, 0, 0, 0, 0, 0), 1).chi_denominator_exponent() == 6
    assert len(DEFAULT_SYNTHESIZER.p_elements) == 54
    assert len(DEFAULT_SYNTHESIZER.terminals)  == 162

    # Validate Prakash et al., 2018 eqn (46)
    example_tokens = ("H'_2", "T", "H'_1", "T", "H'_2", "T^2")
    example = evaluate_tokens(example_tokens)
    result  = DEFAULT_SYNTHESIZER.synthesize(example)
    assert result.reconstructed_matrix() == example
    assert result.t_count                == 3

    # Brief test that (C+T)_5 gate not in normal form returns normal form anyway
    # Does so by decomposing, then ensuring recomposed == original matrix
    for tokens in (
        ("H",),
        ("H", "S", "T", "H", "T^2", "S^2"),
        ("T", "H", "S", "H", "T", "S", "H"),
    ):
        matrix      = evaluate_tokens(tokens)
        synthesized = DEFAULT_SYNTHESIZER.synthesize(matrix)
        assert synthesized.reconstructed_matrix() == matrix

# If I just run the file as is, just do the internal test above
if __name__ == "__main__":
    _self_test()

### --- WESLEE --- This is new code and moreso unexplored territory
# Mostly because I didn't really think a last minute aid was possible, but
# Essentially I abused Chat to see if I could brute force an algorithm.
# The idea is that we already have (C+T)_3 in PU(3), so for awhile,
# Two "different" matrices are essentially the same up to some scalar matrix,
# a.k.a. we look if their projection is the same. We want to extend this to
# the Householder Search. The problem is that with each additional syllable,
# the possible words to search over gets crazy with the hypersphere boundary
# way too relaxed. Thus, we want to additionally restrain our search space
# by making the potential matrices, thus potential vectors, equivalent.
#
# We can also add an additional condition. We already have our target gate
# V_g that we're trying to approximate, so instead of calculating the
# frobenius error ||V_g - R_z(theta)|| at the end, we do so during the
# algorithm to force an additional condition. We call it "beam-width," where
# say if it's 50,000. For a given f, it forces the candidate space to the
# "best 50,000" possible vectors when ordering the errors, then
# looks over the 50,000 candidates with the lowest errors before it gives up
# and iterates f.
#
# If we have beam-width = infinity, that gets us an exhaustive
# search where we're truly looking over all candidates within the hypersphere
# and hyperplane. The runtime however is horrible, just even on one sample
# theta, epislon = 0.5, and f = 1 my computer ran for 30 minutes without ending.
# Essentially, the possible candidates gets to (243)*6^(f-1), so if f = 7 for
# example, it gets to 11,337,408 candidates even with vectors deemed projectively
# the same. Thus, the "beam-width" acts as scalar between the Exhaustive Search
# and Householder algorithm.
#
# The rest of the code is Chat :( sorry for vibe-coding / pseudo-vibe-mathing
#
# =============================================================================
# Prakash-normal-form Householder orbit search
# =============================================================================
#
# This is an approximate-synthesis front end built directly from the
# Prakash et al. single-qutrit Clifford+T normal form implemented above
#
# For s=(1,-1,0)^T, I-ss^* is the transposition X_(0,1).  Thus for any
# Clifford+T operator g,
#
#     V_g = X_(0,1) g X_(0,1) g^*
#
# is automatically Clifford+T.  If w=g s, then
#
#     V_g = X_(0,1) (I-w w^*),   w^*w=2.
#
# The target R_z(theta)=diag(e^{-i theta/2},e^{i theta/2},1) satisfies
#
#     X_(0,1) R_z(theta) = I-z_theta z_theta^*
#     z_theta=(e^{i theta/2},-1,0)^T.
#
# Hence the Frobenius error is
#
#     ||V_g-R_z(theta)||_F^2
#       = 8 (1-|z_theta^* g s|^2/4).
#
# We therefore search  normal-form words g by maximizing that overlap.
# A finite beam_width is heuristic.  Set beam_width=None for exhaustive
# search at each H'-count (which is complete but exponential).
# =============================================================================

import math
from dataclasses import dataclass as _dataclass
from typing import Optional as _Optional


X_01 = Matrix3.from_rows(((0, 1, 0), (1, 0, 0), (0, 0, 1)))
_S_VECTOR = (1.0 + 0.0j, -1.0 + 0.0j, 0.0 + 0.0j)


def _complex_matrix(matrix: Matrix3) -> Tuple[Tuple[complex, complex, complex], ...]:
    return matrix.to_complex()


def _complex_matvec(
    matrix: Tuple[Tuple[complex, complex, complex], ...],
    vector: Tuple[complex, complex, complex],
) -> Tuple[complex, complex, complex]:
    return tuple(
        sum(matrix[i][j] * vector[j] for j in range(3))
        for i in range(3)
    )  # type: ignore[return-value]


def _projective_vector_key(
    vector: Tuple[complex, complex, complex],
    *,
    digits: int = 11,
    zero_tolerance: float = 1e-12,
) -> Tuple[Tuple[float, float], ...]:
    """Numerical key for a nonzero projective vector in CP^2."""
    norm_squared = sum(abs(value) ** 2 for value in vector)
    if norm_squared <= zero_tolerance:
        raise ValueError("Cannot projectively normalize the zero vector.")

    norm = math.sqrt(norm_squared)
    normalized = [value / norm for value in vector]

    for value in normalized:
        if abs(value) > zero_tolerance:
            phase = value / abs(value)
            normalized = [entry / phase for entry in normalized]
            break

    return tuple(
        (round(value.real, digits), round(value.imag, digits))
        for value in normalized
    )


def _target_householder_vector(theta: float) -> Tuple[complex, complex, complex]:
    return (
        complex(math.cos(theta / 2), math.sin(theta / 2)),
        -1.0 + 0.0j,
        0.0 + 0.0j,
    )


def _householder_overlap_score(
    vector: Tuple[complex, complex, complex],
    target: Tuple[complex, complex, complex],
) -> float:
    inner = sum(target[i].conjugate() * vector[i] for i in range(3))
    score = abs(inner) ** 2 / 4.0
    # Suppress harmless floating overshoot.
    return min(1.0, max(0.0, float(score)))


def _score_to_frobenius_error(score: float) -> float:
    return math.sqrt(max(0.0, 8.0 * (1.0 - score)))


_FIRST_NORMAL_FACTORS: Tuple[LeftFactor, ...] = tuple(
    LeftFactor(
        t_power=t_power,
        h_prime_index=h_index,
        matrix=T.power(t_power) @ H_PRIME[h_index],
        inverse=(T.power(t_power) @ H_PRIME[h_index]).adjoint(),
    )
    for t_power in range(3)
    for h_index in range(3)
)

_INNER_NORMAL_FACTORS: Tuple[LeftFactor, ...] = tuple(
    factor for factor in _FIRST_NORMAL_FACTORS if factor.t_power != 0
)

_FIRST_FACTOR_COMPLEX = tuple(
    (factor, _complex_matrix(factor.matrix))
    for factor in _FIRST_NORMAL_FACTORS
)

_INNER_FACTOR_COMPLEX = tuple(
    (factor, _complex_matrix(factor.matrix))
    for factor in _INNER_NORMAL_FACTORS
)


@_dataclass(frozen=True, slots=True)
class _OrbitPartialState:
    vector: Tuple[complex, complex, complex]
    factors: Tuple[LeftFactor, ...]
    terminal: TerminalElement


@_dataclass(frozen=True, slots=True)
class HouseholderOrbitSearchResult:
    theta: float
    requested_epsilon: float
    h_prime_count_of_g: int
    overlap_score: float
    frobenius_error: float
    g_factors: Tuple[LeftFactor, ...]
    g_terminal: TerminalElement
    g_matrix: Matrix3
    approximant: Matrix3
    exact_synthesis: SynthesisResult
    beam_width: _Optional[int]

    @property
    def g_t_count(self) -> int:
        count = sum(factor.t_power != 0 for factor in self.g_factors)
        count += self.g_terminal.t_power != 0
        return int(count)

    def g_compact_tokens(self) -> Tuple[str, ...]:
        tokens: List[str] = []
        for factor in self.g_factors:
            tokens.extend(factor.compact_tokens())
        tokens.extend(self.g_terminal.compact_tokens())
        return tuple(tokens)

    def g_compact_word(self) -> str:
        tokens = self.g_compact_tokens()
        return " ".join(tokens) if tokens else "I"

    def summary(self) -> str:
        mode = "exhaustive" if self.beam_width is None else f"beam={self.beam_width}"
        return (
            f"search mode: {mode}\n"
            f"g H'-count: {self.h_prime_count_of_g}\n"
            f"g T-count before conjugation: {self.g_t_count}\n"
            f"g normal-form word: {self.g_compact_word()}\n"
            f"overlap score: {self.overlap_score:.16g}\n"
            f"Frobenius error: {self.frobenius_error:.16g}\n"
            f"requested epsilon: {self.requested_epsilon:.16g}\n"
            f"exact synthesized approximant:\n{self.exact_synthesis.summary()}"
        )


def _terminal_orbit_seeds() -> Tuple[_OrbitPartialState, ...]:
    """
    Deduplicate the 162 T^a P terminals by their action on [1:-1:0].

    Only the projective line matters to the resulting Householder reflection.
    For the present qutrit group this produces 27 seed lines.
    """
    by_line: Dict[
        Tuple[Tuple[float, float], ...],
        _OrbitPartialState,
    ] = {}

    for terminal in DEFAULT_SYNTHESIZER.terminals.values():
        vector = _complex_matvec(_complex_matrix(terminal.matrix), _S_VECTOR)
        key = _projective_vector_key(vector)
        by_line.setdefault(
            key,
            _OrbitPartialState(
                vector=vector,
                factors=tuple(),
                terminal=terminal,
            ),
        )

    seeds = tuple(by_line.values())
    if len(seeds) != 27:
        raise ArithmeticError(
            f"Expected 27 projective terminal orbit seeds, found {len(seeds)}."
        )
    return seeds


_TERMINAL_ORBIT_SEEDS = _terminal_orbit_seeds()


def _prune_orbit_states(
    states: Iterable[_OrbitPartialState],
    target: Tuple[complex, complex, complex],
    beam_width: _Optional[int],
) -> Tuple[_OrbitPartialState, ...]:
    """
    Deduplicate by projective line.  If beam_width is finite, keep only the
    lines with largest current target overlap.
    """
    by_line: Dict[
        Tuple[Tuple[float, float], ...],
        Tuple[float, _OrbitPartialState],
    ] = {}

    for state in states:
        key = _projective_vector_key(state.vector)
        score = _householder_overlap_score(state.vector, target)
        previous = by_line.get(key)
        if previous is None or score > previous[0]:
            by_line[key] = (score, state)

    ranked = sorted(by_line.values(), key=lambda item: item[0], reverse=True)
    if beam_width is not None:
        if beam_width <= 0:
            raise ValueError("beam_width must be positive or None.")
        ranked = ranked[:beam_width]

    return tuple(state for _, state in ranked)


def _best_at_exact_h_count(
    right_states: Iterable[_OrbitPartialState],
    target: Tuple[complex, complex, complex],
    h_count: int,
) -> Tuple[float, _OrbitPartialState]:
    """
    Complete the leftmost Prakash factor.

    right_states represents
        F_1 ... F_{h-1} T^a P |s>
    with all F_j using nonzero T powers.  The final prepended factor F_0 may
    use T^0, T^1, or T^2.
    """
    if h_count <= 0:
        raise ValueError("h_count must be positive.")

    best_score = -1.0
    best_state: _Optional[_OrbitPartialState] = None

    for state in right_states:
        for factor, factor_complex in _FIRST_FACTOR_COMPLEX:
            vector = _complex_matvec(factor_complex, state.vector)
            score = _householder_overlap_score(vector, target)
            if score > best_score:
                best_score = score
                best_state = _OrbitPartialState(
                    vector=vector,
                    factors=(factor,) + state.factors,
                    terminal=state.terminal,
                )

    if best_state is None:
        raise ArithmeticError("No normal-form candidate was generated.")
    return best_score, best_state


def _build_exact_orbit_result(
    *,
    theta: float,
    epsilon: float,
    h_count: int,
    score: float,
    state: _OrbitPartialState,
    beam_width: _Optional[int],
) -> HouseholderOrbitSearchResult:
    g_matrix = IDENTITY
    for factor in state.factors:
        g_matrix = g_matrix @ factor.matrix
    g_matrix = g_matrix @ state.terminal.matrix

    approximant = X_01 @ g_matrix @ X_01 @ g_matrix.adjoint()

    if not approximant.is_unitary():
        raise ArithmeticError("Constructed orbit approximant is not exactly unitary.")

    exact_synthesis = DEFAULT_SYNTHESIZER.synthesize(approximant)
    error = _score_to_frobenius_error(score)

    # Independent floating matrix check of the derived overlap formula.
    target_matrix = (
        (
            complex(math.cos(-theta / 2), math.sin(-theta / 2)),
            0.0 + 0.0j,
            0.0 + 0.0j,
        ),
        (
            0.0 + 0.0j,
            complex(math.cos(theta / 2), math.sin(theta / 2)),
            0.0 + 0.0j,
        ),
        (0.0 + 0.0j, 0.0 + 0.0j, 1.0 + 0.0j),
    )
    approximate_complex = approximant.to_complex()
    direct_error_squared = sum(
        abs(approximate_complex[i][j] - target_matrix[i][j]) ** 2
        for i in range(3)
        for j in range(3)
    )
    direct_error = math.sqrt(float(direct_error_squared))
    if abs(direct_error - error) > 1e-8:
        raise ArithmeticError(
            "Overlap-derived and direct Frobenius errors disagree: "
            f"{error} versus {direct_error}."
        )

    return HouseholderOrbitSearchResult(
        theta=theta,
        requested_epsilon=epsilon,
        h_prime_count_of_g=h_count,
        overlap_score=score,
        frobenius_error=error,
        g_factors=state.factors,
        g_terminal=state.terminal,
        g_matrix=g_matrix,
        approximant=approximant,
        exact_synthesis=exact_synthesis,
        beam_width=beam_width,
    )


def search_prakash_householder_orbit(
    theta: float,
    epsilon: float,
    *,
    max_h_prime_count: int = 10,
    beam_width: _Optional[int] = 50_000,
    verbose: bool = True,
) -> _Optional[HouseholderOrbitSearchResult]:
    """
    Search the Prakash normal-form language for a Clifford+T-native
    Householder approximant to R_z(theta).

    Parameters
    ----------
    theta:
        Rotation angle in radians.

    epsilon:
        Requested Frobenius error.

    max_h_prime_count:
        Maximum H'-count allowed in the conjugating word g.

    beam_width:
        Number of projective partial states retained after each internal
        normal-form layer.  A finite value is heuristic.  Use None for an
        exhaustive fixed-depth search.

    Returns
    -------
    HouseholderOrbitSearchResult or None.

    The returned approximant is exactly
        X_(0,1) g X_(0,1) g^*
    and is then passed through the Prakash exact synthesizer to obtain its
    T-optimal normal form.
    """
    if epsilon <= 0:
        raise ValueError("epsilon must be positive.")
    if max_h_prime_count < 0:
        raise ValueError("max_h_prime_count must be nonnegative.")
    if beam_width is not None and beam_width <= 0:
        raise ValueError("beam_width must be positive or None.")

    target = _target_householder_vector(theta)
    right_states = _TERMINAL_ORBIT_SEEDS

    # h=0: g is only a T^a P terminal.
    best_terminal_state = max(
        right_states,
        key=lambda state: _householder_overlap_score(state.vector, target),
    )
    best_terminal_score = _householder_overlap_score(
        best_terminal_state.vector, target
    )
    best_terminal_error = _score_to_frobenius_error(best_terminal_score)

    if verbose:
        print(
            "h=0: "
            f"states={len(right_states)}, "
            f"best_error={best_terminal_error:.12g}"
        )

    if best_terminal_error <= epsilon:
        return _build_exact_orbit_result(
            theta=theta,
            epsilon=epsilon,
            h_count=0,
            score=best_terminal_score,
            state=best_terminal_state,
            beam_width=beam_width,
        )

    for h_count in range(1, max_h_prime_count + 1):
        score, best_state = _best_at_exact_h_count(
            right_states, target, h_count
        )
        error = _score_to_frobenius_error(score)

        if verbose:
            print(
                f"h={h_count}: "
                f"right_states={len(right_states)}, "
                f"best_error={error:.12g}"
            )

        if error <= epsilon:
            return _build_exact_orbit_result(
                theta=theta,
                epsilon=epsilon,
                h_count=h_count,
                score=score,
                state=best_state,
                beam_width=beam_width,
            )

        if h_count == max_h_prime_count:
            break

        expanded = (
            _OrbitPartialState(
                vector=_complex_matvec(factor_complex, state.vector),
                factors=(factor,) + state.factors,
                terminal=state.terminal,
            )
            for state in right_states
            for factor, factor_complex in _INNER_FACTOR_COMPLEX
        )
        right_states = _prune_orbit_states(
            expanded,
            target,
            beam_width,
        )

    return None

# Suggested first tests:

result = search_prakash_householder_orbit(
    theta=0.0,
    epsilon=1e-12,
    max_h_prime_count=0,
)
print(result.summary() if result else "No candidate found.")

result = search_prakash_householder_orbit(
    theta=math.pi / 4,
    epsilon=0.2,
    max_h_prime_count=7,
    beam_width=50_000,
)
print(result.summary() if result else "No candidate found.")
