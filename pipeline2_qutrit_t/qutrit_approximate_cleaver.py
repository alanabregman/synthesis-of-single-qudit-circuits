# =============================================================================
# Modified Householder Reflection for (C+T)_3
# =============================================================================
#
# This is a modified Householder Reflection algorithm for (C+T)_3. The time complexity
# is very high, but it stands as a working algorithm while we try to find
# an algebraic characterization of (C+T)_3 to help run the originally
# generalized Householder algorithm. It does so by utilizing the qutrit (C+T)_3
# normal form with an exact H' count h.
#
# It sets s := (1, -1, 0)^T so that way, X_(0,1) = I - ss^*
# So for each C+T word g, V_g = X_(0,1)g X_(0,1)g^*, which is in (C_T)_3
# Move to get V_g = X_(0,1) (I - ww^*), w = gs, w^*w = 2
#
# Recall we have target R_z(theta) = Diag(e^(-i theta/2), e^(i theta/2), 1)
# Set z = (e^(i theta/2), -1, 0)^T. Then we have error
#
#       ||V_g-R_z(theta)||_F^2 = 8 - 2 |z^* g s|^2 = 8(1-score),
#
# where score=|z^* g s|^2/4. If we run over all possible candidates at fixed h,
# we store O(6^h) candidates. So we use what we'll call "Cleaver" to half the word.
# At fixed h, write g = AB with A, B the left, right part of the normal form. Then:
#
#       |z^* A B s| = |(A^* z)^* (B s)|.
#
# So the globally best depth-h word is obtained by nearest-neighbor matching
# between [A^* z] and [Bs] in CP^2. [] indicates a projective line, which we
# can represent [u] via a rank-1 projector: P_u = u u^* / 2. So we have:
#
#       ||P_u-P_v||_F^2 = 2(1-|u^*v|^2/4).
#
# Vectorizing the Hermitian projector isometrically embeds into R^9. scipy.spatial.cKDTree
# gives the exact nearest neighbor with O(6^(h/2)) candidates stored. The winning
# word is reconstructed via Zeta9/Matrix3 classes and checked before exact synthesis.
# =============================================================================

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple
from qutrit_t_exact_synthesis import (
    Zeta9,
    Matrix3,
    Exact_Synthesizer,
    IDENTITY,
    Coeff6,
    LeftFactor,
    TerminalElement,
    SynthesisResult,
)
from scipy.spatial import cKDTree as _cKDTree
import math as _math
import numpy as _np

X_01 = Matrix3.from_rows(((0, 1, 0), (1, 0, 0), (0, 0, 1)))
ZERO  = Zeta9.integer(0)
ONE   = Zeta9.integer(1)
_S_EXACT = (ONE, -ONE, ZERO)
_S_NUMERIC = _np.array((1.0 + 0.0j, -1.0 + 0.0j, 0.0 + 0.0j), dtype=complex)

def _matrix_numeric(matrix: Matrix3) -> _np.ndarray:
    return _np.asarray(matrix.to_complex(), dtype=complex)

def _exact_matvec(
    matrix: Matrix3,
    vector: Tuple[Zeta9, Zeta9, Zeta9],
) -> Tuple[Zeta9, Zeta9, Zeta9]:
    return tuple(
        sum(
            (matrix.rows[i][j] * vector[j] for j in range(3)),
            ZERO,
        )
        for i in range(3)
    )

# Exact projective line key for norm sqrt(2) vectors
# Recall [v] = [w] iff vv^* = ww^*
def _exact_line_key(
    vector: Tuple[Zeta9, Zeta9, Zeta9],
) -> Tuple[Tuple[Coeff6, int], ...]:
    projector_without_half = Matrix3.from_rows(
        [
            [
                vector[i] * vector[j].conjugate()
                for j in range(3)
            ]
            for i in range(3)
        ]
    )
    return projector_without_half.exact_key()


@dataclass(frozen=True, slots=True)
class _CleavedTerminalSeed:
    terminal: TerminalElement
    vector_exact: Tuple[Zeta9, Zeta9, Zeta9]
    vector_numeric: Tuple[complex, complex, complex]

# Collapses 162 T^a P to 27 distinct projective lines
def _build_terminal_seeds() -> Tuple[_CleavedTerminalSeed, ...]:
    by_line: Dict[
        Tuple[Tuple[Coeff6, int], ...],
        _CleavedTerminalSeed,
    ] = {}

    for terminal in Exact_Synthesizer.terminals.values():
        vector_exact = _exact_matvec(terminal.matrix, _S_EXACT)
        line_key = _exact_line_key(vector_exact)
        if line_key not in by_line:
            by_line[line_key] = _CleavedTerminalSeed(
                terminal=terminal,
                vector_exact=vector_exact,
                vector_numeric=tuple(
                    entry.to_complex() for entry in vector_exact
                ),
            )

    seeds = tuple(by_line.values())
    if len(seeds) != 27:
        raise ArithmeticError(
            f"Expected 27 exact terminal projective lines, found {len(seeds)}."
        )
    return seeds


_cleaved_terminal_seeds = _build_terminal_seeds()

# The 9 prefixes T^n H'_i, n=0,1,2
_cleaved_prefixes: Tuple[LeftFactor, ...] = tuple(
    Exact_Synthesizer.left_factors
)

# The 6 syllables T^n H'_i, n=1,2
_cleaved_syllables: Tuple[LeftFactor, ...] = tuple(
    factor
    for factor in Exact_Synthesizer.left_factors
    if factor.t_power != 0
)

# Numeric is to later calculate error
_cleaved_prefixes_num = _np.asarray(
    [_matrix_numeric(factor.matrix) for factor in _cleaved_prefixes],
    dtype=complex,
)

_cleaved_syllables_num = _np.asarray(
    [_matrix_numeric(factor.matrix) for factor in _cleaved_syllables],
    dtype=complex,
)

# Adjoint
_cleaved_prefix_adj_num = _np.conjugate(
    _np.swapaxes(_cleaved_prefixes_num, 1, 2)
)

_cleaved_syllables_adj_num = _np.conjugate(
    _np.swapaxes(_cleaved_syllables_num, 1, 2)
)

_cleaved_seed_num = _np.asarray(
    [seed.vector_numeric for seed in _cleaved_terminal_seeds],
    dtype=complex,
)

def _target_axis(theta: float) -> _np.ndarray:
    return _np.asarray(
        (
            _np.exp(1j * theta / 2.0),
            -1.0 + 0.0j,
            0.0 + 0.0j,
        ),
        dtype=complex,
    )

# Embed the projective vectors into R^18 via P_v = vv^*/2
# Then utilize P being Hermitian to store half of them, thus into R^9
# Minor note: euclidean dist of vectors = frobenius dist of matrices
def _projector_embedding(vectors: _np.ndarray) -> _np.ndarray:
    vectors = _np.asarray(vectors, dtype=complex)

    P = (vectors[:, :, None] * _np.conjugate(vectors[:, None, :]) / 2.0)
    sqrt2 = _math.sqrt(2.0)

    return _np.column_stack((
        P[:, 0, 0].real,
        P[:, 1, 1].real,
        P[:, 2, 2].real,

        sqrt2 * P[:, 0, 1].real,
        sqrt2 * P[:, 0, 1].imag,

        sqrt2 * P[:, 0, 2].real,
        sqrt2 * P[:, 0, 2].imag,

        sqrt2 * P[:, 1, 2].real,
        sqrt2 * P[:, 1, 2].imag,
    ))

# There are 6 syllables
def _decode_base6(code: int, length: int) -> Tuple[int, ...]:
    digits = [0] * length
    value = int(code)
    for position in range(length - 1, -1, -1):
        digits[position] = value % 6
        value //= 6
    if value:
        raise ArithmeticError("Base-6 decoding overflow.")
    return tuple(digits)

# k varies, so we have A have the left k blocks, B the rest
# Thus |A| = 9*6^(k-1), |B| = 27*6^(h-k)
def _cleaved_half_counts(h: int, k: int) -> Tuple[int, int]:
    if not (1 <= k <= h):
        raise ValueError("Need 1 <= k <= h.")
    left = 9 * (6 ** (k - 1))
    right = 27 * (6 ** (h - k))
    return left, right

# Choose k
def choose_split(h: int) -> int:
    return min(
        range(1, h + 1),
        key=lambda k: max(_cleaved_half_counts(h, k)),
    )

# Generate every A^* z. Returns vectors, first_indices, inner_codes
# inner_codes are blocks C_1 ... C_(k-1) in base 6
def _generate_left_half(
    theta: float,
    k: int,
) -> Tuple[_np.ndarray, _np.ndarray, _np.ndarray]:
    if k < 1:
        raise ValueError("Left half must contain the first factor.")

    z = _target_axis(theta)

    # A=F_0 initially, so A^*z=F_0^*z.
    vectors = _np.einsum(
        "fij,j->fi",
        _cleaved_prefix_adj_num,
        z,
    )
    first_indices = _np.arange(9, dtype=_np.int64)
    inner_codes = _np.zeros(9, dtype=_np.int64)

    # Append F_j to A s.t. (A F_j)^* z = F_j^* (A^* z)
    for _depth in range(1, k):
        old_vectors = vectors
        old_first = first_indices
        old_codes = inner_codes

        vector_parts = []
        first_parts = []
        code_parts = []

        for factor_index, adjoint in enumerate(
            _cleaved_syllables_adj_num
        ):
            vector_parts.append(old_vectors @ adjoint.T)
            first_parts.append(old_first)
            code_parts.append(old_codes * 6 + factor_index)

        vectors = _np.concatenate(vector_parts, axis=0)
        first_indices = _np.concatenate(first_parts)
        inner_codes = _np.concatenate(code_parts)

    return vectors, first_indices, inner_codes

# Generate Bs. Start from 27 terminal projectors
# Prepends interior_length syllables
# Again returns vectors, seed_indices, and factor_codes
# factor_codes are blocks C_k, ..., C_(h-1) in base 6
def _generate_right_half(
    interior_length: int,
) -> Tuple[_np.ndarray, _np.ndarray, _np.ndarray]:

    vectors = _cleaved_seed_num.copy()
    seed_indices = _np.arange(
        len(_cleaved_terminal_seeds),
        dtype=_np.int64,
    )
    factor_codes = _np.zeros(
        len(_cleaved_terminal_seeds),
        dtype=_np.int64,
    )

    depth = 0
    for _ in range(interior_length):
        old_vectors = vectors
        old_seeds = seed_indices
        old_codes = factor_codes

        vector_parts = []
        seed_parts = []
        code_parts = []

        # A newly prepended factor is a new most-significant base-6 digit.
        place_value = 6 ** depth

        for factor_index, factor_matrix in enumerate(
            _cleaved_syllables_num
        ):
            vector_parts.append(old_vectors @ factor_matrix.T)
            seed_parts.append(old_seeds)
            code_parts.append(
                factor_index * place_value + old_codes
            )

        vectors = _np.concatenate(vector_parts, axis=0)
        seed_indices = _np.concatenate(seed_parts)
        factor_codes = _np.concatenate(code_parts)
        depth += 1

    return vectors, seed_indices, factor_codes

# Actually code up modified Householder
@dataclass(frozen=True, slots=True)
class CleavedHouseholderResult:
    theta: float
    requested_epsilon: float
    exact_h_prime_count_of_g: int
    split_k: int
    left_half_count: int
    right_half_count: int
    overlap_score: float
    frobenius_error: float
    met_epsilon: bool
    g_factors: Tuple[LeftFactor, ...]
    g_terminal: TerminalElement
    g_matrix: Matrix3
    approximant: Matrix3
    exact_synthesis: SynthesisResult

    @property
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
        return (
            f"exact g H'-count: {self.exact_h_prime_count_of_g}\n"
            f"split k: {self.split_k}\n"
            f"left/right half sizes: "
            f"{self.left_half_count}/{self.right_half_count}\n"
            f"g normal-form word: {self.g_compact_word()}\n"
            f"overlap score: {self.overlap_score:.16g}\n"
            f"Frobenius error: {self.frobenius_error:.16g}\n"
            f"requested epsilon: {self.requested_epsilon:.16g}\n"
            f"meets epsilon: {self.met_epsilon}\n"
            f"exact synthesized approximant:\n"
            f"{self.exact_synthesis.summary()}"
        )


def _reconstruct_candidate(
    *,
    theta: float,
    epsilon: float,
    h: int,
    k: int,
    left_count: int,
    right_count: int,
    left_first_index: int,
    left_inner_code: int,
    right_seed_index: int,
    right_factor_code: int,
    overlap_score: float,
) -> CleavedHouseholderResult:

    left_inner_indices = _decode_base6(
        left_inner_code,
        k - 1,
    )
    right_inner_indices = _decode_base6(
        right_factor_code,
        h - k,
    )

    factors: List[LeftFactor] = [
        _cleaved_prefixes[int(left_first_index)]
    ]
    factors.extend(
        _cleaved_syllables[index]
        for index in left_inner_indices
    )
    factors.extend(
        _cleaved_syllables[index]
        for index in right_inner_indices
    )

    if len(factors) != h:
        raise ArithmeticError(
            f"Reconstructed {len(factors)} factors for h={h}."
        )

    terminal = _cleaved_terminal_seeds[
        int(right_seed_index)
    ].terminal

    g_matrix = IDENTITY
    for factor in factors:
        g_matrix = g_matrix @ factor.matrix
    g_matrix = g_matrix @ terminal.matrix

    approximant = (
        X_01
        @ g_matrix
        @ X_01
        @ g_matrix.adjoint()
    )

    if not approximant.is_unitary():
        raise ArithmeticError(
            "Approximant is not unitary."
        )

    # Direct numerical matrix error, independent of the KD-tree distance.
    target_matrix = _np.diag(
        (
            _np.exp(-1j * theta / 2.0),
            _np.exp(1j * theta / 2.0),
            1.0 + 0.0j,
        )
    )
    approximate_numeric = _np.asarray(
        approximant.to_complex(),
        dtype=complex,
    )
    direct_error = float(
        _np.linalg.norm(
            approximate_numeric - target_matrix,
            ord="fro",
        )
    )

    score_error = _math.sqrt(
        max(0.0, 8.0 * (1.0 - overlap_score))
    )
    if abs(direct_error - score_error) > 1e-8:
        raise ArithmeticError(
            "Overlap-derived and direct Frobenius errors disagree: "
            f"{score_error} versus {direct_error}."
        )

    exact_synthesis = Exact_Synthesizer.synthesize(
        approximant
    )

    return CleavedHouseholderResult(
        theta                    = theta,
        requested_epsilon        = epsilon,
        exact_h_prime_count_of_g = h,
        split_k                  = k,
        left_half_count          = left_count,
        right_half_count         = right_count,
        overlap_score            = overlap_score,
        frobenius_error          = direct_error,
        met_epsilon              = direct_error <= epsilon,
        g_factors                = tuple(factors),
        g_terminal               = terminal,
        g_matrix                 = g_matrix,
        approximant              = approximant,
        exact_synthesis          = exact_synthesis,
    )

# Searches over 27 suffix projective lines
def _best_terminal_only_candidate(
    theta: float,
    epsilon: float,
) -> CleavedHouseholderResult:
    z = _target_axis(theta)

    scores = _np.abs(
        _cleaved_seed_num @ _np.conjugate(z)
    ) ** 2 / 4.0

    best_index = int(_np.argmax(scores))
    best_score = float(scores[best_index])
    terminal = _cleaved_terminal_seeds[best_index].terminal

    g_matrix = terminal.matrix
    approximant = (
        X_01
        @ g_matrix
        @ X_01
        @ g_matrix.adjoint()
    )

    target_matrix = _np.diag(
        (
            _np.exp(-1j * theta / 2.0),
            _np.exp(1j * theta / 2.0),
            1.0 + 0.0j,
        )
    )
    direct_error = float(
        _np.linalg.norm(
            _np.asarray(approximant.to_complex(), dtype=complex)
            - target_matrix,
            ord="fro",
        )
    )

    exact_synthesis = Exact_Synthesizer.synthesize(
        approximant
    )

    return CleavedHouseholderResult(
        theta                    = theta,
        requested_epsilon        = epsilon,
        exact_h_prime_count_of_g = 0,
        split_k                  = 0,
        left_half_count          = 1,
        right_half_count         = len(_cleaved_terminal_seeds),
        overlap_score            = best_score,
        frobenius_error          = direct_error,
        met_epsilon              = direct_error <= epsilon,
        g_factors                = tuple(),
        g_terminal               = terminal,
        g_matrix                 = g_matrix,
        approximant              = approximant,
        exact_synthesis          = exact_synthesis,
    )


"""
We have householder_cleaved as the main function with these inputs:
---------------------------------------------------------------------
    theta: Target R_z angle in radians
    -------------
    epsilon: As a Frobenius error
    -------------
    min_h_prime_count, max_h_prime_count: [min, max] searched
        E.g. if lower levels assumed unnecessary or force timeout with crazy h's
    -------------
    max_half_states: Set "None" to disable, else puts safety cap to 
        prevent absurd runtimes
    -------------
    workers:
        Passed to scipy cKDTree.query.  -1 uses all available workers on
        SciPy versions supporting the argument.
    -------------
    return_best_if_not_found: If True, return best candidate even if 
        the candidate fails to be within requested epsilon-error
---------------------------------------------------------------------
Output: CleavedHouseholderResult or None.
"""
def householder_cleaved(
    theta: float,
    epsilon: float,
    *,
    max_h_prime_count: int = 20,
    min_h_prime_count: int = 0,
    max_half_states: Optional[int] = 10_000_000,
    workers: int = -1,
    verbose: bool = True,
    return_best_if_not_found: bool = True,
) -> Optional[CleavedHouseholderResult]:

    best_result: Optional[CleavedHouseholderResult] = None

    if min_h_prime_count == 0:
        result0 = _best_terminal_only_candidate(
            theta,
            epsilon,
        )
        best_result = result0

        if verbose:
            print(
                "h=0: "
                f"best_error={result0.frobenius_error:.12g}, "
                f"cumulative_best={result0.frobenius_error:.12g}"
            )

        if result0.met_epsilon:
            return result0

    first_h = max(1, min_h_prime_count)

    for h in range(first_h, max_h_prime_count + 1):
        k = choose_split(h)
        expected_left, expected_right = _cleaved_half_counts(
            h,
            k,
        )

        if max_half_states is not None:
            if max(expected_left, expected_right) > max_half_states:
                if verbose:
                    print(
                        f"Stopping before h={h}: balanced half sizes "
                        f"{expected_left}/{expected_right} exceed "
                        f"max_half_states={max_half_states}."
                    )
                break

        if verbose:
            print(
                f"h={h}: split k={k}, "
                f"left={expected_left}, right={expected_right} ..."
            )

        left_vectors, left_first, left_codes = (
            _generate_left_half(theta, k)
        )
        right_vectors, right_seeds, right_codes = (
            _generate_right_half(h - k)
        )

        if len(left_vectors) != expected_left:
            raise ArithmeticError(
                f"Expected {expected_left} left states, "
                f"generated {len(left_vectors)}."
            )
        if len(right_vectors) != expected_right:
            raise ArithmeticError(
                f"Expected {expected_right} right states, "
                f"generated {len(right_vectors)}."
            )

        right_embedding = _projector_embedding(
            right_vectors
        )
        tree = _cKDTree(right_embedding)

        left_embedding = _projector_embedding(
            left_vectors
        )

        try:
            distances, right_indices = tree.query(
                left_embedding,
                k=1,
                eps=0.0,
                workers=workers,
            )
        except TypeError:
            # Compatibility with older SciPy builds.
            distances, right_indices = tree.query(
                left_embedding,
                k=1,
                eps=0.0,
            )

        left_best_index = int(
            _np.argmin(distances)
        )
        right_best_index = int(
            right_indices[left_best_index]
        )

        # Compute score directly from the matched half-vectors rather than
        # inferring it from the KD-tree distance.
        u = left_vectors[left_best_index]
        v = right_vectors[right_best_index]
        inner = _np.vdot(u, v)
        score = float(
            min(
                1.0,
                max(0.0, abs(inner) ** 2 / 4.0),
            )
        )
        exact_h_error = _math.sqrt(
            max(0.0, 8.0 * (1.0 - score))
        )

        if (
            best_result is None
            or exact_h_error < best_result.frobenius_error
            or exact_h_error <= epsilon
        ):
            candidate = _reconstruct_candidate(
                theta=theta,
                epsilon=epsilon,
                h=h,
                k=k,
                left_count=expected_left,
                right_count=expected_right,
                left_first_index=int(
                    left_first[left_best_index]
                ),
                left_inner_code=int(
                    left_codes[left_best_index]
                ),
                right_seed_index=int(
                    right_seeds[right_best_index]
                ),
                right_factor_code=int(
                    right_codes[right_best_index]
                ),
                overlap_score=score,
            )

            if (
                best_result is None
                or candidate.frobenius_error
                < best_result.frobenius_error
            ):
                best_result = candidate

            if verbose:
                cumulative = (
                    best_result.frobenius_error
                    if best_result is not None
                    else candidate.frobenius_error
                )
                print(
                    f"  exact-h best error={candidate.frobenius_error:.12g}; "
                    f"cumulative best={cumulative:.12g}"
                )

            if candidate.met_epsilon:
                return candidate

        elif verbose:
            assert best_result is not None
            print(
                f"  exact-h best error={exact_h_error:.12g}; "
                f"cumulative best={best_result.frobenius_error:.12g}"
            )

        # Explicitly release the large arrays before the next depth.
        del left_vectors, left_first, left_codes
        del right_vectors, right_seeds, right_codes
        del left_embedding, right_embedding, tree
        del distances, right_indices

    if return_best_if_not_found:
        return best_result
    return None