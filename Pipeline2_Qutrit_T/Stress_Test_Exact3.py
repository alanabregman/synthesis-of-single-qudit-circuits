"""
This is a stress test for Qutrit Exact Synthesis AND a demonstration
on how to use it. (1) We have a meager 1000 matrices randomly generated
from global phase * (finite combo of H, S, T gates) * mathcal(P), then
we PASS if the recomposing the decomposition obtains the original gate.
Note algorithmically, the decomposition MUST be in normal form or an
error occurs. (2) We also have 1000 randomly generated normal forms and
we pass in the reconstructed matrix. Then we PASS if the decomposition
obtains the original normal form. If any matrix fails, we FAIL the test.
"""

from __future__ import annotations

import random
import traceback
from typing import Sequence

import Qutrit_Exact_Synthesis as q


NUMBER_OF_TRIALS       = 1_000
MAX_RANDOM_WORD_LENGTH = 100        # Trial 1: How many letters to use
MAX_NORMAL_FORM_HEIGHT = 70         # Trial 2: How many H's to use
RANDOM_SEED            = 6023504447 # This is my phone number, please don't call me

# Multiply phase * matrices reported by exact synthesis
def _multiply_reported_decomposition(result: q.SynthesisResult) -> q.Matrix3:
    circuit_matrix = q.evaluate_tokens(result.compact_tokens())
    return circuit_matrix.scalar_multiply(result.global_phase)

def _format_tokens(tokens: Sequence[str]) -> str:
    return " ".join(tokens) if tokens else "I"

# Test 1: Randomly generate phase * some H, S, T, get decomposition, then obtain og matrix
def test_random_phase_hst_words(
    *,
    trials: int = NUMBER_OF_TRIALS,
    seed:   int = RANDOM_SEED,
    max_word_length: int = MAX_RANDOM_WORD_LENGTH,
) -> bool:
    rng = random.Random(seed)
    generators = ("H", "S", "T")

    for trial in range(1, trials + 1):
        word_length  = rng.randint(0, max_word_length)
        input_tokens = tuple(rng.choice(generators) for _ in range(word_length))
        phase_power  = rng.randrange(9)    # Recall it's zeta_9^(0 -> 9)
        input_phase  = q.ZETA**phase_power

        try:
            target = q.evaluate_tokens(input_tokens).scalar_multiply(input_phase) # Make target matrix
            result = q.DEFAULT_SYNTHESIZER.synthesize(target)                     # Decompose
            rebuilt = _multiply_reported_decomposition(result)                    # Rebuild matrix

            if rebuilt != target:
                print("TEST 1: FAIL")
                print(f"  Trial: {trial}/{trials}")
                print(f"  Input phase: zeta^{phase_power}")
                print(f"  Input word: {_format_tokens(input_tokens)}")
                print(f"  Synthesized word: {result.compact_word()}")
                print(
                    "  Synthesized phase: "
                    f"{result.global_phase.algebraic_string()}"
                )
                print("Multiplying the reported decomposition did not "
                      "recover the input matrix exactly.")
                return False
        except Exception as error:
            return False

    print(
        "TEST 1: PASS — "
        f"all {trials} random phase × H/S/T matrices were synthesized and "
        "reconstructed exactly."
    )
    return True

# Test 2: Have matrices already in normal form and see if the normal form is recoverable.
def test_random_normal_forms(
    *,
    trials:     int = NUMBER_OF_TRIALS,
    seed:       int = RANDOM_SEED + 1,
    max_height: int = MAX_NORMAL_FORM_HEIGHT,
) -> bool:
    rng         = random.Random(seed)
    synthesizer = q.DEFAULT_SYNTHESIZER

    for trial in range(1, trials + 1):
        height = rng.randint(0, max_height)

        # Initialize
        expected_left_factors: list[tuple[int, int]] = []
        target = q.IDENTITY
        for factor_index in range(height):

            # States initial T power can be 0, else the others must be T or T^2
            # Recall last H' is optional, thus must be allowed to be 0 as well
            t_power       = rng.randrange(3) if factor_index == 0 else rng.choice((1, 2))
            h_prime_index = rng.randrange(3)
            expected_left_factors.append((t_power, h_prime_index))
            target        = target @ (q.T.power(t_power) @ q.H_PRIME[h_prime_index])

        # Randomly choose and record terminal element, then append to target matrix
        terminal = rng.choice(tuple(synthesizer.terminals.values()))
        target   = target @ terminal.matrix

        expected_terminal = (
            terminal.t_power,
            terminal.p_element.v,
            terminal.p_element.s,
            terminal.p_element.x,
            terminal.p_element.z,
        )

        # Finally, add randomized global phase
        phase_power    = rng.randrange(9)
        expected_phase = q.ZETA ** phase_power
        target = target.scalar_multiply(expected_phase)

        try:

            # Exactly synthesis
            result = synthesizer.synthesize(target)

            # Get left factors
            recovered_left_factors = [
                (factor.t_power, factor.h_prime_index)
                for factor in result.left_factors
            ]

            # Get terminal
            recovered_terminal = (
                result.terminal.t_power,
                result.terminal.p_element.v,
                result.terminal.p_element.s,
                result.terminal.p_element.x,
                result.terminal.p_element.z,
            )

            # Rebuild matrix from proposed normal form decomposition
            rebuilt = _multiply_reported_decomposition(result)

            # See if proposed global phase, left factors, terminal element are what was indeed used
            phase_matches      = (result.global_phase == expected_phase)
            left_factors_match = (recovered_left_factors == expected_left_factors)
            terminal_matches   = (recovered_terminal == expected_terminal)

            # Return TRUE/FALSE of original and reconstructed are the same
            multiplication_matches = rebuilt == target

            # If fail, show example that broke it
            if not (left_factors_match
                    and terminal_matches
                    and phase_matches
                    and multiplication_matches
            ):
                print("TEST 2: FAIL")
                print(f"  Trial: {trial}/{trials}")
                print(f"  Generated height: {height}")
                print(f"  Expected phase: zeta^{phase_power}")
                print(f"  Recovered phase: {result.global_phase.algebraic_string()}")
                print(f"  Expected left factors: {expected_left_factors}")
                print(f"  Recovered left factors: {recovered_left_factors}")
                print(f"  Expected terminal (a,v,s,x,z): {expected_terminal}")
                print(f"  Recovered terminal (a,v,s,x,z): {recovered_terminal}")
                print(f"  Matrix multiplication matches: {multiplication_matches}")
                return False
        except Exception as error:
            return False

    print(
        "TEST 2: PASS — "
        f"all {trials} random canonical normal forms were recovered exactly "
        "and reconstructed exactly."
    )
    return True


def main() -> int:
    first_passed  = test_random_phase_hst_words()
    second_passed = test_random_normal_forms()
    return 0 if first_passed and second_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
