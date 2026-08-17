"""
Pipeline for Qutrit Householder Search --> (Clifford+T) Decomposition

Given an epsilon, approximates Rz(theta) for randomly generated theta values
using the Householder Reflection search (T=True branch, over the cyclotomic
field of degree 9), then exactly synthesizes the approximation into a
Clifford+T word.

Returns a csv file with all magnitudes of
epsilon and resulting data for each decomposition: theta, epsilon,
synthesis error, T word, T count, and status/failure_reason for any case
that timed out or hit a decomposition error.
run: 
python -m unittest CT_qutrit_pipeline -v
"""

import csv
import math
import multiprocessing
import queue
import random
import unittest
from pathlib import Path

import numpy as np
from householder_search_qutrit_T import householder_search_qutrit_T

# log10(1/epsilon) from 1 to 7 -> epsilon = 1e-1 ... 1e-7
EPSILONS = (1.0, 0.1, 0.01)
GRID_SIZE = 1
C = 0.35

# Bumped up for the overnight full run -- some (theta, epsilon) combos are
# genuinely slow, not stuck; give them a fair shot instead of timing them
# out at the old 90s.
CASE_TIMEOUT_SECONDS = 300

T_CSV = Path("clifford_T_counts_alleps_TEST.csv")

# Set for reproducible grid angles across runs.
RANDOM_SEED = 9713448162


def _run_search(output_queue, theta, epsilon, c):
    try:
        output_queue.put(
            ("result", householder_search_qutrit_T(theta, epsilon, c))
        )
    except Exception:
        import traceback
        output_queue.put(("exception", traceback.format_exc()))


def _search_with_timeout(theta, epsilon, c, timeout_seconds):
    output_queue = multiprocessing.Queue()
    process = multiprocessing.Process(
        target=_run_search,
        args=(output_queue, theta, epsilon, c),
    )

    process.start()
    process.join(timeout_seconds)

    if process.is_alive():
        process.terminate()
        process.join()
        raise TimeoutError(
            f"Householder search timed out for "
            f"theta={theta}, epsilon={epsilon}"
        )

    try:
        kind, payload = output_queue.get_nowait()
    except queue.Empty as exc:
        raise RuntimeError(
            "Householder search exited without returning a value"
        ) from exc

    if kind == "exception":
        raise RuntimeError(payload)

    return payload


def _householder_result(theta, epsilon):
    result = _search_with_timeout(
        theta,
        epsilon,
        C,
        CASE_TIMEOUT_SECONDS,
    )

    if result is None:
        raise AssertionError(
            f"Householder search returned None for "
            f"theta={theta}, epsilon={epsilon}"
        )

    if len(result) != 3:
        raise AssertionError(
            "Expected householder_search to return (V, V_cof, f)"
        )

    V, V_cof, f = result

    target = np.diag(
        [
            np.exp(-1j * theta / 2),
            np.exp(1j * theta / 2),
            1.0,
        ]
    )

    error = float(np.linalg.norm(V - target, ord="fro"))

    if error > epsilon + 1e-9:
        raise AssertionError(
            f"Householder error {error} exceeds epsilon={epsilon}"
        )

    return V, V_cof, f, error


def _run_t_case(theta, epsilon):
    from Qutrit_Exact_Synthesis import (
        DEFAULT_SYNTHESIZER,
        matrix_from_householder,
    )

    V, V_cof, f, error = _householder_result(theta, epsilon)

    # Convert the Householder coefficient tensor into the exact
    # Clifford+T Matrix3 representation.
    t_matrix = matrix_from_householder(V_cof, f)

    # Check 1: does the exact conversion represent the same numerical V?
    t_matrix_complex = np.array(t_matrix.to_complex(), dtype=complex)

    np.testing.assert_allclose(
        t_matrix_complex,
        V,
        atol=1e-9,
        err_msg=(
            f"Householder coefficient conversion does not reproduce V: "
            f"theta={theta}, epsilon={epsilon}, f={f}"
        ),
    )

    # Check 2: is the converted matrix exactly unitary?
    if not t_matrix.is_unitary():
        raise AssertionError(
            "Converted Clifford+T matrix is not exactly unitary\n"
            f"theta={theta}\n"
            f"epsilon={epsilon}\n"
            f"f={f}\n"
            f"d_chi={t_matrix.chi_denominator_exponent()}"
        )

    # Check 3: run exact synthesis and report the precise failure stage.
    try:
        result = DEFAULT_SYNTHESIZER.synthesize(t_matrix)
    except Exception as exc:
        raise AssertionError(
            "Clifford+T synthesis failed\n"
            f"theta={theta}\n"
            f"epsilon={epsilon}\n"
            f"f={f}\n"
            f"exactly unitary={t_matrix.is_unitary()}\n"
            f"d_chi={t_matrix.chi_denominator_exponent()}\n"
            f"error={type(exc).__name__}: {exc}"
        ) from exc

    # Check 4: exact reconstruction.
    if result.reconstructed_matrix() != t_matrix:
        raise AssertionError(
            "Clifford+T synthesis did not exactly reconstruct its input"
        )

    return {
        "theta": float(theta),
        "epsilon": float(epsilon),
        "f": int(f),
        "error": error,
        "T_count": int(result.t_count),
        "T_word": result.compact_word(),
        "status": "ok",
        "failure_reason": "",
    }


def _run_t_case_safe(theta, epsilon):
    """
    Same as _run_t_case, but catches TimeoutError (a slow householder_search),
    RuntimeError (search-process bookkeeping failure), and AssertionError
    (a bad Householder/exact-synthesis conversion, a non-unitary matrix, a
    synthesize() failure, or an exact-reconstruction mismatch) and returns a
    failure record instead of raising, so a single bad case can never cost
    the rest of an overnight run. Every case gets a row in the CSV either
    way.
    """
    try:
        return _run_t_case(theta, epsilon)
    except TimeoutError as exc:
        return {
            "theta": float(theta),
            "epsilon": float(epsilon),
            "f": "",
            "error": "",
            "T_count": "",
            "T_word": "",
            "status": "timeout",
            "failure_reason": str(exc),
        }
    except RuntimeError as exc:
        return {
            "theta": float(theta),
            "epsilon": float(epsilon),
            "f": "",
            "error": "",
            "T_count": "",
            "T_word": "",
            "status": "runtime_error",
            "failure_reason": str(exc),
        }
    except AssertionError as exc:
        return {
            "theta": float(theta),
            "epsilon": float(epsilon),
            "f": "",
            "error": "",
            "T_count": "",
            "T_word": "",
            "status": "synthesis_error",
            "failure_reason": str(exc),
        }


def _write_csv(records, path):
    if not records:
        return

    with path.open("w", newline="") as output:
        writer = csv.DictWriter(
            output,
            fieldnames=tuple(records[0].keys()),
        )
        writer.writeheader()
        writer.writerows(records)


def _grid_angles():
    rng = random.Random(RANDOM_SEED)

    angles = [rng.uniform(-0.5 * math.pi, 0.5 * math.pi) for _ in range(GRID_SIZE)]

    unique = []
    for theta in angles:
        if not any(
            math.isclose(theta, old, abs_tol=1e-14)
            for old in unique
        ):
            unique.append(float(theta))

    return unique


class TestCliffordTGrid(unittest.TestCase):
    def test_full_grid(self):
        records = []

        for epsilon in EPSILONS:
            for theta in _grid_angles():
                records.append(_run_t_case_safe(theta, epsilon))
                # Write after every case, not just at the end, so an
                # overnight run that gets interrupted (crash, power loss,
                # manual stop) still leaves a usable partial CSV on disk.
                _write_csv(records, T_CSV)

        # Tally outcomes so it's immediately visible how the run went.
        counts = {}
        for record in records:
            counts[record["status"]] = counts.get(record["status"], 0) + 1

        total = len(records)
        print(f"\n=== Clifford+T grid summary ({total} cases) ===")
        for status, count in sorted(counts.items(), key=lambda kv: -kv[1]):
            print(f"  {status}: {count} ({100 * count / total:.1f}%)")


if __name__ == "__main__":
    multiprocessing.freeze_support()
    unittest.main()
