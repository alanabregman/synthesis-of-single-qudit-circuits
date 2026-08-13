"""
Pipeline for Qutrit Householder Search --> (C+R) Decomposition
Given an epsilon, approximates Rz(theta) for randomly generated theta values using Householder Reflection search, then decomposes approximation into (C+R) word.
Returns a csv file with all magnitudes of epsilon and resulting data for each decomposition: theta, epsilon, synthesis error, word decomposition, R gate count, and status/failure_reason 
for any case that timed out or hit a decomposition error, so a single bad case does not disrupt the data collection process.

@author KumkumNema
"""

import csv
import math
import multiprocessing
import queue
import random
import unittest
from pathlib import Path

import numpy as np
from householder_search import householder_search

EPSILONS = (1.0, 0.1, 0.01, 0.001, 0.0001, 0.00001, 0.000001, 0.0000001, 0.00000001, 0.000000001)
GRID_SIZE = 4
C = 0.35

# Bumped up for the overnight full run -- some (theta, epsilon) combos are
# genuinely slow, not stuck; give them a fair shot instead of timing them
# out at the old 90s.
CASE_TIMEOUT_SECONDS = 300

R_CSV = Path("clifford_R_counts_alleps_TEST.csv")

# Set for reproducible grid angles across runs.
RANDOM_SEED = 9713448162


def _run_search(output_queue, theta, epsilon, c):
    try:
        output_queue.put(
            ("result", householder_search(theta, epsilon, c))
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


def _run_r_case(theta, epsilon):
    from qutrit_exact_synthesisR import converter, CR_decomposition

    search_output = _householder_result(theta, epsilon)
    V_cof = search_output[1]
    f = search_output[2]
    error = search_output[3]

    V_Omega3 = converter(V_cof, f)
    tokens = CR_decomposition(V_Omega3)

    word = tokens[0]
    R_count = tokens[1] + tokens[2]

    return {
        "theta": float(theta),
        "epsilon": float(epsilon),
        "f": int(f),
        "error": error,
        "R_count": R_count,
        "C+R_word": word,
        "status": "ok",
        "failure_reason": "",
    }


def _run_r_case_safe(theta, epsilon):
    """
    Same as _run_r_case, but catches TimeoutError and RuntimeError (e.g. a
    slow householder_search, or a "No reducing gate found" error from
    CR_decomposition) and returns a failure record instead of raising, so a
    single bad case can never cost the rest of an overnight run. Every case
    gets a row in the CSV either way.
    """
    try:
        return _run_r_case(theta, epsilon)
    except TimeoutError as exc:
        return {
            "theta": float(theta),
            "epsilon": float(epsilon),
            "f": "",
            "error": "",
            "R_count": "",
            "C+R_word": "",
            "status": "timeout",
            "failure_reason": str(exc),
        }
    except RuntimeError as exc:
        return {
            "theta": float(theta),
            "epsilon": float(epsilon),
            "f": "",
            "error": "",
            "R_count": "",
            "C+R_word": "",
            "status": "no_reducing_gate" if "No reducing gate" in str(exc) else "runtime_error",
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


class TestCliffordRGrid(unittest.TestCase):
    def test_full_grid(self):
        records = []

        for epsilon in EPSILONS:
            for theta in _grid_angles():
                records.append(_run_r_case_safe(theta, epsilon))
                # Write after every case, not just at the end, so an
                # overnight run that gets interrupted (crash, power loss,
                # manual stop) still leaves a usable partial CSV on disk.
                _write_csv(records, R_CSV)

        # Tally outcomes so it's immediately visible how the run went.
        counts = {}
        for record in records:
            counts[record["status"]] = counts.get(record["status"], 0) + 1

        total = len(records)
        print(f"\n=== Clifford+R grid summary ({total} cases) ===")
        for status, count in sorted(counts.items(), key=lambda kv: -kv[1]):
            print(f"  {status}: {count} ({100 * count / total:.1f}%)")


if __name__ == "__main__":
    multiprocessing.freeze_support()
    unittest.main()
