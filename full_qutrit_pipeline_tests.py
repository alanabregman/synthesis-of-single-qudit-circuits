"""
These tests compare exact Clifford+T and Clifford+R decompositions of matrices
returned by the Householder search for various values of theta over three different epsilon values.

Expected Householder return:
    V, V_cof, f = householder_search(theta, epsilon, c)

Run the special-angle integration test:
    python -m unittest -v test_decomposition_comparison.py

Run the complete grid:
    RUN_DECOMPOSITION_GRID=1 python -m unittest -v test_decomposition_comparison.py
"""


import csv
import math
import multiprocessing
import os
import queue
import statistics
import unittest
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from householder_search import householder_search


EPSILONS = (1.0, 0.1, 0.01)
GRID_SIZE = 100
C = 0.35
CASE_TIMEOUT_SECONDS = 60

SPECIAL_ANGLES = (
    0.0,
    1e-8,
    -1e-8,
    2 * math.pi / 3,
    2 * math.pi / 3 + 1e-8,
    2 * math.pi / 3 - 1e-8,
    -2 * math.pi / 3,
    -2 * math.pi / 3 + 1e-8,
    -2 * math.pi / 3 - 1e-8,
)

R_CSV = Path("clifford_R_counts.csv")
T_CSV = Path("clifford_T_counts.csv")

R_SCALING_PLOT = Path("clifford_R_count_scaling.png")
T_SCALING_PLOT = Path("clifford_T_count_scaling.png")

R_ANGLE_PLOT = Path("clifford_R_count_vs_angle.png")
T_ANGLE_PLOT = Path("clifford_T_count_vs_angle.png")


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


def _count_nontrivial_r(tokens):
    return sum(
        1
        for token in tokens
        if token
        and token[0] == "R"
        and len(token) >= 2
        and int(token[1]) % 2 != 0
    )


def _run_r_case(theta, epsilon):
    # Lazy import: a failure in Clifford+T cannot affect this path.
    from qutrit_exact_synthesisR import (
        converter,
        decomposition,
    )

    V, V_cof, f, error = _householder_result(theta, epsilon)

    householder_result = (V, V_cof, f)
    exact_matrix = converter(householder_result)
    tokens = decomposition(exact_matrix)

    return {
        "theta": float(theta),
        "theta_over_pi": float(theta / math.pi),
        "epsilon": float(epsilon),
        "f": int(f),
        "error": error,
        "R_count": int(_count_nontrivial_r(tokens)),
        "R_word": repr(tokens),
    }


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
    t_matrix_complex = np.array(
        t_matrix.to_complex(),
        dtype=complex
    )

    np.testing.assert_allclose(
        t_matrix_complex,
        V,
        atol=1e-9,
        err_msg=(
            f"Householder coefficient conversion does not reproduce V: "
            f"theta={theta}, epsilon={epsilon}, f={f}"
        )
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
        "theta_over_pi": float(theta / math.pi),
        "epsilon": float(epsilon),
        "f": int(f),
        "error": error,
        "T_count": int(result.t_count),
        "T_word": result.compact_word(),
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


def _mean_and_standard_error(values):
    values = np.asarray(values, dtype=float)
    mean = float(np.mean(values))

    if len(values) <= 1:
        return mean, 0.0

    error = float(
        np.std(values, ddof=1) / math.sqrt(len(values))
    )
    return mean, error


def _plot_scaling(records, count_key, label, path):
    epsilon_values = sorted(
        {record["epsilon"] for record in records},
        reverse=True,
    )

    x_values = []
    means = []
    errors = []

    for epsilon in epsilon_values:
        subset = [
            record[count_key]
            for record in records
            if math.isclose(
                record["epsilon"],
                epsilon,
                abs_tol=1e-15,
            )
        ]

        mean, standard_error = _mean_and_standard_error(subset)

        x_values.append(math.log10(1.0 / epsilon))
        means.append(mean)
        errors.append(standard_error)

    figure, axis = plt.subplots()

    axis.errorbar(
        x_values,
        means,
        yerr=errors,
        marker="o",
        capsize=4,
        label=label,
    )

    if len(set(x_values)) >= 2:
        slope, intercept = np.polyfit(x_values, means, 1)
        fit_x = np.linspace(min(x_values), max(x_values), 200)

        axis.plot(
            fit_x,
            intercept + slope * fit_x,
            label=(
                f"fit: {intercept:.3f} + "
                f"{slope:.3f} log10(1/epsilon)"
            ),
        )

    axis.set_xlabel("log10(1/epsilon)")
    axis.set_ylabel(f"Mean {label} count")
    axis.set_title(f"{label} count scaling")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=300)
    plt.close(figure)


def _plot_angle(records, count_key, label, path):
    figure, axis = plt.subplots()

    for epsilon in sorted(
        {record["epsilon"] for record in records},
        reverse=True,
    ):
        subset = sorted(
            (
                record
                for record in records
                if math.isclose(
                    record["epsilon"],
                    epsilon,
                    abs_tol=1e-15,
                )
            ),
            key=lambda record: record["theta"],
        )

        axis.plot(
            [record["theta_over_pi"] for record in subset],
            [record[count_key] for record in subset],
            marker=".",
            linestyle="none",
            label=f"epsilon={epsilon:g}",
        )

    axis.set_xlabel("theta / pi")
    axis.set_ylabel(f"{label} count")
    axis.set_title(f"{label} count versus angle")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=300)
    plt.close(figure)


def _print_summary(records, count_key, label):
    print(f"\n{label} summary")

    for epsilon in EPSILONS:
        values = [
            record[count_key]
            for record in records
            if math.isclose(
                record["epsilon"],
                epsilon,
                abs_tol=1e-15,
            )
        ]

        if values:
            print(
                f"epsilon={epsilon}: "
                f"cases={len(values)}, "
                f"min={min(values)}, "
                f"mean={statistics.mean(values):.3f}, "
                f"max={max(values)}"
            )


def _grid_angles():
    angles = list(
        np.linspace(
            -0.5*math.pi,
            0.5*math.pi,
            GRID_SIZE,
            endpoint=False,
        )
    )
    angles.extend(SPECIAL_ANGLES)

    unique = []
    for theta in angles:
        if not any(
            math.isclose(theta, old, abs_tol=1e-14)
            for old in unique
        ):
            unique.append(float(theta))

    return unique


class TestCliffordR(unittest.TestCase):
    def test_special_angles(self):
        records = []

        for epsilon in EPSILONS:
            for theta in SPECIAL_ANGLES:
                with self.subTest(theta=theta, epsilon=epsilon):
                    record = _run_r_case(theta, epsilon)
                    self.assertGreaterEqual(record["R_count"], 0)
                    records.append(record)

        _write_csv(records, R_CSV)
        _plot_scaling(
            records,
            "R_count",
            "R",
            R_SCALING_PLOT,
        )
        _plot_angle(
            records,
            "R_count",
            "R",
            R_ANGLE_PLOT,
        )
        _print_summary(records, "R_count", "Clifford+R")


class TestCliffordT(unittest.TestCase):
    def test_special_angles(self):
        records = []

        for epsilon in EPSILONS:
            for theta in SPECIAL_ANGLES:
                with self.subTest(theta=theta, epsilon=epsilon):
                    record = _run_t_case(theta, epsilon)
                    self.assertGreaterEqual(record["T_count"], 0)
                    records.append(record)

        _write_csv(records, T_CSV)
        _plot_scaling(
            records,
            "T_count",
            "T",
            T_SCALING_PLOT,
        )
        _plot_angle(
            records,
            "T_count",
            "T",
            T_ANGLE_PLOT,
        )
        _print_summary(records, "T_count", "Clifford+T")


@unittest.skipUnless(
    os.environ.get("RUN_R_GRID") == "1",
    "Set RUN_R_GRID=1 to run the Clifford+R grid",
)
class TestCliffordRGrid(unittest.TestCase):
    def test_full_grid(self):
        records = []

        for epsilon in EPSILONS:
            for theta in _grid_angles():
                with self.subTest(theta=theta, epsilon=epsilon):
                    records.append(_run_r_case(theta, epsilon))

        _write_csv(records, R_CSV)
        _plot_scaling(
            records,
            "R_count",
            "R",
            R_SCALING_PLOT,
        )
        _plot_angle(
            records,
            "R_count",
            "R",
            R_ANGLE_PLOT,
        )
        _print_summary(records, "R_count", "Clifford+R")


@unittest.skipUnless(
    os.environ.get("RUN_T_GRID") == "1",
    "Set RUN_T_GRID=1 to run the Clifford+T grid",
)
class TestCliffordTGrid(unittest.TestCase):
    def test_full_grid(self):
        records = []

        for epsilon in EPSILONS:
            for theta in _grid_angles():
                with self.subTest(theta=theta, epsilon=epsilon):
                    records.append(_run_t_case(theta, epsilon))

        _write_csv(records, T_CSV)
        _plot_scaling(
            records,
            "T_count",
            "T",
            T_SCALING_PLOT,
        )
        _plot_angle(
            records,
            "T_count",
            "T",
            T_ANGLE_PLOT,
        )
        _print_summary(records, "T_count", "Clifford+T")


if __name__ == "__main__":
    multiprocessing.freeze_support()
    unittest.main()
