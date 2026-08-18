"""
Tests for the qutrit Clifford+R Householder search.

Fast smoke tests run by default. Deterministic random-angle tests are opt-in:

    RUN_RANDOM_QUTRIT_R=1 pytest -v test_qutrit_R_householder.py

Optional environment variables:
    QUTRIT_R_RANDOM_CASES      number of random angles per epsilon (default: 100)
    QUTRIT_R_RANDOM_EPSILON    comma-separated epsilons (default: 1,0.1,0.01)
    QUTRIT_R_CASE_TIMEOUT      timeout per search in seconds (default: 120)
"""

from __future__ import annotations

import math
import multiprocessing
import os
import queue

import numpy as np
import pytest

from householder_search_qutrit_r import householder_search_qutrit_r


C = 0.35
CASE_TIMEOUT = int(os.environ.get("QUTRIT_R_CASE_TIMEOUT", "120"))
OMEGA3 = np.exp(2j * np.pi / 3)

RANDOM_COUNT = int(
    os.environ.get("QUTRIT_R_RANDOM_CASES", "100")
)

RANDOM_EPSILONS = tuple(
    float(value.strip())
    for value in os.environ.get(
        "QUTRIT_R_RANDOM_EPSILON",
        "1,0.1,0.01",
    ).split(",")
    if value.strip()
)

RNG = np.random.default_rng(20260816)

RANDOM_ANGLES = tuple(
    float(theta)
    for theta in RNG.uniform(
        -math.pi / 2,
        math.pi / 2,
        size=RANDOM_COUNT,
    )
)

RANDOM_CASES = tuple(
    pytest.param(
        theta,
        epsilon,
        id=f"eps={epsilon:g}-angle={index:03d}-theta={theta:+.6f}",
    )
    for epsilon in RANDOM_EPSILONS
    for index, theta in enumerate(RANDOM_ANGLES)
)


def _target_rotation(theta: float) -> np.ndarray:
    return np.diag(
        [
            np.exp(-1j * theta / 2),
            np.exp(1j * theta / 2),
            1.0,
        ]
    )


def _all_exact_integers(array: np.ndarray) -> bool:
    for value in np.asarray(array, dtype=object).flat:
        try:
            integer_value = int(value)
        except (TypeError, ValueError, OverflowError):
            return False

        if value != integer_value:
            return False

    return True


def _reconstruct_from_coefficients(
    V_cof: np.ndarray,
    f: int,
) -> np.ndarray:
    V_cof = np.asarray(V_cof, dtype=object)

    if V_cof.shape != (3, 3, 3):
        raise ValueError(
            f"Expected V_cof shape (3, 3, 3), got {V_cof.shape}"
        )

    coefficients = np.asarray(V_cof, dtype=complex)

    numerator = sum(
        coefficients[:, :, k] * OMEGA3**k
        for k in range(3)
    )

    return numerator / (3**f)


def _validate_result(
    result,
    *,
    theta: float,
    epsilon: float,
) -> None:
    assert result is not None
    assert isinstance(result, (tuple, list))
    assert len(result) == 3

    V, V_cof, f = result

    V = np.asarray(V, dtype=complex)
    V_cof = np.asarray(V_cof, dtype=object)

    assert V.shape == (3, 3)
    assert int(f) >= 0
    assert V_cof.shape == (3, 3, 3)
    assert _all_exact_integers(V_cof)

    target = _target_rotation(theta)

    approximation_error = np.linalg.norm(
        V - target,
        ord="fro",
    )

    assert approximation_error <= epsilon + 1e-9

    unitary_error = np.linalg.norm(
        V.conj().T @ V - np.eye(3),
        ord="fro",
    )

    assert unitary_error <= 1e-8

    reconstructed = _reconstruct_from_coefficients(
        V_cof,
        int(f),
    )

    reconstruction_error = np.linalg.norm(
        reconstructed - V,
        ord="fro",
    )

    assert reconstruction_error <= 1e-8


def _search_worker(
    output_queue: multiprocessing.Queue,
    theta: float,
    epsilon: float,
    c: float,
) -> None:
    try:
        output_queue.put(
            (
                "ok",
                householder_search_qutrit_r(
                    theta,
                    epsilon,
                    c,
                ),
            )
        )
    except BaseException as exc:
        output_queue.put(("error", repr(exc)))


def _search_with_timeout(
    theta: float,
    epsilon: float,
    c: float = C,
    timeout_seconds: int = CASE_TIMEOUT,
):
    output_queue: multiprocessing.Queue = multiprocessing.Queue()

    process = multiprocessing.Process(
        target=_search_worker,
        args=(
            output_queue,
            theta,
            epsilon,
            c,
        ),
    )

    process.start()
    process.join(timeout_seconds)

    if process.is_alive():
        process.terminate()
        process.join()

        raise TimeoutError(
            "Qutrit Clifford+R search timed out for "
            f"theta={theta}, epsilon={epsilon}, c={c}"
        )

    try:
        status, payload = output_queue.get(timeout=1)
    except queue.Empty as exc:
        raise RuntimeError(
            "Qutrit Clifford+R worker exited without returning a result; "
            f"exitcode={process.exitcode}"
        ) from exc
    finally:
        output_queue.close()
        output_queue.join_thread()

    if status == "error":
        raise RuntimeError(payload)

    return payload


def test_input_validation():
    with pytest.raises(ValueError):
        householder_search_qutrit_R(0.0, 0.1, 0.0)

    with pytest.raises(ValueError):
        householder_search_qutrit_R(0.0, 0.1, 1.01)

    with pytest.raises(ValueError):
        householder_search_qutrit_R(0.0, 0.0, C)

    with pytest.raises(ValueError):
        householder_search_qutrit_R(0.0, -0.1, C)


@pytest.mark.parametrize(
    ("theta", "epsilon"),
    [
        pytest.param(
            0.0,
            1.0,
            id="theta=0-eps=1",
        ),
        pytest.param(
            1e-8,
            0.1,
            id="theta=near-zero-eps=0.1",
        ),
        pytest.param(
            math.pi / 4,
            0.1,
            id="theta=pi-over-4-eps=0.1",
        ),
        pytest.param(
            -math.pi / 4,
            0.1,
            id="theta=-pi-over-4-eps=0.1",
        ),
    ],
)
def test_smoke_searches(
    theta: float,
    epsilon: float,
):
    result = _search_with_timeout(
        theta,
        epsilon,
    )

    _validate_result(
        result,
        theta=theta,
        epsilon=epsilon,
    )


@pytest.mark.skipif(
    os.environ.get("RUN_RANDOM_QUTRIT_R") != "1",
    reason=(
        "Set RUN_RANDOM_QUTRIT_R=1 to run "
        "deterministic random-angle tests."
    ),
)
@pytest.mark.parametrize(
    ("theta", "epsilon"),
    RANDOM_CASES,
)
def test_random_angle(
    theta: float,
    epsilon: float,
):
    result = _search_with_timeout(
        theta,
        epsilon,
    )

    _validate_result(
        result,
        theta=theta,
        epsilon=epsilon,
    )


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(
        pytest.main(
            [
                "-v",
                __file__,
            ]
        )
    )
    unittest.main()
