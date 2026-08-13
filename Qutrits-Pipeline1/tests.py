import math
import multiprocessing
import os
import queue
import unittest

import numpy as np

from householder_search import householder_search, w

EPSILONS = (1, 0.1, 0.01)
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


def _run_search(output_queue, theta, epsilon, c):
    try:
        output_queue.put(("result", householder_search(theta, epsilon, c)))
    except Exception as exc:
        output_queue.put(("exception", repr(exc)))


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
            f"Search timed out for theta={theta}, epsilon={epsilon}"
        )

    try:
        kind, payload = output_queue.get_nowait()
    except queue.Empty as exc:
        raise RuntimeError(
            "Search process exited without returning a value"
        ) from exc

    if kind == "exception":
        raise RuntimeError(payload)

    return payload


def _reconstruct_from_coefficients(V_cof, f):
    V_cof = np.asarray(V_cof)
    if V_cof.shape != (3, 3, 3):
        raise AssertionError(
            f"Expected V_cof shape (3,3,3), got {V_cof.shape}"
        )

    return (
        V_cof[:, :, 0]
        + V_cof[:, :, 1] * w
        + V_cof[:, :, 2] * (w ** 2)
    ) / (3 ** f)


class RotationGridMixin:
    def assert_valid_search_result(self, theta, epsilon):
        result = _search_with_timeout(
            theta,
            epsilon,
            C,
            CASE_TIMEOUT_SECONDS,
        )

        self.assertIsNotNone(result)
        self.assertEqual(len(result), 3)

        V, V_cof, f = result

        self.assertEqual(np.asarray(V).shape, (3, 3))
        self.assertIsInstance(f, int)
        self.assertGreaterEqual(f, 0)

        target = np.diag(
            [
                np.exp(-1j * theta / 2),
                np.exp(1j * theta / 2),
                1.0,
            ]
        )

        error = np.linalg.norm(V - target, ord="fro")
        self.assertLessEqual(error, epsilon + 1e-9)

        V_from_coefficients = _reconstruct_from_coefficients(V_cof, f)
        np.testing.assert_allclose(
            V_from_coefficients,
            V,
            atol=1e-9,
        )

        np.testing.assert_allclose(
            V.conj().T @ V,
            np.eye(3),
            atol=1e-8,
        )


class TestSpecialRotationAngles(unittest.TestCase, RotationGridMixin):
    def test_special_and_near_special_angles(self):
        for epsilon in EPSILONS:
            for theta in SPECIAL_ANGLES:
                with self.subTest(theta=theta, epsilon=epsilon):
                    self.assert_valid_search_result(theta, epsilon)

'''
@unittest.skipUnless(
    os.environ.get("RUN_SLOW_GRID") == "1",
    "Set RUN_SLOW_GRID=1 to run the full grid",
)'''
class TestFullRotationGrid(unittest.TestCase, RotationGridMixin):
    def test_hundred_angles_for_three_epsilons(self):
        theta_values = list(
            np.linspace(
                -0.5*math.pi,
                0.5*math.pi,
                GRID_SIZE,
                endpoint=False,
            )
        )
        theta_values.extend(SPECIAL_ANGLES)

        unique_theta_values = []
        for theta in theta_values:
            if not any(
                math.isclose(theta, old, abs_tol=1e-14)
                for old in unique_theta_values
            ):
                unique_theta_values.append(float(theta))

        for epsilon in EPSILONS:
            for theta in unique_theta_values:
                with self.subTest(theta=theta, epsilon=epsilon):
                    self.assert_valid_search_result(theta, epsilon)


def test_negative_pi(self):
    theta = -math.pi

    for epsilon in (0.30, 0.20, 0.10):
        with self.subTest(epsilon=epsilon):
            V, V_cof, f = householder_search(
                theta,
                epsilon,
                1.0
            )

            target = np.diag([
                1j,
                -1j,
                1.0
            ])

            error = np.linalg.norm(
                V - target,
                ord="fro"
            )

            print(
                "theta =", theta,
                "epsilon =", epsilon,
                "f =", f,
                "error =", error
            )

            self.assertLessEqual(
                error,
                epsilon + 1e-9
            )

if __name__ == "__main__":
    multiprocessing.freeze_support()
    unittest.main()
