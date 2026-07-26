from unittest.mock import patch
import enumerate_candidates as enum_module
import householder_search as search_module
import solve_norm as norm_module
import math
import multiprocessing
import queue
import unittest
import numpy as np
from householder_search import householder_search

class TestSolveNormAlgorithm(unittest.TestCase):
    """Compare solve_norm against an independent brute-force oracle."""

    @staticmethod
    def has_eisenstein_norm(N):
        if N < 0:
            return False

        # N(a+b*omega) = a^2 - ab + b^2.
        limit = math.ceil(2 * math.sqrt(max(N, 1))) + 1
        for a in range(-limit, limit + 1):
            for b in range(-limit, limit + 1):
                if a*a - a*b + b*b == N:
                    return True
        return False

    def test_solve_norm_matches_brute_force_for_small_N(self):
        for N in range(0, 101):
            with self.subTest(N=N):
                result = norm_module.solve_norm(N)
                expected_to_exist = self.has_eisenstein_norm(N)

                self.assertEqual(result is not None, expected_to_exist)

                if result is not None:
                    self.assertAlmostEqual(abs(result)**2, N, places=8)

    def test_negative_norm_returns_none(self):
        self.assertIsNone(norm_module.solve_norm(-1))


class TestEnumerationAlgorithm(unittest.TestCase):
    """Compare enumerate_candidates with direct brute-force enumeration."""

    @staticmethod
    def brute_force_candidates(theta, epsilon, f):
        scale = 3 ** math.ceil(f / 2)
        r1 = scale * (1 - epsilon**2 / 2)
        r2 = scale

        # Every coordinate has absolute value at most r2.
        doubled_limit = math.ceil(2 * r2)
        expected = set()

        for P1 in range(-doubled_limit, doubled_limit + 1):
            p1 = P1 / 2

            for Q1 in range(-doubled_limit, doubled_limit + 1):
                q1 = Q1 / 2

                if (P1 + Q1) % 2 != 0:
                    continue

                for P2 in range(-doubled_limit, doubled_limit + 1):
                    p2 = P2 / 2

                    for Q2 in range(-doubled_limit, doubled_limit + 1):
                        q2 = Q2 / 2

                        if (P2 + Q2) % 2 != 0:
                            continue

                        norm_squared = (
                            p1**2 + 3*q1**2
                            + p2**2 + 3*q2**2
                        )

                        cap_value = (
                            p1*math.cos(theta)
                            + math.sqrt(3)*q1*math.sin(theta)
                            - p2
                        ) / math.sqrt(2)

                        if (
                            norm_squared <= r2**2 + 1e-10
                            and cap_value >= r1 - 1e-10
                        ):
                            expected.add((p1, q1, p2, q2))

        return expected

    def check_enumeration_against_brute_force(self, theta, epsilon, f):
        actual = {
            tuple(candidate)
            for candidate in enum_module.enumerate_candidates(
                theta, epsilon, f
            )
        }
        expected = self.brute_force_candidates(theta, epsilon, f)

        self.assertSetEqual(actual, expected)

    def test_positive_cosine_case(self):
        self.check_enumeration_against_brute_force(
            theta=math.pi/6,
            epsilon=0.4,
            f=1,
        )

    def test_zero_cosine_case(self):
        self.check_enumeration_against_brute_force(
            theta=math.pi/2,
            epsilon=0.4,
            f=1,
        )

    def test_negative_cosine_case(self):
        self.check_enumeration_against_brute_force(
            theta=2*math.pi/3,
            epsilon=0.4,
            f=1,
        )


class TestHouseholderSearchAlgorithm(unittest.TestCase):
    """Test the search logic with controlled candidate and norm outputs."""

    def test_rejects_illegal_c(self):
        self.assertIsNone(
            search_module.householder_search(
                theta=0.0,
                epsilon=0.1,
                c=0.0,
            )
        )
        self.assertIsNone(
            search_module.householder_search(
                theta=0.0,
                epsilon=0.1,
                c=1.1,
            )
        )

    @patch.object(search_module, "solve_norm")
    @patch.object(search_module, "enumerate_candidates")
    def test_returns_matrix_when_candidate_passes(
        self,
        mock_enumerate,
        mock_solve_norm,
    ):
        # y=(1,0,0,0) gives x=(1,0,0,0), hence at f=0:
        # v1=1, v2=0, remaining norm=0, and v3=0.
        mock_enumerate.return_value = [[1.0, 0.0, 0.0, 0.0]]
        mock_solve_norm.return_value = 0.0 + 0.0j

        # A large epsilon makes the final approximation test pass.
        result = search_module.householder_search(
            theta=0.0,
            epsilon=3.0,
            c=1.0,
        )

        self.assertIsNotNone(result)
        self.assertEqual(result.shape, (3, 3))

        mock_enumerate.assert_called()
        mock_solve_norm.assert_called_with(0)

    @patch.object(search_module, "solve_norm")
    @patch.object(search_module, "enumerate_candidates")
    def test_skips_candidate_when_norm_equation_fails(
        self,
        mock_enumerate,
        mock_solve_norm,
    ):
        # First f: candidate exists, but norm completion fails.
        # Second f: raise an exception so the test proves the loop advanced.
        mock_enumerate.side_effect = [
            [[1.0, 0.0, 0.0, 0.0]],
            RuntimeError("advanced to the next f"),
        ]
        mock_solve_norm.return_value = None

        with self.assertRaisesRegex(
            RuntimeError,
            "advanced to the next f",
        ):
            search_module.householder_search(
                theta=0.0,
                epsilon=0.1,
                c=1.0,
            )

        self.assertEqual(mock_enumerate.call_count, 2)
        mock_solve_norm.assert_called_once_with(0)


def run_search(output_queue, theta, epsilon, c):
    """
    Run householder_search in a separate process so a failed search cannot
    make the unit-test suite hang forever.
    """
    try:
        result = householder_search(theta, epsilon, c)
        output_queue.put(("result", result))
    except Exception as exc:
        output_queue.put(("exception", repr(exc)))


class TestReturnedRotationMatrices(unittest.TestCase):

    def call_search_with_timeout(
        self,
        theta,
        epsilon,
        c=1.0,
        timeout_seconds=15,
    ):
        output_queue = multiprocessing.Queue()
        process = multiprocessing.Process(
            target=run_search,
            args=(output_queue, theta, epsilon, c),
        )

        process.start()
        process.join(timeout_seconds)

        if process.is_alive():
            process.terminate()
            process.join()
            self.fail(
                "householder_search did not finish within "
                f"{timeout_seconds} seconds for "
                f"theta={theta}, epsilon={epsilon}, c={c}"
            )

        try:
            kind, payload = output_queue.get_nowait()
        except queue.Empty:
            self.fail(
                "householder_search exited without returning a result "
                "or reporting an exception"
            )

        if kind == "exception":
            self.fail(
                "householder_search raised an exception for "
                f"theta={theta}, epsilon={epsilon}, c={c}: {payload}"
            )

        return payload

    def assert_valid_rotation_approximation(
        self,
        theta,
        epsilon,
        c=1.0,
        timeout_seconds=15,
    ):
        V = self.call_search_with_timeout(
            theta=theta,
            epsilon=epsilon,
            c=c,
            timeout_seconds=timeout_seconds,
        )

        self.assertIsNotNone(
            V,
            msg=(
                "householder_search returned None for "
                f"theta={theta}, epsilon={epsilon}, c={c}"
            ),
        )

        self.assertEqual(V.shape, (3, 3))

        target = np.diag([
            np.exp(-1j * theta / 2),
            np.exp(1j * theta / 2),
            1.0,
        ])

        error = np.linalg.norm(V - target, ord="fro")

        self.assertLessEqual(
            error,
            epsilon + 1e-9,
            msg=(
                f"Returned matrix has Frobenius error {error}, "
                f"which exceeds epsilon={epsilon}"
            ),
        )

        # A valid synthesized matrix should also be unitary.
        np.testing.assert_allclose(
            V.conj().T @ V,
            np.eye(3),
            atol=1e-8,
            err_msg="Returned matrix is not unitary",
        )

    def test_identity_rotation(self):
        # Rz(0)=I. This should be the easiest end-to-end case.
        self.assert_valid_rotation_approximation(
            theta=0.0,
            epsilon=0.1,
            timeout_seconds=10,
        )

    def test_positive_small_rotation(self):
        self.assert_valid_rotation_approximation(
            theta=math.pi / 6,
            epsilon=0.25,
            timeout_seconds=20,
        )

    def test_quarter_turn_rotation(self):
        self.assert_valid_rotation_approximation(
            theta=math.pi / 2,
            epsilon=0.25,
            timeout_seconds=20,
        )

    def test_negative_rotation(self):
        self.assert_valid_rotation_approximation(
            theta=-math.pi / 3,
            epsilon=0.25,
            timeout_seconds=20,
        )

    def test_large_rotation(self):
        self.assert_valid_rotation_approximation(
            theta=2 * math.pi / 3,
            epsilon=0.3,
            timeout_seconds=20,
        )

    def test_another_rotation(self):
        self.assert_valid_rotation_approximation(
            theta=2 * math.pi / 29,
            epsilon=0.3,
            timeout_seconds=20,
        )


if __name__ == "__main__":
    multiprocessing.freeze_support()
    unittest.main()