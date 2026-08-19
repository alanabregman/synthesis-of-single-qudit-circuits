"""
Qutrit Householder Approximate Cleaver + Exact Synthesis
=================================================================================
For the same uniformly sampled theta in [-pi/2, pi/2], we find the first depth h
whose best approximant reaches the target error. We focus on {10^-1, 10^-2}
as smaller epsilon values have too high a runtime. We then exactly synthesize successful candidates.

As the right Bs is independent of theta, we cache per depth and reuse per angle.

Inputs: theta, error
Outputs: Qutrit_Cleaver_Tcount.png -- synthesis error v. T-count plot
"""

from __future__ import annotations
from dataclasses import dataclass
import math
from pathlib import Path
import matplotlib.pyplot as plt
from statistics import mean, median, stdev
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.spatial import cKDTree
import qutrit_approximate_cleaver as cleaver
import csv


# Initialize
n_samples   = 100
random_seed = 20260813
target_k: Tuple[int, ...] = (1, 2)
target_eps: Dict[int, float] = {k: 10.0 ** (-k) for k in target_k}

theta_min = -math.pi / 2.0
theta_max = math.pi / 2.0

max_h_prime_count = 15 # h = 15 -> 16 has |Bs| = 2.52 -> 15.12 million
max_half_states: Optional[int] = 10_000_000
workers = -1

output_dir    = Path(".")
output_prefix = "Qutrit_Cleaver"
VERBOSE       = True

# Cach all right Bs
@dataclass(slots=True)
class RightHalfData:
    interior_length: int
    vectors: np.ndarray
    seed_indices: np.ndarray
    factor_codes: np.ndarray
    tree: cKDTree

# Build each right Bs once and reuse per theta as its theta-independent
class RightHalfCache:

    def __init__(self) -> None:
        self._cache: Dict[int, RightHalfData] = {}

    def get(self, interior_length: int) -> RightHalfData:
        if interior_length not in self._cache:
            if VERBOSE:
                print(
                    f"Building cached right half with "
                    f"interior_length={interior_length} ..."
                )

            vectors, seed_indices, factor_codes = cleaver._generate_right_half(
                interior_length
            )
            embedding = cleaver._projector_embedding(vectors)
            tree = cKDTree(embedding)

            self._cache[interior_length] = RightHalfData(
                interior_length = interior_length,
                vectors         = vectors,
                seed_indices    = seed_indices,
                factor_codes    = factor_codes,
                tree            = tree,
            )

        return self._cache[interior_length]

# Retrieve best left/right pair
@dataclass(frozen=True, slots=True)
class DepthBest:
    h: int
    split_k: int
    left_count: int
    right_count: int
    left_first_index: int
    left_inner_code: int
    right_seed_index: int
    right_factor_code: int
    overlap_score: float
    frobenius_error: float

# Nearest-neighbor
def _query_tree(tree: cKDTree, points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    try:
        distances, indices = tree.query(
            points,
            k=1,
            eps=0.0, # KD-tree tolerance; unrelated to synthesis error
            workers=workers,
        )
    except TypeError:
        distances, indices = tree.query(points, k=1, eps=0.0)

    return np.asarray(distances), np.asarray(indices)

# Return best candidate for given h count
def best_at_exact_h(theta: float, h: int, right_cache: RightHalfCache) -> DepthBest:

    split_k = cleaver.choose_split(h)
    expected_left, expected_right = cleaver._cleaved_half_counts(h, split_k)

    left_vectors, left_first, left_codes = cleaver._generate_left_half(
        theta, split_k,
    )

    right = right_cache.get(h - split_k)

    if len(left_vectors) != expected_left:
        raise ArithmeticError(
            f"Expected {expected_left} left states, got {len(left_vectors)}."
        )
    if len(right.vectors) != expected_right:
        raise ArithmeticError(
            f"Expected {expected_right} right states, got {len(right.vectors)}."
        )

    left_embedding = cleaver._projector_embedding(left_vectors)
    distances, right_indices = _query_tree(right.tree, left_embedding)

    left_best_index = int(np.argmin(distances))
    right_best_index = int(right_indices[left_best_index])

    # Compute score
    u = left_vectors[left_best_index]
    v = right.vectors[right_best_index]
    inner = np.vdot(u, v)
    score = float(min(1.0, max(0.0, abs(inner) ** 2 / 4.0)))
    error = math.sqrt(max(0.0, 8.0 * (1.0 - score)))

    result = DepthBest(
        h=h,
        split_k=split_k,
        left_count=expected_left,
        right_count=expected_right,
        left_first_index=int(left_first[left_best_index]),
        left_inner_code=int(left_codes[left_best_index]),
        right_seed_index=int(right.seed_indices[right_best_index]),
        right_factor_code=int(right.factor_codes[right_best_index]),
        overlap_score=score,
        frobenius_error=error,
    )

    # Delete left half, retain cached right half
    del left_vectors, left_first, left_codes
    del left_embedding, distances, right_indices

    return result

# Exact reconstruction + synthesis
def reconstruct_depth_best(
    theta: float,
    depth_best: DepthBest,
    epsilon_for_check: float,
) -> cleaver.CleavedHouseholderResult:

    return cleaver._reconstruct_candidate(
        theta=theta,
        epsilon=epsilon_for_check,
        h=depth_best.h,
        k=depth_best.split_k,
        left_count=depth_best.left_count,
        right_count=depth_best.right_count,
        left_first_index=depth_best.left_first_index,
        left_inner_code=depth_best.left_inner_code,
        right_seed_index=depth_best.right_seed_index,
        right_factor_code=depth_best.right_factor_code,
        overlap_score=depth_best.overlap_score,
    )

# For each theta we sample, we record T count for all synthesis eps thresholds
# Make the word more readable
def _candidate_g_word(candidate: cleaver.CleavedHouseholderResult) -> str:
    tokens_attr = candidate.g_compact_tokens
    tokens = tokens_attr() if callable(tokens_attr) else tokens_attr
    return " ".join(tokens) if tokens else "I"


def _successful_row(
    sample_index: int,
    theta: float,
    k: int,
    candidate: cleaver.CleavedHouseholderResult,
) -> Dict[str, object]:
    exact = candidate.exact_synthesis
    return {
        "sample_index": sample_index,
        "theta": theta,
        "k": k,
        "target_epsilon": target_eps[k],
        "reached": True,
        "stop_reason": "",
        "h_of_g": candidate.exact_h_prime_count_of_g,
        "split_k": candidate.split_k,
        "left_half_count": candidate.left_half_count,
        "right_half_count": candidate.right_half_count,
        "achieved_error": candidate.frobenius_error,
        "t_count": exact.t_count,
        "approximant_h_prime_count": exact.h_prime_count,
        "approximant_d_chi": exact.initial_denominator_exponent,
        "normal_form": exact.compact_word(),
        "g_word": _candidate_g_word(candidate),
        "best_observed_error": candidate.frobenius_error,
        "best_observed_h": candidate.exact_h_prime_count_of_g,
    }

# Search theta once
def search_theta(
    sample_index: int,
    theta: float,
    right_cache: RightHalfCache,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:

    unresolved = set(target_k)
    target_rows: Dict[int, Dict[str, object]] = {}
    trace_rows: List[Dict[str, object]] = []

    best_observed_error = math.inf
    best_observed_h: Optional[int] = None
    last_searched_h = -1
    stop_reason = f"max_h_reached={max_h_prime_count}"

    # h = 0 is tiny; Cleaver's helper also exact-synthesizes it.
    result0 = cleaver._best_terminal_only_candidate(theta, epsilon=1.0)
    best_observed_error = result0.frobenius_error
    best_observed_h = 0
    last_searched_h = 0

    trace_rows.append(
        {
            "sample_index": sample_index,
            "theta": theta,
            "h": 0,
            "split_k": 0,
            "left_half_count": 1,
            "right_half_count": result0.right_half_count,
            "exact_h_best_error": result0.frobenius_error,
            "cumulative_best_error": best_observed_error,
        }
    )

    crossed_at_zero = [k for k in sorted(unresolved) if result0.frobenius_error <= target_eps[k]]
    for k in crossed_at_zero:
        # result0 was built with epsilon=1 only to avoid repeating this tiny
        # exact synthesis.  The numerical inequality above determines success.
        target_rows[k] = _successful_row(sample_index, theta, k, result0)
        unresolved.remove(k)

    if not unresolved:
        return [target_rows[k] for k in target_k], trace_rows

    for h in range(1, max_h_prime_count + 1):
        split_k = cleaver.choose_split(h)
        expected_left, expected_right = cleaver._cleaved_half_counts(h, split_k)

        if (
            max_half_states is not None
            and max(expected_left, expected_right) > max_half_states
        ):
            stop_reason = (
                f"half_state_cap_before_h={h}; "
                f"needed={max(expected_left, expected_right)}; "
                f"cap={max_half_states}"
            )
            break

        depth_best = best_at_exact_h(theta, h, right_cache)
        last_searched_h = h

        if depth_best.frobenius_error < best_observed_error:
            best_observed_error = depth_best.frobenius_error
            best_observed_h = h

        trace_rows.append(
            {
                "sample_index": sample_index,
                "theta": theta,
                "h": h,
                "split_k": depth_best.split_k,
                "left_half_count": depth_best.left_count,
                "right_half_count": depth_best.right_count,
                "exact_h_best_error": depth_best.frobenius_error,
                "cumulative_best_error": best_observed_error,
            }
        )

        crossed = [
            k
            for k in sorted(unresolved)
            if depth_best.frobenius_error <= target_eps[k]
        ]

        if crossed:
            # One exact reconstruction is enough even if this candidate crosses
            # two or three thresholds at the same depth.
            strictest_crossed_epsilon = min(target_eps[k] for k in crossed)
            candidate = reconstruct_depth_best(
                theta,
                depth_best,
                epsilon_for_check=strictest_crossed_epsilon,
            )

            for k in crossed:
                target_rows[k] = _successful_row(
                    sample_index,
                    theta,
                    k,
                    candidate,
                )
                unresolved.remove(k)

        if not unresolved:
            break

    # Toss out targets that aren't reached
    for k in sorted(unresolved):
        target_rows[k] = {
            "sample_index": sample_index,
            "theta": theta,
            "k": k,
            "target_epsilon": target_eps[k],
            "reached": False,
            "stop_reason": stop_reason,
            "h_of_g": "",
            "split_k": "",
            "left_half_count": "",
            "right_half_count": "",
            "achieved_error": "",
            "t_count": "",
            "approximant_h_prime_count": "",
            "approximant_d_chi": "",
            "normal_form": "",
            "g_word": "",
            "best_observed_error": best_observed_error,
            "best_observed_h": best_observed_h if best_observed_h is not None else "",
        }

    if VERBOSE:
        reached_text = ", ".join(
            f"10^-{k}: "
            + (
                f"T={target_rows[k]['t_count']}, h={target_rows[k]['h_of_g']}"
                if bool(target_rows[k]["reached"])
                else "not reached"
            )
            for k in target_k
        )
        print(
            f"sample {sample_index}: theta={theta:+.8f}, "
            f"last_h={last_searched_h}, {reached_text}"
        )

    return [target_rows[k] for k in target_k], trace_rows

# T-count v. -log10(syn_eps) with linear fit against that
def save_plot(target_rows: List[Dict[str, object]], output_path: Path) -> None:

    # Plot each distinct synthesized candidate only once
    unique_points = {}

    for row in target_rows:
        if not bool(row["reached"]):
            continue

        error = float(row["achieved_error"])
        t_count = int(row["t_count"])

        if error <= 0:
            continue

        # Same candidate may satisfy multiple epsilon thresholds
        key = (
            int(row["sample_index"]),
            int(row["h_of_g"]),
            round(error, 15),
            t_count,
        )
        unique_points[key] = (error, t_count)

    errors = np.asarray(
        [point[0] for point in unique_points.values()],
        dtype=float,
    )

    t_counts = np.asarray(
        [point[1] for point in unique_points.values()],
        dtype=float,
    )

    # x axis = logarithmic synthesis error
    precision = -np.log10(errors)
    slope, intercept = np.polyfit(precision, t_counts, deg=1)
    fitted = slope * precision + intercept

    ss_res = float(np.sum((t_counts - fitted) ** 2))
    ss_tot = float(np.sum((t_counts - np.mean(t_counts)) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else math.nan

    x_line = np.linspace(
        np.min(precision),
        np.max(precision),
        300,
    )

    y_line = slope * x_line + intercept

    fig, ax = plt.subplots()
    ax.scatter(precision, t_counts, alpha=0.7, label="Synthesized Candidates")
    ax.plot(x_line, y_line, label="Least-Squares Fit")
    ax.set_xlabel(
        r"Logarithmic Synthesis Error"
    )
    ax.set_ylabel("T-count")
    ax.set_title("Qutrit Householder Cleaver: T-count v. Synthesis Error")

    tick_min = math.floor(np.min(precision))
    tick_max = math.ceil(np.max(precision))
    ax.set_xticks(range(tick_min, tick_max + 1))

    equation = (
        rf"$T = {slope:.3f}[-\log_{{10}}(\delta)] {intercept:+.3f}$"
        + "\n"
        + rf"$R^2 = {r_squared:.3f}$"
    )
    ax.text(
        0.03,
        0.97,
        equation,
        transform=ax.transAxes,
        va="top",
        ha="left",
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.8},
    )

    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)

# Now actually run file
def run_experiment() -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(random_seed)
    thetas = rng.uniform(theta_min, theta_max, size=n_samples)

    right_cache = RightHalfCache()
    all_target_rows: List[Dict[str, object]] = []
    all_trace_rows: List[Dict[str, object]] = []

    print(
        f"Sampling {n_samples} theta values uniformly from "
        f"[-pi/2, pi/2] with seed {random_seed}."
    )
    print(
        "Targets: "
        + ", ".join(f"10^-{k}={target_eps[k]:g}" for k in target_k)
    )

    for sample_index, theta_value in enumerate(thetas, start=1):
        target_rows, trace_rows = search_theta(
            sample_index,
            float(theta_value),
            right_cache,
        )
        all_target_rows.extend(target_rows)
        all_trace_rows.extend(trace_rows)

    plot_path = output_dir / f"{output_prefix}_Tcount.png"
    save_plot(all_target_rows, plot_path)

    if plot_path.exists():
        print(f"  {plot_path}")
    
    csv_path = output_dir / "pipeline2_outputs.csv"

    if all_target_rows:
        with csv_path.open("w", newline="") as output:
            writer = csv.DictWriter(
                output,
                fieldnames=all_target_rows[0].keys(),
            )
            writer.writeheader()
            writer.writerows(all_target_rows)

if __name__ == "__main__":
    run_experiment()