This repository contains all software and derivations involved in the IPAM RIPS 2026 Project: "Synthesis of Single-Qudit Circuits in Dimensions 3 and 5." The authors of this work are:

Alana Bregman - Brandeis University - alanabregman@brandeis.edu

Kumkum Nema - University of Oregon - nema@uoregon.edu

Weslee Nguyen - University of Arizona - nguyenw@arizona.edu

# Overview

This project involved the development of three approximate-and-exact gate synthesis pipelines for single-qudit rotations in dimensions 3 (qutrits) and 5 (ququints), targeting the Clifford+R and Clifford+T gate sets. 

Each qutrit pipeline first performs an approximate synthesis algorithm using a Householder reflection search over an appropriate cyclotomic integer ring lattice to approximate an arbitrary $R_z(\theta)$ rotation within error $\epsilon$, followed by an exact synthesis algorithm decomposing the resulting reflection into a word over the chosen generators. The ququint exact synthesis algorithm is still in progress, but once it is implemented the ququint pipeline will do the same.

For $(C+R)_3$, we implement and empirically validate an existing Householder search algorithm [^1] and decomposition algorithm [^2], confirming near-optimal logarithmic scaling of R-gate count with $1/\epsilon$. For $(C+T)_3$, we generalize the Householder search algorithm to a larger cyclotomic ring and pair it with a known exact synthesis algorithm [^3], and develop a modified Householder search that addresses initial implementation obstructions. For $(C+T)_5$, we generalize the Householder approximate search algorithm to ququints and give a new proof establishing the uniqueness and T-optimality of the normal form used in the ququint generalization of the  $(C+T)_3$ exact synthesis algorithm.

This repository is organized into three folders, each containing the code for one pipeline. 

## Contributors

This project was completed collaboratively but primary implementation contributions are listed below to indicate who worked most directly on each component. For questions about specific implementations, please contact the author by email, as listed above.

- **Alana Bregman** — Householder search and associated algorithms for each pipeline.
- **Kumkum Nema** — $(C+R)_3$ exact synthesis algorithm, the $(C+T)_5$
  Sawicki–Karnas proof, and data analysis for $N_T$ and $N_R$ scaling.
- **Weslee Nguyen** — $(C+T)_3$ exact synthesis algorithm, $(C+T)_d, d = 3, 5$ modified Householder search, and the $(C+T)_5$ normal-form uniqueness proof.

The rest of this README will explain what to expect from each folder and how to run our code.

# Repository Structure 

## Pipeline 1: $(C+R)_3$

Our first pipeline implements an existing Householder search algorithm from Ref. [^1] which finds a matrix with entries in the third cyclotomic ring to approximate a given $R_z(\theta)$ rotation within $\epsilon$ error, and a working implementation of Ref. [^2]'s exact synthesis algorithm, which decomposes a given gate in $(C+R)_3$ into a word. Since the outputs of this Householder search are guaranteed to return matrices synthesizable by $(C+R)_3$, the full pipeline runs with no errors. We additionally collected data to measure how $N_R$ scales with the synthesis error of the Householder approximations. We include files for algorithm testing, data collected from our tests, and statistical analysis on the data we collected. 

## Pipeline 2: $(C+T)_3$

Our second pipeline includes a working generalized Householder search algorithm which finds a matrix with entries in the ninth cyclotomic ring to approximate a given $R_z(\theta)$ rotation within $\epsilon$ error, and a working implementation of Ref. [^3]'s exact synthesis algorithm, which decomposes a given gate in $(C+T)_3$ into a word. If the output of the Householder search is in $(C+T)_3$, it can be fed into the exact synthesis algorithm to get an exact word decomposition, and if it's not in $(C+T)_3$ the exact synthesis will fail. We include files for algorithm testing, data collected from our tests, and statistical analysis on the data we collected. 

## Pipeline 3: $(C+T)_5$

Our third pipeline includes a working generalized Householder search algorithm which finds a matrix with entries in the fifth cyclotomic ring which approximates a given $R_z(\theta)$ rotation within $\epsilon$ error. If the output of the Householder search is in $(C+T)_5$, it can be fed into a new $N_T$-optimal exact synthesis algorithm to get an exact word decomposition, and if it is not in $(C+T)_5$ the exact synthesis will fail. We include files for algorithm testing and are in the process of implementing the ququint exact synthesis algorithm. We additionally include the computational and theoretical proofs that justify the $N_T$-optimality of the exact synthesis algorithm that this pipeline utilizes.

# Repository Contents

**Folder: pipeline1_qutrit_r**

| Function | File Name(s) | Additional Notes |
| --- | --- | --- |
| Approximate Synthesis using Householder Search | **enumerate_qutrit_r.py** <br> **solve_qutrit_r_norm.py** <br> **householder_search_qutrit_r.py** | n/a |
| Testing of the Householder Search algorithm | **test_qutrit_r_householder.py** | Found in subfolder "tests" |
| Exact Synthesis in $(C+R)_3$ | **qutrit_r_exact_synthesis.py** <br> **sde0_table.py** | n/a |
| Testing of the Exact Synthesis algorithm | **test_exactdecomp_roundtrip.py** <br> **test_kalra_optimality_datacollection.py** <br> **kalra_optimality_analysis.ipynb** | Found in subfolder "tests" |
| The full Approximate-to-exact Pipeline 1 | **qutrit_r_pipeline.py** | n/a |
| Data collection and analysis of $N_R$ scaling <br> versus synthesis error for Pipeline 1 | **pipeline1_outputs.csv** <br> **NR_vs_error_analysis.ipynb** | Found in subfolder "data_and_analysis" |

**Folder: pipeline2_qutrit_t**

| Function | File Name(s) | Additional Notes |
| --- | --- | --- |
| Approximate Synthesis using Householder Search | **enumerate_qutrit_t.py** <br> **lattice_helpers.py** <br> **solve_qutrit_t_norm.py** <br> **householder_search_qutrit_t.py** | n/a |
| Testing of the Householder Search algorithm | **test_qutrit_t_householder.py** | Found in subfolder "tests" |
| Exact Synthesis in $(C+T)_3$ | **qutrit_t_exact_synthesis.py** | n/a |
| Testing of the Exact Synthesis algorithm | **stress_test_exact3.py** | Found in subfolder "tests" |
| Version 1: Approximate-to-exact Pipeline 2 | **qutrit_t_pipeline.py** | n/a |
| Modified Approximate Synthesis using "cleaved" Householder search | **qutrit_approximate_cleaver.py** | n/a |
| Version 2: Approximate-to-exact Pipeline 2 | **qutrit_unified_t.py** | n/a |
| Further details on the Householder set and limited algebraic characterization | **Clifford+T_Details_3.pdf** | n/a |
| Data collection and analysis of $N_T$ scaling <br> versus synthesis error for Pipeline 2 (Version 2) | **pipeline2_outputs.csv** <br> **NT_vs_error_analysis.ipynb** | Found in subfolder "data_and_analysis" |

**Folder: pipeline3_ququint_t**

| Function | File Name(s) | Additional Notes |
| --- | --- | --- |
| Approximate Synthesis using Householder Search | **enumerate_ququint_t.py** <br> **lattice_helpers.py** <br> **solve_ququint_t_norm.py** <br> **householder_search_ququint_t.py** | n/a |
| Full proof of uniqueness of exact synthesis decomposition in $(C+T)_5$ | **Clifford+T_Details_5.pdf** | n/a |
| The computational proof for Lemma A.15 | **Verify_Disyllable_Separation.m** | n/a |
| The computational proof for universality of $(C+T)_5$ | **sawicki_karnas_test.py** | n/a |

# Installation Instructions

The approximate synthesis algorithms in Pipelines 2 and 3 use SageMath and fpylll in addition to standard Python packages, so we recommend using Conda/Miniforge to create the environment:

    conda env create -f environment.yml
    conda activate qudit-synthesis

MATLAB is only required to run the uniqueness proof in pipeline3_ququint_t/Verify_Disyllable_Separation.m.

The Jupyter notebooks in the data directories require a Jupyter-compatible environment.

# Running the Code

## Pipeline 1

Run the full Clifford+R qutrit pipeline from the `pipeline1_qutrit_r` directory:

    python qutrit_r_pipeline.py

Run tests with:

    pytest tests/

## Pipeline 2

The original generalized Householder implementation is contained in `qutrit_t_pipeline.py`.

Run the modified cleaved-search pipeline with:

    python qutrit_unified_t.py

## Pipeline 3

This folder currently contains the ququint approximate Householder search
and supporting norm-solving/enumeration algorithms. Exact synthesis code
has not yet been integrated.

# Known Limitations

For $(C+T)_3$, because the Qutrit Householder set is empty, running qutrit_t_pipeline.py should always fail, and the workaround qutrit_unified_t.py should always succeed. However, due to large runtime, there are some ceiling parameters that when hit, will cause the algorithm to preemptively fail to prevent excessive lagging that can be manually overwritten if one so chooses. That turns out to be when the stated epsilon is up to $10^{-3}$ with $H$-count of 15 when excessive runtime occurs.

If one was interested in recreating the data collection of $N_R$ scaling, note that our run took upwards of 2 full days, and the Householder searches still timed out for $log(1/\epsilon) > 7$. To meet our research time constraints we set the time out to 900 seconds for the approximate synthesis algorithm, but one could remove the time out altogether to see if higher precision epsilons are synthesizable.

The grid search for the ququint approximate synthesis using Householder reflections also has an extremely high runtime, as the enumeration process is conducted in two layers of searching for $(v1,v2)$ pairs followed by another search for $(v3,v4)$ pairs before we can solve the norm equation for $v_5$. In a setup where there is less of a time constraint it could be of interest to run this search without timeouts as well.

[^1]:  E. J. Gustafson, H. Lamm, D. Liu, E. M. Murairi, and S. Zhu, Synthesis of single-qutrit circuits from Clifford+R gates, Physical Review A, 112 (2025), p. 062414

[^2]: A. R. Kalra, M. Mosca, and D. Valluri, Synthesis and arithmetic of single qutrit circuits, Quantum, 9 (2025), p. 1647

[^3]: S. Prakash, A. Jain, B. Kapur, and S. Seth, Normal form for single-qutrit Clifford+T operators and synthesis of single-qutrit gates, Physical Review A, 98 (2018), p. 032304
