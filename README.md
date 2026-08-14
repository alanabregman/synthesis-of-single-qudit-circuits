This repository contains all software and derivations involved in the IPAM RIPS 2026 Project: "Synthesis of Single-Qudit Circuits in Dimensions 3 and 5." The authors of this work are:

Alana Bregman - Brandeis University - alanabregman@brandeis.edu

Kumkum Nema - University of Oregon - nema@uoregon.edu

Weslee Nguyen - University of Arizona - nguyenw@arizona.edu

# Overview

The project involved the development of three approximate-and-exact gate synthesis pipelines for single-qudit rotations in dimensions 3 (qutrits) and 5 (ququints), targeting the Clifford+R and Clifford+T gate sets. Each pipeline first performs an approximate synthesis step using a Householder reflection search over an appropriate cyclotomic integer ring lattice to approximate an arbitrary $R_z(\theta)$ rotation within error $\epsilon$, followed by an exact synthesis step decomposing the resulting reflection into a word over the chosen generators. 

For $(C+R)_3$, we implement and empirically validate an existing Householder search and decomposition algorithm[\1], confirming near-optimal logarithmic scaling of R-gate count with $1/\epsilon$. For $(C+T)_3$, we generalize the Householder search to a larger cyclotomic ring and pair it with a known exact synthesis algorithm[\2], introducing a projective search to characterize the underlying implementation obstructions group-theoretically. For $(C+T)_5$, we generalize the approximate search to ququints and give a new proof establishing the uniqueness, T-optimality, and $\mathcal{O}(h(V))$ exact synthesis algorithm for the $(C+T)_5$ normal form.

This repository is organized into three folders, each containing the code for one pipeline. The project was completed collaboratively, but for documentation purposes, each file includes the specific authors who worked on the code. For questions about specific implementations, please contact the author(s) by email, as listed above.

The rest of this README will explain what to expect from each folder and how to implement our code.

# Qutrits-Pipeline1



# Qutrits-Pipeline2



# Ququints-Pipeline3


