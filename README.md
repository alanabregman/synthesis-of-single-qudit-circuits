# Qutrit Householder Search

The full implementation of the Householder Search Algorithm (householder_search.py) outlined by Gustafson et al., including norm solving algorithm (solve_norm.py) and lattice point enumeration algorithm (enumerate_candidates.py) is included along with tests for various theta.

The search outputs a matrix in the C+R (and therefore C+T) group in dimension 3 which approximates the Rz rotation matrix with given theta within epsilon precision. This matrix can then be synthesized using either the qutrit synthesis algorithm in the C+T case, or the algorithm outlined by Gustafson et al. in the C+R case.

# Ququint-Synthesis

Verify_Disyllable_Separation.m is the system-of-linear-congruences solver that makes the computational proof of Lemma 3.14. Such utilizes MATLAB as I (Weslee) am more comfortable with that over Python as I come from a Neuroscience background with MATLAB being the dominant programming language of the field. When I ran it on my laptop, all checks passed, but it took ~4.5 hours to run, so make sure your computer / laptop won't shut down if left alone, nothing else is using CPU/memory as it runs, and maybe go on prolonged break. For example, I ended up going to a sushi restaurant for dinner while I let it run. 

# Qutrit-Synthesis

Qutrit_Exact_Synthesis.py exactly synthesizes $(C+T)_3$ matrices as outlined in Prakash et al., 2018, while Stress_Test_Exact3.py (after awhile) verified that (1) randomly generated $(C+T)_3$ matrices decomposed into normal form that when re-multiplied, produces the original matrix and (2) randomly generated qutrit normal form when multiplied, produced the same normal form. Many classes are used, but there's two important ones. Recall the qutrit T gates are defined via the 9th primitive root of unity $\zeta_9 = exp(2*\pi*i/9)$, so we take $Z[\omega, 1/3]$. Then as $\frac{1}{i\sqrt{3}} = \frac{1 + 2 \omega}{3}$,and utilize $\zeta_9^3 = \omega$, then we use the ring $Z[\zeta_9, 1/3]$ and thus have entries $a_0 + \... + a_5 \zeta_9^5$, so class Zeta9 makes the usual add/subtract/multiply/divide algorithms work. Then there's Matrix3 that has each of the entries in that ring. So the first has structure $Zeta9((a_0, \cdots, a_6), k) = (a_0 + \cdots + a_5 \zeta_9^5)/3^k$, then the second has structure $Tuple(Tuple(Zeta9(\cdots) Zeta9(\cdots) Zeta9(\cdots)), Tuple(\cdots), Tuple(\cdots))$, with one tuple corresponding to one row. 
