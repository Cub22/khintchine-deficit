Khintchine-deficit

Numerical companion to the paper:

On the dimension-dependent Lp–L4 Khintchine constant
Jakub Rylow (University of Warsaw)

Overview
This repository contains the Python code for all numerical computations in the paper, including:

Exact computation of Cp,4,nC_{p,4,n}
Cp,4,n​ via binomial probabilities and optimisation over Sn−1\mathbb{S}^{n-1}
Sn−1
Verification of the asymptotic deficit Cp,4−Cp,4,n=(p−4)γp12γ4n+Op(n−3/2)C_{p,4} - C_{p,4,n} = \frac{(p-4)\gamma_p}{12\gamma_4 n} + O_p(n^{-3/2})
Cp,4​−Cp,4,n​=12γ4​n(p−4)γp​​+Op​(n−3/2) (Theorem 1.2, Table 1)

Computation of the Hessian (log⁡Fn)′′(1)(\log F_n)''(1)
(logFn​)′′(1) confirming local optimality of the flat vector (Theorem 1.3, Table 2)

Exhaustive verification of Conjecture 1.1 for n≤13n \leq 13
n≤13 (all 2n2^n
2n sign patterns) and grid search for n≤100n \leq 100
n≤100
Richardson extrapolation reproducing Lp=(p−4)γp/(12γ4)L_p = (p-4)\gamma_p/(12\gamma_4)
Lp​=(p−4)γp​/(12γ4​) to six significant figures


Requirements
numpy
scipy
