# Khintchine-deficit

Numerical companion to the paper:

> **On the dimension-dependent $L^p$–$L^4$ Khintchine constant**
> Jakub Rylow (University of Warsaw)

## Overview

This repository contains the Python code for all numerical computations in the paper, including:

- Exact computation of $C_{p,4,n}$ via binomial probabilities and optimisation over $\mathbb{S}^{n-1}$.
- Verification of the asymptotic deficit
$$C_{p,4} - C_{p,4,n} = \frac{(p-4)\,\gamma_p}{12\,\gamma_4\, n} + O_p\!\left(n^{-3/2}\right)$$
(Theorem 1.2, Table 1).
- Computation of the Hessian $(\log F_n)''(1)$ confirming local optimality of the flat vector (Theorem 1.3, Table 2).
- Exhaustive verification of Conjecture 1.1 for $n \le 13$ (all $2^n$ sign patterns) and grid search for $n \le 100$.
- Richardson extrapolation reproducing $L_p = (p-4)\,\gamma_p/(12\,\gamma_4)$ to six significant figures.

## Requirements

```
numpy
scipy
```
