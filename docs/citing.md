# Citing

If you use telescopic, please cite the software, whose citation is in the repository's
`CITATION.cff`, and the methods it implements:

- the estimators: Glynn & Rhee (2014) and Jacob, O'Leary & Atchadé (2020);
- the lag and the distance bounds: Biswas, Jacob & Vanetti (2019);
- the automatic choice of `k`, `m` and the lag: Atchadé & Jacob (2024);
- the automatic tuning: Haario, Saksman & Tamminen (2001) for the adaptive Metropolis
  chains, and Hoffman & Gelman (2014) for the dual averaging of step sizes;
- the reflection-maximal coupling of the random walk: Jacob, O'Leary & Atchadé (2020)
  and O'Leary (2021);
- the tamed drift of `TamedMALA`: Roberts & Tweedie (1996) and Brosse, Durmus, Moulines
  & Sabanis (2019);
- coupled HMC: Heng & Jacob (2019);
- the coupled independence sampler: O'Leary, Wang & Jacob (2021), with mixture
  proposals from modes as in Oh & Berger (1993) and Ardia, Hoogerheide & van Dijk (2009);
- the two-scale Gibbs coupling: Biswas, Bhattacharya, Jacob & Johndrow (2022);
- warps: Papaspiliopoulos, Roberts & Sköld (2007) for non-centered parameterizations,
  Parno & Marzouk (2018) and Hoffman et al. (2019) for MCMC through a transport map,
  and, for the driver of `GaussianBlockWarp`, the monotone rational-quadratic spline of
  Gregory & Delbourgo (1982) and its inverse as in Durkan et al. (2019);
- Stein control variates: Assaraf & Caffarel (1999) and Mira, Solgi & Imparato (2013),
  with the jackknife standard error of Efron & Stein (1981).

## References

The list below collects the works cited in this documentation and in the docstrings of the API reference:

- Andrieu, C., Lee, A. & Vihola, M. (2018). Uniform ergodicity of the iterated conditional
  SMC and geometric ergodicity of particle Gibbs samplers. Bernoulli 24(2), 842–872.
- Andrieu, C. & Thoms, J. (2008). A tutorial on adaptive MCMC. Stat. Comput. 18(4),
  343–373.
- Ardia, D., Hoogerheide, L. F. & van Dijk, H. K. (2009). Adaptive mixture of Student-t
  distributions as a flexible candidate distribution for efficient simulation: the R
  package AdMit. J. Stat. Softw. 29(3), 1–32.
- Assaraf, R. & Caffarel, M. (1999). Zero-variance principle for Monte Carlo
  algorithms. Phys. Rev. Lett. 83(23), 4682–4685.
- Atchadé, Y. F. & Jacob, P. E. (2024). Unbiased Markov chain Monte Carlo: what, why,
  and how. arXiv:2406.06851.
- Brosse, N., Durmus, A., Moulines, É. & Sabanis, S. (2019). The tamed unadjusted
  Langevin algorithm. Stoch. Process. Appl. 129(10), 3638–3663.
- Byrd, R. H., Lu, P., Nocedal, J. & Zhu, C. (1995). A limited memory algorithm for
  bound constrained optimization. SIAM J. Sci. Comput. 16(5), 1190–1208.
- Beskos, A., Pillai, N., Roberts, G., Sanz-Serna, J.-M. & Stuart, A. (2013). Optimal
  tuning of the hybrid Monte Carlo algorithm. Bernoulli 19(5A), 1501–1534.
- Biswas, N., Bhattacharya, A., Jacob, P. E. & Johndrow, J. E. (2022). Coupling-based
  convergence assessment of some Gibbs samplers for high-dimensional Bayesian
  regression with shrinkage priors. J. R. Stat. Soc. B, doi:10.1111/rssb.12495.
- Biswas, N., Jacob, P. E. & Vanetti, P. (2019). Estimating convergence of Markov chains
  with L-lag couplings. NeurIPS.
- Craiu, R. V., Rosenthal, J. & Yang, C. (2009). Learn from thy neighbor: parallel-chain
  and regional adaptive MCMC. J. Am. Stat. Assoc. 104(488), 1454–1466.
- Douc, R., Jacob, P. E., Lee, A. & Vats, D. (2022). Solving the Poisson equation using
  coupled Markov chains. arXiv:2206.05691.
- Durkan, C., Bekasov, A., Murray, I. & Papamakarios, G. (2019). Neural spline flows.
  NeurIPS.
- Efron, B. & Stein, C. (1981). The jackknife estimate of variance. Ann. Statist. 9(3),
  586–596.
- Gerber, M. & Lee, A. (2020). Discussion of "Unbiased Markov chain Monte Carlo methods
  with couplings" by Jacob, O'Leary and Atchadé. J. R. Stat. Soc. B 82(3).
- Glynn, P. W. & Rhee, C.-H. (2014). Exact estimation for Markov chain equilibrium
  expectations. J. Appl. Probab. 51A, 377–389.
- Glynn, P. W. & Whitt, W. (1992). The asymptotic efficiency of simulation estimators.
  Oper. Res. 40(3), 505–520.
- Gregory, J. A. & Delbourgo, R. (1982). Piecewise rational quadratic interpolation to
  monotonic data. IMA Journal of Numerical Analysis 2(2), 123–130.
- Haario, H., Saksman, E. & Tamminen, J. (2001). An adaptive Metropolis algorithm.
  Bernoulli 7(2), 223–242.
- Heng, J. & Jacob, P. E. (2019). Unbiased Hamiltonian Monte Carlo with couplings.
  Biometrika 106(2), 287–302.
- Hill, B. M. (1975). A simple general approach to inference about the tail of a
  distribution. Ann. Statist. 3(5), 1163–1174.
- Hoffman, M., Sountsov, P., Dillon, J. V., Langmore, I., Tran, D. & Vasudevan, S.
  (2019). NeuTra-lizing bad geometry in Hamiltonian Monte Carlo using neural transport.
  arXiv:1903.03704.
- Hoffman, M. D. & Gelman, A. (2014). The No-U-Turn sampler: adaptively setting path
  lengths in Hamiltonian Monte Carlo. J. Mach. Learn. Res. 15, 1593–1623.
- Jacob, P. E., O'Leary, J. & Atchadé, Y. F. (2020). Unbiased Markov chain Monte Carlo
  methods with couplings. J. R. Stat. Soc. B 82(3), 543–600.
- Mengersen, K. L. & Tweedie, R. L. (1996). Rates of convergence of the Hastings and
  Metropolis algorithms. Ann. Statist. 24(1), 101–121.
- Middleton, L., Deligiannidis, G., Doucet, A. & Jacob, P. E. (2020). Unbiased Markov
  chain Monte Carlo for intractable target distributions. Electron. J. Stat. 14(2),
  2842–2891.
- Mira, A., Solgi, R. & Imparato, D. (2013). Zero variance Markov chain Monte Carlo for
  Bayesian estimators. Stat. Comput. 23(5), 653–662.
- Neal, R. M. (2003). Slice sampling. Ann. Statist. 31(3), 705–767.
- Oh, M.-S. & Berger, J. O. (1993). Integration of multimodal functions by Monte Carlo
  importance sampling. J. Am. Stat. Assoc. 88(422), 450–456.
- O'Leary, J. (2021). Couplings of the random-walk Metropolis algorithm.
  arXiv:2102.01790.
- O'Leary, J., Wang, G. & Jacob, P. E. (2021). Maximal couplings of the
  Metropolis-Hastings algorithm. AISTATS, PMLR 130.
- Papaspiliopoulos, O., Roberts, G. O. & Sköld, M. (2007). A general framework for the
  parametrization of hierarchical models. Statist. Sci. 22(1), 59–73.
- Parno, M. D. & Marzouk, Y. M. (2018). Transport map accelerated Markov chain Monte
  Carlo. SIAM/ASA J. Uncertain. Quantif. 6(2), 645–682.
- Roberts, G. O., Gelman, A. & Gilks, W. R. (1997). Weak convergence and optimal scaling
  of random walk Metropolis algorithms. Ann. Appl. Probab. 7(1), 110–120.
- Roberts, G. O. & Rosenthal, J. S. (1998). Optimal scaling of discrete approximations
  to Langevin diffusions. J. R. Stat. Soc. B 60(1), 255–268.
- Roberts, G. O. & Tweedie, R. L. (1996). Exponential convergence of Langevin
  distributions and their discrete approximations. Bernoulli 2(4), 341–363.
- Thorisson, H. (2000). Coupling, Stationarity, and Regeneration. Springer.
