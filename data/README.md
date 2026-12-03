# Test problems

The seven two-stage stochastic linear programs of Blanchot et al. (2023) are stored in this folder in SMPS format, with a core file (`.cor`), a time file (`.tim`) and a stochastics file (`.sto`) for each problem. The option files (`options_*.txt`) of the C++ code of the authors are kept for reference.

| Problem | First stage (rows × columns) | Second stage (rows × columns) | Scenarios of the distribution | Source |
|---|---|---|---|---|
| LandS | 2 × 4 | 7 × 12 | 10⁶ | Louveaux & Smeers (1988), modified by Linderoth et al. (2006) |
| gbd | 4 × 17 | 5 × 10 | about 10⁵ | Dantzig (1963), Chapter 28 |
| 20term | 3 × 63 | 124 × 764 | about 10¹² | Mak, Morton & Wood (1999) |
| ssn | 1 × 89 | 175 × 706 | about 10⁷⁰ | Sen, Doverspike & Cosares (1994) |
| storm | 185 × 121 | 528 × 1,259 | about 10⁸¹ | Mulvey & Ruszczyński (1995) |
| Fleet20_3 | 3 × 60 | 321 × 1,921 | more than 3²⁰⁰ | Blanchot et al. (2023) |
| product | 75 × 1,500 | 700 × 1,450 | 3⁴⁵⁰ | Blanchot et al. (2023) |

A first stage of 3 × 64 is listed for 20term in the original study, whereas the distributed file has 63 first-stage columns. The same split is made by the SMPS reader of the authors (`DataSMPS.cpp`).

Instances are sampled from these distributions by `src/smps.py` with N scenarios of equal weight and the seeds N, N + 1 and N + 2, exactly as in the C++ sampler of the authors.

## License

These files were copied unchanged from the repository of the authors ([gitlab.inria.fr/edge/benders-by-batch](https://gitlab.inria.fr/edge/benders-by-batch)), copyright 2023 Xavier Blanchot, Manuel Ruiz and Aurélien Froger. They are redistributed under the Apache License 2.0 (`LICENSE` and `NOTICE` in this folder).
