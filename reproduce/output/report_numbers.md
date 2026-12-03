# Numbers quoted in the report

Computed by `reproduce/make_tables.py` from the committed results.

## Correctness
- 10,778 runs recorded: 10,718 converged, 58 reached the 12-hour limit, 2 recorded as interrupted (the study plan has 10,780 runs, and 4 of them were stopped before the end).
- 10,466 converged runs with tolerance 1e-6: reference = EF optimum for 9,665 runs and the median of converged BbB runs for 801 runs. Largest relative difference 1.1e-06.
- 252 converged runs of the tolerance study; largest relative difference divided by its own tolerance 0.48 (below 1 means within the tolerance).

## Figure 1
- Subproblems solved, Classic 1% CutAggr / BbB 1% CutAggr at N = 20,000: 20term 16.5, product 8.7.
- RMP solves, BbB 1% CutAggr / Classic 1% CutAggr: 2.8 to 59.8.

## Section 6.4
- Median share of the RMP in the time of BbB 1%: 39% at N = 1,000, 84% at N = 20,000.
- EF solved by HiGHS: 21 of 21 at N = 1,000, 21 of 21 at N = 5,000, 20 of 21 at N = 10,000, 14 of 21 at N = 20,000.

## Figure 2
- Time to a lower bound gap of 1e-6, In-out 1% CutAggr / stabilized BbB 1% CutAggr: 20term 7.1, Fleet20_3 6.2, ssn 3.9, product 7.1.

## Figure 3
- Geometric mean time ratio to the fastest setting (1% / 5% batches): a=0.5 b=0.5 1.13 / 1.23; a=0.5 1.15 / 1.17; a=0.5 b=0.1 1.16 / 1.19; a=0.9 b=0.5 1.17 / 1.21; a=0.9 b=0.1 1.28 / 1.35; a=0.9 1.35 / 1.43; a=0.1 b=0.1 1.36 / 1.51; a=0.9 b=0.9 1.40 / 1.55; a=0.1 1.40 / 1.43; a=0.1 b=0.5 1.45 / 1.67; a=0.5 b=0.9 1.49 / 1.63; a=0.1 b=0.9 1.76 / 2.36; unstabilized 1.80 / 1.72.

## Table 5
- Largest speed-up of the four best settings on one instance: 13.4 with 1% batches, 3.3 with 5% batches.

## Table 6
- 90th percentile within 0.2 of the original on 10 of 14 instances.

## Section 6.7
- Mean time with tolerance 1e-6 / 1e-3, median factor over the problems: 0.89 to 0.98 across sizes; product: 1.25 to 1.34.
- Median share of the subproblems in the run time: BbB 1% CutAggr a=0.5 73% to 91%; In-out 1% CutAggr 96% to 99%; Level Bundle 98% to 100%.

## Figure 5
- LP solves replaced by certificates with BC: LandS 85% to 86%, gbd 74% to 79%; other problems 0% to 46%.
- BC speed-up at N = 20,000: LandS 2.84, gbd 2.15. Distinct bases at N = 20,000 (median): LandS 20, gbd 32, ssn 525,738. Slowest BC group: 1.22 times the base time.
- ABC: test active for 95% to 100% of the subproblems on LandS and gbd, largest difference from BC there 0.07; on the other problems at N >= 5,000 active for 1% to 25% with speed-ups 0.94 to 1.07.
- Groups slowed down by more than 5%: 11 of 28 with BC, 4 of 28 with ABC (3 of them at N = 1,000). Largest ABC speed-up 2.89.

## Table 7
- CD-100 over 23 groups: geometric mean speed-up 1.21; 1.49 over the 10 groups with an RMP share of at least 70%, 1.03 over the others; correlation of log speed-up and share 0.72.

## Table 8
- CS added 26% to 91% fewer cuts than BbB 1% (median per problem, converged runs).
