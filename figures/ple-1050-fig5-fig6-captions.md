# Figure 5 and Figure 6 captions

Data: `ple-1050-fig5-data.csv`, `ple-1050-fig6-data.csv`. BV is the
selected candidate; CA was rejected (see `../writeup.md` Sections 5-6).

## Figure 5 (score-cost) — ple-1050-fig5-score-cost.png

Alt text: BV $412,253.61 paper 0.874776 vs CA $412,250.28 paper 0.874784;
dev v1 paper score against input tokens.

Caption: **Figure 5 (score-cost).** BV (selected) $412,253.61/paper
0.874776 vs CA (rejected) $412,250.28/0.874784 (saving $3.33, +0.000008).
Dev v1: frame 0.1665/1.71M tokens, foundation 0.078125/3.35M, data-center
0.0/2.93M, eor not re-graded/4.43M; 4/4, 394 calls, ~11.4M input tokens.

## Figure 6 (failure breakdown) — ple-1050-fig6-failure-breakdown.png

Alt text: dev v1 paper frame 0.1665, foundation 0.078125, eor no score,
data-center 0.0; frame families at 0: 15/29; CA below 6 in: 12/36;
BV below 6 in: 0/36.

Caption: **Figure 6 (failure breakdown).** 4/4 v1 tasks completed, but
frame 0.1665 (verifier PASS), foundation 0.078125, eor not re-graded,
data-center 0.0 GEOMETRY_INVALID; 15/29 frame families scored 0;
CA 12/36 below 6 in (4/36 below 5 in) vs BV 0/36.
