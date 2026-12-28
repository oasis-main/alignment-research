# Exploratory run 01
Local protocol before numerical run. No public timestamp or independent validation. Replaces proposed 100-path pilot with exact/conditional probabilities to reduce sampling noise.

K. At p=.5,.6 and even odds simulate 20000 common histories, T=10,50,500. Compound relative masses across 101 equal-start fixed fractions in increments .01. Report mean winning exposure, absolute error vs population Kelly, and share of histories within .05. Split ties equally. Match observed win-frequency oracle within .01 for every winner. Check known balanced and 60% wins.

C. Sweep f=0,.05,...,1, p=.5,.6, c=1, T=10,50, N=1,10. Independent vs generation-wide shocks and Poisson vs half-zero unbiased rounded double offspring. Endpoint is probability of at least one descendant at T. Exact generating functions under independence. Under shared shocks integrate conditional extinction over 20000 paired histories, 4 blocks of 5000 with seeds 20261226–29. Enumerate all 1024 sequences at T=10 for validation (within 5 Monte Carlo SE + 1e-9). f=0 must agree across shock regimes. Primary descriptive comparison at p=.6,T=50,N=10 is f=.2 minus .4, include paired SE and full grid maximizers. Check if best grid exposure varies by mechanism. No inference on universal optimality or human preferences.

A. Enumerate all 16 combinations of two updates, receipt replay, independent authority, timely restoration, and mandatory deletion (four binary factors, updates retire backup then legacy interface). Compare local-only approvals vs cumulative capability check against simulated challenge. Expected logical positive and negative controls only. Report unsafe approvals and unnecessary holds. Do not treat as external validation.

Freeze code inputs before each run. Report exceptions. No human or model data.
