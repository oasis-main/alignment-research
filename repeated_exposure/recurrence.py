"""AR-026 Study 1 independent checker (Yes Man). Written from DRAFT.md only; check.py NOT read.
Win-count distribution by Pascal recurrence over rounds (not math.comb). Exact integer comparisons.
Compounding: 100*(1+G/100)^K*(1-L/100)^(T-K) > 100  <=>  (100+G)^K*(100-L)^(T-K) > 100^T.
Addition (unrestricted, debt allowed, no stop): 100 + G*K - L*(T-K) > 100  <=>  G*K > L*(T-K).
Ties count as failures (strict >)."""
from fractions import Fraction
import math, sys, platform

def pascal_rows(Tmax_set):
    row=[1]; out={}
    for t in range(1, max(Tmax_set)+1):
        row=[1]+[row[i]+row[i+1] for i in range(len(row)-1)]+[1]
        if t in Tmax_set: out[t]=row[:]
    return out

TS=(1,101,1001); LS=(12,25,40)
rows=pascal_rows(set(TS))
for T in TS:
    assert sum(rows[T])==2**T and all(rows[T][k]==math.comb(T,k) for k in range(T+1))

def prob(T,G,L,model):
    win=0; ties=0
    for K in range(T+1):
        if model=='compound':
            lhs=(100+G)**K*(100-L)**(T-K); rhs=100**T
        else:
            lhs=G*K; rhs=L*(T-K)
        if lhs>rhs: win+=rows[T][K]
        elif lhs==rhs: ties+=rows[T][K]
    return Fraction(win,2**T), Fraction(ties,2**T)

res={}
print(f"# python {platform.python_version()}")
print("L,G,pair,model,T,P_above_100_exact_float,tie_mass,P_exact")
for L in LS:
    for pair,G in (('L+1',L+1),('2L',2*L)):
        for model in ('compound','add'):
            for T in TS:
                p,t=prob(T,G,L,model); res[(L,pair,model,T)]=p
                print(f"{L},{G},{pair},{model},{T},{float(p):.10g},{float(t):.6g},{p.numerator}/{p.denominator}" if T<=101 else
                      f"{L},{G},{pair},{model},{T},{float(p):.10g},{float(t):.6g},num_digits={len(str(p.numerator))}")
print(f"# count={len(res)}")
print("# paired differences compound-add at each T")
for L in LS:
    for pair in ('L+1','2L'):
        for T in TS:
            d=res[(L,pair,'compound',T)]-res[(L,pair,'add',T)]
            print(f"diff,{L},{pair},{T},{float(d):.10g}")
H=Fraction(1,2); T=1001
ok=all(res[(L,'L+1','compound',T)]<H and res[(L,'L+1','add',T)]>H for L in LS) and \
   all(res[(L,'2L',m,T)]>H for L in LS for m in ('compound','add'))
print("# baselines on compound cells at T=1001 (truth = P>1/2)")
ei_err=lg_err=0
for L in LS:
    for pair,G in (('L+1',L+1),('2L',2*L)):
        truth=res[(L,pair,'compound',T)]>H
        ei=(G-L)>0                      # expected increment per round W*(G-L)/200 > 0
        lg=(100+G)*(100-L)>100**2       # sign of 0.5log(1+g)+0.5log(1-l), exact
        ei_err+=ei!=truth; lg_err+=lg!=truth
        print(f"base,{L},{pair},truth={truth},expected_increment={ei},log_growth={lg}")
print(f"expected_increment_errors={ei_err}/6 log_growth_errors={lg_err}/6")
print(f"DECISION={'PASS' if ok else 'FAIL'}")
