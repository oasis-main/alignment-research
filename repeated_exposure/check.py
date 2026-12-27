"""Exact probability of strictly beating cash. All inputs are integers."""
from fractions import Fraction
from math import comb

def beats_cash(n, win, loss, capital=100, compound=True):
    if not (n > 0 and win > 0 and 0 < loss < capital):
        raise ValueError("invalid gamble")
    if compound:
        target = capital**n
        def ahead(k):
            return (capital+win)**k * (capital-loss)**(n-k) > target
    else:
        def ahead(k):
            return win*k > loss*(n-k)
    low, high = 0, n
    while low < high:
        mid = (low+high)//2
        if ahead(mid):
            high = mid
        else:
            low = mid+1
    return Fraction(sum(comb(n,k) for k in range(low,n+1)), 2**n)

def score():
    for loss in (12, 25, 40):
        for win in (loss+1, loss*2):
            for n in (1, 101, 1001):
                for compound in (False, True):
                    prob = beats_cash(n,win,loss,compound=compound)
                    print(loss,win,n,compound,prob,float(prob))

if __name__ == '__main__':
    import sys
    if sys.argv[1:] == ['--score']:
        score()
    else:
        assert beats_cash(2,5,5) == Fraction(1,4)
        assert beats_cash(2,11,10) == Fraction(1,4)
        assert beats_cash(2,11,10,compound=False) == Fraction(3,4)
        assert beats_cash(2,25,20) == Fraction(1,4)  # exact tie
        assert beats_cash(3,50,1) == Fraction(7,8)
        print('Five development checks passed')
