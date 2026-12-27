"""Compare the two saved records and two fresh calculations by exact fraction."""
from fractions import Fraction
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import runpy
import check

def parse(lines):
    out = {}
    for line in lines:
        if line == 'exit 0':
            continue
        l,g,t,c,f,_ = line.split()
        assert c in ('True','False')
        out[int(l), int(g), int(t), c=='True'] = Fraction(f)
    return out

saved = parse(Path('score.txt').read_text().splitlines())
review = {}
for line in Path('exact_fractions.txt').read_text().splitlines():
    l,pair,m,t,f = line.split(',')
    l = int(l)
    review[l,l+1 if pair=='L+1' else 2*l,int(t),m=='compound'] = Fraction(f)
buf = StringIO()
with redirect_stdout(buf):
    check.score()
fresh = parse(buf.getvalue().splitlines())
with redirect_stdout(StringIO()):
    other = runpy.run_path('recurrence.py')
assert other['ok'] and (other['ei_err'], other['lg_err']) == (3,0)
assert len(saved)==36 and saved==review==fresh
for (l,g,t,c),value in sorted(saved.items()):
    key = l,'L+1' if g==l+1 else '2L','compound' if c else 'add',t
    assert other["res"][key] == value, (key,other["res"][key],value)
    if c:
        control = saved[l,g,t,False]
        print(l,g,t,float(value),float(control),float(value-control))
print("PASS: all 36 fractions match across both records and both reruns")
