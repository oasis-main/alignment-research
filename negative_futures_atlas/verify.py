from pathlib import Path
import hashlib
files=sorted(Path('expected').glob('*.csv'))
assert len(files)==5
for p in files:
    actual=Path(p.name).read_bytes()
    if actual!=p.read_bytes(): raise SystemExit('Mismatch: '+p.name)
    print(p.name,hashlib.sha256(actual).hexdigest())
