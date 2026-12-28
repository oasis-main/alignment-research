# Post-hoc. Each generation is shared with probability rho, otherwise independent.
import numpy as np, csv
from pathlib import Path
from run import pg,save
rows=[['offspring','rho','S20','S40','delta','paired_SE']]
f=np.array([.2,.4])
rng=np.random.default_rng(95131)
u=rng.random((50,20000,2))
for kind in ['poisson','burst']:
    for rho in np.arange(11)/10:
        q=np.zeros((20000,2))
        for pair in u[::-1]:
            p=np.where(pair[:,0:1]<rho,(pair[:,1:2]<.6)*1.,.6)
            q=p*pg(q,1+f,kind)+(1-p)*pg(q,1-f,kind)
        s=1-q**10
        delta=s[:,0]-s[:,1]
        rows.append([kind,rho,*s.mean(0),delta.mean(),delta.std()/np.sqrt(len(delta))])
save('mixture',rows)
