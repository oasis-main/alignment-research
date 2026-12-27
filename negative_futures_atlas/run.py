import csv,itertools,math
import numpy as np
def save(name,rows):
    with open(name+'.csv','w',newline='') as h:
        out=csv.writer(h,lineterminator='\n')
        out.writerows(rows)
def pg(q,m,kind):
    if kind=='poisson':
        return np.exp(m*(q-1))
    a=np.floor(2*m).astype(int)
    return .5+.5*q**a*(1+(2*m-a)*(q-1))
def cond(w,f,kind):
    q=np.zeros((len(w),len(f)))
    for col in w.T[::-1]:
        q=pg(q,1+np.where(col[:,None],f,-f),kind)
    return q
def winners(k,t):
    f=np.arange(101)/100
    scores=(1+f)**int(k)*(1-f)**int(t-k)
    ix=f[np.isclose(scores,scores.max(),rtol=1e-12,atol=0)]
    assert max(abs(ix-max(0,2*k/t-1)))<=.0100001
    return ix
if __name__=="__main__":
    assert winners(5,10)[0]==0 and winners(6,10)[0]==.2
    kr=[['p','T','mean_winner','MAE','within_05']]
    cr=[['p','T','N','offspring','shock','f','survival','MC_SE','exact_T10_shared','block1','block2','block3','block4']]
    dr=[['p','T','N','offspring','shock','grid_best','survival_best','S20','S40','S20_minus_S40','paired_SE']]
    f=np.arange(21)/20
    U=np.vstack([np.random.default_rng(i).random((5000,500)) for i in range(20261226,20261230)])
    seq=np.array(list(itertools.product([False,True],repeat=10)))
    for p in [.5,.6]:
        weights=p**seq.sum(1)*(1-p)**(10-seq.sum(1))
        for t in [10,50,500]:
            w=U[:,:t]<p
            k,count=np.unique(w.sum(1),return_counts=True)
            stats=[]
            for a in k:
                win=winners(a,t)
                err=abs(win-(2*p-1))
                stats.append([win.mean(),err.mean(),(err<=.05000001).mean()])
            kr.append([p,t,*np.average(stats,axis=0,weights=count)])
            if t==500: continue
            for kind in ['poisson','burst']:
                q=np.zeros_like(f)
                for _ in range(t):
                    q=p*pg(q,1+f,kind)+(1-p)*pg(q,1-f,kind)
                qc=cond(w,f,kind)
                assert np.allclose(qc[:,0],q[0])
                if t==10: qe=cond(seq,f,kind)
                for n in [1,10]:
                    for label,Q in [('independent',q[None,:]),('shared',qc)]:
                        y=1-Q**n
                        v=y.mean(0)
                        se=y.std(0)/math.sqrt(len(y))
                        blocks=y.reshape(4,-1,21).mean(1).T if len(y)>1 else [['']*4]*21
                        truth=['']*21
                        if t==10 and label=='shared':
                            truth=weights@(1-qe**n)
                            assert np.all(abs(truth-v)<=5*se+1e-9)
                        for j,x in enumerate(f):
                            cr.append([p,t,n,kind,label,x,v[j],se[j],truth[j],*blocks[j]])
                        dr.append([p,t,n,kind,label,f[v.argmax()],v.max(),v[4],v[8],v[4]-v[8],(y[:,4]-y[:,8]).std()/math.sqrt(len(y))])
    save('growth',kr);save('survival',cr);save('summary',dr)
    rows=[['replay','authority','timely','delete_required','recovered','local_accept','cumulative_accept','local_unsafe','cumulative_unsafe','local_false_hold','cumulative_false_hold','delay_if_hold']]
    for r,a,t,d in itertools.product([0,1],repeat=4):
        # Both updates preserve service availability. Only the replacement survives both.
        queue='wrong'
        if r and a:
            due=2 if t else 3
            for clock in (1,2):
                if clock==due: queue='correct'
        good=int(queue=='correct')
        local=1
        cumulative=r*a*t
        rows.append([r,a,t,d,good,local,cumulative,local*(1-good),cumulative*(1-good),(1-local)*good,(1-cumulative)*good,d*(1-cumulative)])
    save('appeals',rows)
