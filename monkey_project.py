"""
Monkey Algorithm course project: reproducible benchmark experiments.
Python >=3.10; dependencies: numpy, scipy, pandas (optional).
Run: python monkey_project.py
The algorithm is a bounded minimization implementation of Zhao & Tang (2008).
It uses F(x)=-f(x), because the original paper formulates maximization.
The adaptive variant changes climb step linearly from 0.01 to 0.001.
"""
import numpy as np
from scipy.stats import wilcoxon
import csv

def sphere(x): return float(np.sum(x*x))
def rastrigin(x): return float(10*len(x)+np.sum(x*x-10*np.cos(2*np.pi*x)))
def ackley(x):
    x=np.asarray(x); d=len(x)
    return float(-20*np.exp(-0.2*np.sqrt(np.sum(x*x)/d))-np.exp(np.sum(np.cos(2*np.pi*x))/d)+20+np.e)
def rosenbrock(x):
    x=np.asarray(x)
    return float(np.sum(100*(x[1:]-x[:-1]**2)**2+(x[:-1]-1)**2))
def griewank(x):
    x=np.asarray(x); i=np.sqrt(np.arange(1,len(x)+1))
    return float(np.sum(x*x)/4000-np.prod(np.cos(x/i))+1)

def monkey(obj, dim=10, population=10, cycles=60, climb_steps=3,
           a_max=0.001, a_min=0.001, eyesight=0.5, seed=1):
    rng=np.random.default_rng(seed)
    lo, hi=-5.12, 5.12
    X=rng.uniform(lo,hi,(population,dim))
    F=np.array([-obj(x) for x in X])
    best_f=F.max()
    for t in range(cycles):
        a=a_max-(a_max-a_min)*t/max(1,cycles-1)
        # Climb: simultaneous perturbation pseudo-gradient (SPSA-style)
        for i in range(population):
            for _ in range(climb_steps):
                delta=rng.choice([-a,a],size=dim)
                fp=-obj(np.clip(X[i]+delta,lo,hi))
                fm=-obj(np.clip(X[i]-delta,lo,hi))
                pseudo_grad=(fp-fm)/(2*delta)
                y=np.clip(X[i]+a*np.sign(pseudo_grad),lo,hi)
                fy=-obj(y)
                if fy>F[i]: X[i],F[i]=y,fy
        # Watch-jump: bounded number of attempts to find a non-worse point
        for i in range(population):
            for _ in range(12):
                y=np.clip(X[i]+rng.uniform(-eyesight,eyesight,dim),lo,hi)
                fy=-obj(y)
                if fy>=F[i]:
                    X[i],F[i]=y,fy
                    for _ in range(climb_steps):
                        delta=rng.choice([-a,a],size=dim)
                        fp=-obj(np.clip(X[i]+delta,lo,hi))
                        fm=-obj(np.clip(X[i]-delta,lo,hi))
                        pseudo_grad=(fp-fm)/(2*delta)
                        z=np.clip(X[i]+a*np.sign(pseudo_grad),lo,hi)
                        fz=-obj(z)
                        if fz>F[i]: X[i],F[i]=z,fz
                    break
        # Somersault toward barycentre
        pivot=np.mean(X,axis=0)
        for i in range(population):
            alpha=rng.uniform(-1,1)
            y=np.clip(X[i]+alpha*(pivot-X[i]),lo,hi)
            fy=-obj(y)
            if fy>F[i]: X[i],F[i]=y,fy
        best_f=max(best_f,F.max())
    return -best_f

def pso(obj, dim=10, n=20, iters=60, seed=1):
    rng=np.random.default_rng(seed); lo,hi=-5.12,5.12
    X=rng.uniform(lo,hi,(n,dim)); V=np.zeros_like(X)
    P=X.copy(); PF=np.array([obj(x) for x in X])
    g=P[np.argmin(PF)].copy(); gv=PF.min()
    for _ in range(iters):
        V=.729*V+1.494*rng.random((n,dim))*(P-X)+1.494*rng.random((n,dim))*(g-X)
        X=np.clip(X+V,lo,hi); vals=np.array([obj(x) for x in X])
        mask=vals<PF; P[mask]=X[mask]; PF[mask]=vals[mask]
        j=np.argmin(PF)
        if PF[j]<gv: g=P[j].copy(); gv=PF[j]
    return float(gv)

def ga(obj, dim=10, n=20, iters=60, seed=1):
    rng=np.random.default_rng(seed); lo,hi=-5.12,5.12
    X=rng.uniform(lo,hi,(n,dim)); vals=np.array([obj(x) for x in X])
    for _ in range(iters):
        children=[]
        while len(children)<n:
            ids=rng.integers(n,size=4); p1=X[ids[np.argmin(vals[ids])]].copy()
            ids=rng.integers(n,size=4); p2=X[ids[np.argmin(vals[ids])]].copy()
            child=np.where(rng.random(dim)<.5,p1,p2)
            mask=rng.random(dim)<1/dim
            child[mask]+=rng.normal(0,1,mask.sum())
            children.append(np.clip(child,lo,hi))
        X=np.array(children); vals=np.array([obj(x) for x in X])
    return float(vals.min())

FUNCS={"Sphere":sphere,"Rastrigin":rastrigin,"Ackley":ackley,
       "Rosenbrock":rosenbrock,"Griewank":griewank}

if __name__=="__main__":
    rows=[]
    for fname,fn in FUNCS.items():
        for run in range(30):
            seed=20261128+run
            vals={
              "MA":monkey(fn,seed=seed,a_max=.001,a_min=.001),
              "Adaptive-MA":monkey(fn,seed=seed,a_max=.01,a_min=.001),
              "PSO":pso(fn,seed=seed),
              "GA":ga(fn,seed=seed)}
            for alg,val in vals.items():
                rows.append([fname,run+1,seed,alg,val])
    with open("monkey_results.csv","w",newline="",encoding="utf-8-sig") as f:
        w=csv.writer(f); w.writerow(["function","run","seed","algorithm","best_value"]); w.writerows(rows)
    print("Saved monkey_results.csv")
