#!/usr/bin/env python
"""Field-UQ calibration sweep for E3 (dkappa fixed at 0, since the prequential evidence
is monotone and identifies dk_hat=0). We vary the Tikhonov ridge `lam` and the process-
noise inflation `sigma_Q` and report field rel_L2 / 95% coverage / NLPD, to pick an
HONESTLY-calibrated setting for the field-reconstruction deliverable (Task 1) and to
document how the generic-feature posterior UQ behaves (manuscript Limitations)."""
import os, sys
import numpy as np
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
sys.path.insert(0, os.path.join(_ROOT, "src")); sys.path.insert(0, _HERE)
from scipy.stats import norm
from run_e3 import (CompositeHeatTruth, Tanh2DSpaceTimeFeatures, interior_grid,
                    run_block_filter, predict_field, set_seed)

def build():
    seed = 20260616; set_seed(seed)
    kappa_m = 0.05; dk_true = 0.06
    inc_t = dict(xc=0.65, yc=0.65, w=0.12)
    inclusions = [dict(xc=0.65, yc=0.65, w=0.12, amp=dk_true)]
    degraded = [dict(xc=0.30, yc=0.35, w=0.10, amp=-0.030)]
    u0 = lambda X, Y: (np.sin(np.pi*X)*np.sin(np.pi*Y) + 0.5*np.sin(2*np.pi*X)*np.sin(np.pi*Y))
    prob = CompositeHeatTruth(61, kappa_m, inclusions, degraded, 0.5, 400, u0)
    rng_s = np.random.default_rng(seed+1)
    n_sensors = 16
    sensor_P = rng_s.uniform(0.12, 0.88, size=(n_sensors, 2))
    sensor_times = np.array([0.04, 0.10, 0.18, 0.28, 0.40, 0.49]); noise = 0.01
    records = []
    for t in sensor_times:
        yt = prob.field_at_points(sensor_P, t) + noise*rng_s.standard_normal(n_sensors)
        for i in range(n_sensors): records.append((sensor_P[i], float(t), float(yt[i])))
    edges = np.array([0.0,0.08,0.14,0.22,0.33,0.44,0.5]); nB=len(edges)-1
    sb=[[] for _ in range(nB)]
    for (P_s,t_s,y_s) in records:
        bi=max(min(np.searchsorted(edges,t_s,side="right")-1,nB-1),0); sb[bi].append((P_s,t_s,y_s))
    M=120
    feats_base=Tanh2DSpaceTimeFeatures(M,x_scale=3.5,y_scale=3.5,t_scale=2.0,seed=7)
    ff=lambda t0:feats_base.with_anchor(t0)
    P_coll=interior_grid(11); iface=interior_grid(7)
    return prob,ff,M,P_coll,iface,sb,edges,inc_t,degraded,kappa_m,noise

def evaluate(prob,ff,M,P_coll,sb,edges,params):
    blocks,_,_=run_block_filter(ff,M,0.0,params,prob,P_coll,sb,edges,gate=None)
    gq=np.linspace(0,1,41); GX,GY=np.meshgrid(gq,gq,indexing="ij")
    Pq=np.column_stack([GX.ravel(),GY.ravel()])
    zs=[];nl=[];rel=[]
    for t in [0.10,0.28,0.49]:
        mean,std=predict_field(blocks,Pq,t); truth=prob.field_at_points(Pq,t)
        std=np.maximum(std,1e-9); zs.append((truth-mean)/std)
        nl.append(0.5*np.log(2*np.pi*std**2)+0.5*(truth-mean)**2/std**2)
        rel.append(np.sqrt(np.mean((mean-truth)**2))/(np.sqrt(np.mean(truth**2))+1e-12))
    zall=np.concatenate(zs); hw=norm.ppf(0.975)
    cond=float(np.max([b.post.condition_number() for b in blocks]))
    return float(np.mean(rel)),float(np.mean(np.abs(zall)<=hw)),float(np.mean(np.concatenate(nl))),cond

if __name__=="__main__":
    prob,ff,M,P_coll,iface,sb,edges,inc_t,degraded,kappa_m,noise=build()
    base=dict(kappa_m=kappa_m,inc_template=inc_t,degraded=degraded,noise=noise,iface=iface,
              sigma_ic=5e-3,n_tcoll=3)
    print("%-9s %-9s %-9s | %-8s %-9s %-9s %-9s"%("lam","sigma_pde","sigma_Q","relL2","cov95","NLPD","cond"))
    for lam in [1e-4,1e-5,1e-6,1e-7]:
        for spde in [5e-3,1e-2]:
            for sQ in [5e-3,2e-2,5e-2]:
                p=dict(base,lam=lam,sigma_pde=spde,sigma_Q=sQ)
                rel,cov,nlpd,cond=evaluate(prob,ff,M,P_coll,sb,edges,p)
                print("%-9.0e %-9.0e %-9.0e | %-8.4f %-9.3f %-9.3f %-9.1e"%(lam,spde,sQ,rel,cov,nlpd,cond))
