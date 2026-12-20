"""Gaussian TTStack and small probe diagnostics for cycle-boundary adaptation.

The distribution is Definition 3.1, not the orthogonal-core OTTS variant.
The probe score is a realized squared-norm distortion on a small retained
space, never an OSE certificate for the following independently sampled cycle.
"""
import math
import numpy as np
from experiments.sketch_scaling_20261018.bounded_sketches import BoundedTTStackSketch
from experiments.neumann_large_pc_20261029.tt_problem import guard


def seed_for(master, purpose, cycle, rank, replicate=0):
    return int(np.random.SeedSequence(int(master),spawn_key=(771,int(purpose),int(cycle),
        int(rank),int(replicate))).generate_state(1,dtype=np.uint32)[0])


def gaussian_stack(shape,R,P,seed,cfg):
    needed=8*P*(R*R*sum(shape[:-1])+R*shape[-1])
    guard(cfg,'Gaussian TTStack core generation',2*needed)
    s=BoundedTTStackSketch(shape,R*P,seed,block_rank=R,method='ttstack',
        max_workspace_bytes=int(cfg.get('sketch_workspace_mib',64))*1024**2)
    s.metadata.update(distribution='Gaussian_TTStack',frozen_within_cycle=True,
        adaptive_parameters_only_at_cycle_boundaries=True)
    return s


def whitener_from_gram(gram,relative_cutoff=1e-10):
    H=np.asarray(gram,dtype=float)
    values,U=np.linalg.eigh((H+H.T)/2)
    scale=max(float(np.max(np.abs(values))),np.finfo(float).tiny)
    if values[0]<-1e-10*scale:
        raise FloatingPointError('Probe Gram is materially indefinite')
    keep=values>relative_cutoff*scale
    return U[:,keep]/np.sqrt(values[keep])[None,:]


def probe_score(Y,C):
    if C.shape[1]==0: raise ValueError('Empty retained probe space')
    Z=Y@C
    values=np.linalg.eigvalsh((Z.T@Z+(Z.T@Z).T)/2)
    return dict(epsilon_squared_norm=float(np.max(np.abs(values-1))),
        lambda_min=float(values[0]),lambda_max=float(values[-1]),
        effective_dimension=C.shape[1])


def prefix_score(unscaled,P,C):
    return probe_score(unscaled[:P].reshape(P*unscaled.shape[1],-1)/math.sqrt(P),C)
