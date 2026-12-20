"""Core-only nonnormal index-one stress fixtures; no online pollution injection.

The left/right zero eigenvectors are available only to offline audits and
manufacture of the reference. Clean constraints are satisfied across CP
terms, not separately by a zero local factor in each term.
"""
from pathlib import Path
import importlib.util
import sys

ANCHOR = Path(__file__).resolve().parents[1]/'sio_anchor_comparison_20261115'
sys.path.insert(0, str(ANCHOR))
from imports import common, core, torch, np, stable_norm
_spec = importlib.util.spec_from_file_location('stress_anchor_problem_helpers', ANCHOR/'problems.py')
_helpers = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_helpers)
apply_mpo = _helpers.apply_mpo
sum_mpo = _helpers.sum_mpo
mpo_frobenius = _helpers.mpo_frobenius


def rank_one_inner_longdouble(factors, x):
    """NumPy longdouble contraction; may equal float64 on Windows.

    The actual mantissa width is reported; this is not advertised as an
    independent high-precision calculation when that width is only 52 bits.
    """
    carry = np.ones(1, dtype=np.longdouble)
    for factor, g in zip(factors, x.cores):
        carry = np.einsum('a,aib,i->b', carry,
            g.detach().cpu().numpy().astype(np.longdouble),
            np.asarray(factor, dtype=np.longdouble), optimize=False)
    return carry[0]


def _cp_coefficient(factors, left_factors):
    z = np.longdouble(1.)
    for f, ell in zip(factors, left_factors):
        z *= np.dot(np.asarray(f, dtype=np.longdouble), np.asarray(ell, dtype=np.longdouble))
    return z


def make_problem(n=12, d=6, seed=102, shear=4., reference_pairs=3,
                 reference_mode='paired_cp', null_rhs=.1, spectrum='spread_mixed'):
    if n < 4 or d < 2 or shear < 0:
        raise ValueError('Require n>=4,d>=2,shear>=0')
    core.configure_tt('cpu')
    rng = np.random.default_rng(seed)
    negative = (n-1)//2+1
    if spectrum == 'spread_mixed':
        eigenvalues_other = np.r_[0., np.linspace(1., 1.1, n-1)]
        offset = (d-1)*1.1+2.5
        first = np.r_[0., -np.linspace(offset+1., offset, negative),
                      np.linspace(offset, offset+1.2, n-1-negative)]
        distinct_nonzero_eigenvalues = None
    elif spectrum == 'few_mixed':
        eigenvalues_other = np.r_[0., np.ones(n-1)]
        c = float(d+2)
        first = np.r_[0., -c*np.ones(negative), c*np.ones(n-1-negative)]
        # Distinct sets are {-c,...,-c+d-1}, {1,...,d-1}, {c,...,c+d-1}.
        distinct_nonzero_eigenvalues = 3*d-1
    elif spectrum == 'few_positive':
        eigenvalues_other = np.r_[0., np.ones(n-1)]
        first = eigenvalues_other.copy()
        distinct_nonzero_eigenvalues = d
    else:
        raise ValueError(spectrum)
    scale = float(first.max()+(d-1)*eigenvalues_other.max())
    values = [first]+[eigenvalues_other]*(d-1)
    local, transforms, left_factors, right_factors = [], [], [], []
    local_norms, local_left_defects = [], []
    h = float(np.sqrt(1.+shear**2))
    t = np.eye(n); t[0,1] = shear/h; t[1,1] = 1./h
    ti = np.eye(n); ti[0,1] = -shear; ti[1,1] = h
    for eigenvalues in values:
        orth, r = np.linalg.qr(rng.normal(size=(n,n)))
        orth = orth@np.diag(np.where(np.diag(r)>=0., 1., -1.))
        transform, inverse = orth@t, ti@orth.T
        matrix = transform@np.diag(eigenvalues/scale)@inverse
        qloc = orth[:,0].copy()
        ell = orth[:,0]-shear*orth[:,1]
        local.append(torch.as_tensor(matrix, dtype=torch.float64))
        transforms.append(transform)
        right_factors.append(qloc)
        left_factors.append(ell)
        local_norms.append(float(np.linalg.norm(matrix, 2)))
        local_left_defects.append(float(np.linalg.norm(ell@matrix)))
    mpo = sum_mpo(local)
    q = common._rank_one(right_factors)
    qnorm = stable_norm(q)
    q = q.scaled(1./qnorm)
    left_factors[0] = left_factors[0]*qnorm
    ell = common._rank_one(left_factors)

    def random_factors():
        ans = [rng.normal(size=n) for _ in range(d)]
        return [v/np.linalg.norm(v) for v in ans]

    terms, weights, pair_metadata = [], [], []
    if reference_mode == 'paired_cp':
        for j in range(reference_pairs):
            u, v = random_factors(), random_factors()
            cu, cv = _cp_coefficient(u,left_factors), _cp_coefficient(v,left_factors)
            if abs(cu)>abs(cv):
                u,v,cu,cv = v,u,cv,cu
            if cv == 0:
                raise ValueError('Degenerate random reference pair')
            ratio = float(cu/cv)
            amplitude = float(rng.uniform(.7,1.3))
            terms.extend([common._rank_one(u), common._rank_one(v)])
            weights.extend([amplitude, -amplitude*ratio])
            pair_metadata.append(dict(left_u=float(cu),left_v=float(cv),ratio=ratio))
    elif reference_mode == 'global_projected':
        for _ in range(reference_pairs):
            terms.append(common._rank_one(random_factors())); weights.append(float(rng.normal()))
        raw = core.ttn_linear_combination(terms,weights)
        coefficient = float(rank_one_inner_longdouble(left_factors,raw))
        terms.append(q); weights.append(-coefficient)
    else:
        raise ValueError(reference_mode)
    reference = core.ttn_linear_combination(terms,weights)
    reference = reference.scaled(1./stable_norm(reference))
    action = lambda x:apply_mpo(mpo,x)
    rhs = core.ttn_axpy(action(reference),q,float(null_rhs),eps=None)
    projector_norm = stable_norm(ell)
    name = (f'oblique_shear_{shear:g}' if spectrum == 'spread_mixed'
            else f'oblique_{spectrum}_shear_{shear:g}')
    p = dict(shape=(n,)*d, b=rhs, reference=reference, constant=q, left=ell,
        action=action, operator_cores=mpo, index=1,
        operator_norm_upper=float(sum(local_norms)), operator_norm=float(sum(local_norms)),
        operator_frobenius=mpo_frobenius(mpo),
        transformed_operator_frobenius=mpo_frobenius(mpo,2),
        _left_factors=left_factors,
        metadata=dict(case=name,family='oblique_shear',n=n,d=d,N=n**d,
            problem_seed=seed,index=1,shear=float(shear),zero_multiplicity=1,
            nonsymmetric=bool(shear>0),positive_and_negative_spectrum=spectrum!='few_positive',
            spectrum_design=spectrum,distinct_nonzero_eigenvalues=distinct_nonzero_eigenvalues,
            spectral_min=float(first.min()/scale),spectral_max=1.,nonzero_gap=1/scale,
            local_eigenvalues_before_scale=[v.tolist() for v in values],scale=scale,
            operator='Orthogonally mixed normalized-shear similarity of diagonal Kronecker sum; rank-two MPO',
            target_projector_norm=(1.+shear**2)**(d/2),
            measured_projector_norm=projector_norm,
            similarity_condition_upper=float(np.linalg.cond(t)**d),
            local_left_null_defects=local_left_defects,
            reference_mode=reference_mode,reference_pairs=reference_pairs,
            reference_cp_terms=len(terms),reference_max_rank=max(reference.ranks),
            reference_pair_coefficients=pair_metadata,
            clean_constraint='Across-term cancellation of the global left-null functional; no termwise zero local factor',
            rhs=f'A*x_D+{null_rhs:g}*q',dense_global_objects=False,
            index_argument='Diagonal similarity; only the all-zero local indices give zero. Negative first-mode branches stay below zero, so the zero eigenvalue is unique and semisimple.',
            oracle_use='Manufacturing and offline diagnostics only; no null term added to online iterates'))
    return p


def operator_audit(p):
    a,q,ell,ref = p['action'],p['constant'],p['left'],p['reference']
    ref_null = rank_one_inner_longdouble(p['_left_factors'],ref)
    qnorm = stable_norm(q)
    return dict(**p['metadata'],null_action_norm=stable_norm(a(q)),
        duality_error=abs(float(rank_one_inner_longdouble(p['_left_factors'],q))-1.),
        reference_null_coefficient=float(ref_null),
        projector_norm=qnorm*stable_norm(ell),
        operator_frobenius=p['operator_frobenius'],
        transformed_operator_frobenius=p['transformed_operator_frobenius'],
        longdouble_mantissa_bits=int(np.finfo(np.longdouble).nmant),
        audit_arithmetic='NumPy longdouble; on this platform inspect mantissa bits before claiming extra precision',
        backward_error_definition='||A(b-Ax)||F/(||A^2||F ||x||F+||Ab||F)',
        global_dense_allocations=False)


def audit(p,x):
    a,ref,q,ell = p['action'],p['reference'],p['constant'],p['left']
    err = core.ttn_axpy(x,ref,-1.,eps=None)
    nc = float(rank_one_inner_longdouble(p['_left_factors'],x))
    rc = float(rank_one_inner_longdouble(p['_left_factors'],ref))
    ec = float(rank_one_inner_longdouble(p['_left_factors'],err))
    correct = core.ttn_axpy(err,q,-ec,eps=None)
    residual = core.ttn_axpy(p['b'],a(x),-1.,eps=None)
    transformed = a(residual)
    nt,ng,nx = stable_norm(transformed),stable_norm(a(p['b'])),stable_norm(x)
    nr,ne,npe = stable_norm(ref),stable_norm(err),stable_norm(correct)
    nq = stable_norm(q); nell = stable_norm(ell); nqe = abs(ec)*nq
    double_coeff = float(core.ttn_inner(ell,err))
    return dict(drazin_relative_error=ne/nr,
        null_relative_error=nqe/nr,null_coefficient=ec,
        output_null_relative_error=abs(nc)*nq/nr,
        output_null_coefficient=nc,reference_null_coefficient=rc,
        null_coefficient_double=double_coeff,
        null_coefficient_precision_discrepancy=abs(ec-double_coeff),
        projector_norm=nq*nell,
        distance_to_range_relative=abs(ec)/(nell*nr),
        projected_decomposition_cancellation_ratio=(npe+nqe)/max(ne,1e-300),
        correct_space_relative_error=npe/nr,
        true_transformed_residual=nt/ng,
        transformed_backward_error=nt/(p['transformed_operator_frobenius']*nx+ng),
        ordinary_backward_error=stable_norm(residual)/(p['operator_frobenius']*nx+stable_norm(p['b'])),
        max_solution_rank=max(x.ranks),solution_norm=nx)


def make_stress_problem(n=12,d=6,shear=4.,seed=102,reference='paired_cp',pairs=3,
                        spectrum='spread_mixed'):
    return make_problem(n=n,d=d,shear=shear,seed=seed,reference_mode=reference,
                        reference_pairs=pairs,spectrum=spectrum)


audit_stress = audit
operator_audit_stress = operator_audit


def high_precision_null_audit(p,x,dps=60):
    """Independent mpmath contraction of stored float64 cores (offline only).

    Both the local physical-index contractions and the rank contractions use
    arbitrary precision. This audits the represented TT tensors, not an ideal
    exact-real fixture; it therefore reports the nonzero reference floor too.
    """
    import mpmath as mp
    with mp.workdps(dps):
        factors=[[mp.mpf(float(v)) for v in f] for f in p['_left_factors']]

        def contraction(tensor):
            carry=[mp.mpf(1)]
            for ell,g in zip(factors,tensor.cores):
                data=g.detach().cpu().numpy()
                left,n,right=data.shape
                local=[[mp.fsum(ell[i]*mp.mpf(float(data[a,i,b])) for i in range(n))
                        for b in range(right)] for a in range(left)]
                carry=[mp.fsum(carry[a]*local[a][b] for a in range(left)) for b in range(right)]
            return carry[0]

        out,ref=contraction(x),contraction(p['reference'])
        q=contraction(p['constant'])
        result=dict(decimal_digits=dps,output_null_coefficient_mp=mp.nstr(out,dps),
            reference_null_coefficient_mp=mp.nstr(ref,dps),
            error_null_coefficient_mp=mp.nstr(out-ref,dps),
            duality_defect_mp=mp.nstr(q-1,dps),
            error_null_coefficient_float=float(out-ref),
            source='Stored TT cores and stored left factors converted exactly from float64; all contractions in mpmath')
    return result
