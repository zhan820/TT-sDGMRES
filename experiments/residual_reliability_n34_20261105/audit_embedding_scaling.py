"""Measure ||S Ab||/||Ab|| for the actual fixed sketches, using TT only.

This does not change either solver, stopping rule, or source observations.
It permits an explicitly labelled common-denominator diagnostic plot.
"""
import argparse
import json
from pathlib import Path
from run_experiment import make_problem,RowKR,la,write_json


def main(root):
    design=json.loads((root/'design.json').read_text());preset=design['preset']
    selection=json.loads((root/'selected_runs.json').read_text()) if (root/'selected_runs.json').exists() else {}
    records=[]
    for d in preset['dimensions']:
        folder=root/selection.get(f'main_d{d}',f'main_d{d}')
        cfg=json.loads((folder/'config.json').read_text())
        problem=make_problem(cfg['n'],d,cfg)
        for seed in cfg['seeds']:
            sketch=RowKR(problem['shape'],cfg['rows'],seed)
            factor=float(la.norm(sketch.apply(problem['g'])))/problem['g_norm']
            records.append(dict(d=d,n=cfg['n'],seed=seed,rows=cfg['rows'],
                rhs_norm_ratio=factor,config=cfg))
    write_json(root/'rhs_normalization.json',dict(
        definition='rhs_norm_ratio = norm(S Ab)/norm(Ab)',
        use='Common-denominator sketch residual = reported sketched residual times rhs_norm_ratio',
        does_not_change='Solver, stopping criterion, random maps, or unmodified measured residuals',
        records=records))
    print(json.dumps([dict(d=r['d'],seed=r['seed'],ratio=r['rhs_norm_ratio']) for r in records]))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path,nargs='?',default=Path(__file__).parent/'results')
    main(parser.parse_args().root)
