"""One paired full solve per family; preparation included in iteration timing."""
import hashlib
import json
import random
import shutil
from pathlib import Path
import run_experiments as runner
from exact_power_sketch import ExactKroneckerPower


def main():
    runner.torch.set_num_threads(1)
    runner.torch.set_num_interop_threads(1)
    out = runner.OUT/'exact_power_full_solver'
    out.mkdir(parents=True, exist_ok=True)
    config = json.loads((runner.OUT/'pilot_protocol.json').read_text(encoding='utf-8'))
    sources = list(config['source_hashes']) + [
        str(Path(__file__).relative_to(runner.ROOT)),
        'experiments/preventive_stability_20261021/exact_power_sketch.py']
    hashes = {}
    for source in sources:
        path = runner.ROOT/source
        hashes[source] = hashlib.sha256(path.read_bytes()).hexdigest()
        destination = out/'sources'/source
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
    protocol = dict(config=config, cases=runner.CASES, seeds=[107,20261018],
                    source_hashes=hashes, repeats=1,
                    policy='rescue unchanged; only outer operator-image contraction differs',
                    preparation='lazy first call, included in iteration time',
                    precision='same arithmetic map, different floating-point contraction order')
    (out/'protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    old = runner.stability_solver.apply_operator_chain
    jobs = [(case, mode) for case in runner.CASES for mode in ('layered','prepared')]
    random.Random(2026102142).shuffle(jobs)
    metadata = []
    with runner.threadpool_limits(limits=1):
        for case, mode in jobs:
            output = out/(case['name']+'_'+mode+'.jsonl')
            if output.exists():
                raise RuntimeError('Use a new output location; do not overwrite previous runs')
            cache = []
            def prepared(sketch, cores, vector, exponent):
                if not cache:
                    cache.append(ExactKroneckerPower(cores, exponent))
                return cache[0](sketch, cores, vector, exponent)
            runner.stability_solver.apply_operator_chain = old if mode=='layered' else prepared
            try:
                runner.record_run(case, (107,20261018), 'rescue', config, output)
                runner.summarize(output)
            finally:
                runner.stability_solver.apply_operator_chain = old
            metadata.append(dict(case=case['name'], mode=mode,
                                 power_metadata=cache[0].metadata if cache else None))
    (out/'preparation_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')


if __name__=='__main__':
    main()
