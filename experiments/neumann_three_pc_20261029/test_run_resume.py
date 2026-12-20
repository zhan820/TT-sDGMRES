"""Provenance checks for reusing measured deterministic baselines."""
import hashlib
import json
import subprocess

import pytest

from . import run as runner


def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value),encoding='utf-8')


def previous_run(tmp_path,method='tt_dgmres',finished=True):
    source=tmp_path/'previous'; config=runner.preset()
    config.update(sizes=[108],d=5)
    for key in ('solution_recovery','stta_rank','stta_oversampling','stta_cache_mib'):
        config.pop(key)
    dump(source/'config.json',config)
    job=dict(n=108,method=method,seed=3,directory=f'n108/{method}_seed3')
    result=dict(summary=dict(method=method,seed=3,status='time_limit',
                            algorithm_seconds=1801.5),
                history=[dict(iteration=1,backward_error=.01,algorithm_seconds=2.)])
    dump(source/job['directory']/'result.json',result)
    (source/job['directory']/'history.jsonl').write_text(json.dumps(result['history'][0])+'\n',encoding='utf-8')
    (source/job['directory']).with_suffix('.log').write_text('original measurement\n',encoding='utf-8')
    dump(source/'status.json',dict(completed=[dict(job,exit_code=0)] if finished else [],status='running'))
    current=runner.preset(); current.update(sizes=[108],d=5,reuse_baseline_run=str(source))
    return source,current,job


def test_reuse_retains_measurement_and_original_files(tmp_path):
    source,current,job=previous_run(tmp_path)
    original={p.relative_to(source):p.read_bytes() for p in source.rglob('*') if p.is_file()}
    verified=runner.baseline_reuse_source(current)
    destination=tmp_path/'new'
    record=runner.reuse_baseline(verified,job,destination)
    assert record['reused'] and record['summary']['algorithm_seconds']==1801.5
    result=json.loads((destination/job['directory']/'result.json').read_text())
    assert result['history']==json.loads(original[(source/job['directory']/'result.json').relative_to(source)])['history']
    provenance=result['summary']['baseline_reuse']
    for relative,data in original.items():
        assert (source/relative).read_bytes()==data
    key=job['directory']+'/result.json'
    assert provenance['source_sha256'][key]==hashlib.sha256(original[(source/key).relative_to(source)]).hexdigest()
    assert (destination/job['directory']/'history.jsonl').read_bytes()==(source/job['directory']/'history.jsonl').read_bytes()
    assert (destination/job['directory']).with_suffix('.log').read_bytes()==(source/job['directory']).with_suffix('.log').read_bytes()


@pytest.mark.parametrize('key,value',[
    ('sizes',[256]),('d',6),('target',1e-6),('rank_cap',150),
    ('round_eps',1e-8),('update_eps',1e-8),('preconditioner','exponential_sum_right'),
    ('problem_seed',9),('maxit',100),('max_seconds',500),('workspace_mib',1024),
    ('basis_mib',1024),('preconditioner_eps',1e-8),('exponential_q',12),('seeds',[4,3,5])])
def test_reuse_rejects_changed_baseline_parameters(tmp_path,key,value):
    _,current,_=previous_run(tmp_path)
    current[key]=value
    with pytest.raises(ValueError,match='configuration mismatch'):
        runner.baseline_reuse_source(current)


def test_sketch_settings_and_other_sketch_seeds_do_not_change_baseline(tmp_path):
    source,current,_=previous_run(tmp_path)
    current.update(rows=1024,block_rank=8,solution_recovery='stta',stta_rank=75,
                   stta_oversampling=30,stta_cache_mib=256,seeds=[3,7,11])
    assert runner.baseline_reuse_source(current)==source


def test_stochastic_job_is_never_reused(tmp_path):
    source,current,job=previous_run(tmp_path,method='tt_sdgmres')
    assert runner.reuse_baseline(runner.baseline_reuse_source(current),job,tmp_path/'new') is None
    assert not (tmp_path/'new').exists()


def test_baseline_subset_sizes_are_allowed_but_unknown_sizes_rejected(tmp_path):
    source,current,_=previous_run(tmp_path)
    saved=json.loads((source/'config.json').read_text())
    saved['sizes']=[108,256,512,1024]
    dump(source/'config.json',saved)
    current['sizes']=[108]
    assert runner.baseline_reuse_source(current)==source.resolve()
    current['sizes']=[128]
    with pytest.raises(ValueError,match='sizes missing'):
        runner.baseline_reuse_source(current)


def test_unfinished_and_missing_results_are_run_again(tmp_path):
    source,current,job=previous_run(tmp_path,finished=False)
    assert runner.reuse_baseline(source,job,tmp_path/'new') is None
    dump(source/'status.json',dict(completed=[dict(job,exit_code=0)]))
    (source/job['directory']/'result.json').unlink()
    assert runner.reuse_baseline(source,job,tmp_path/'new') is None
    assert not (tmp_path/'new').exists()


def test_inconsistent_result_identity_is_not_silently_reused(tmp_path):
    source,_,job=previous_run(tmp_path)
    path=source/job['directory']/'result.json'
    result=json.loads(path.read_text()); result['summary']['method']='tt_sdgmres'; dump(path,result)
    with pytest.raises(ValueError,match='identity mismatch'):
        runner.reuse_baseline(source,job,tmp_path/'new')


@pytest.mark.parametrize('key,value',[
    ('solution_recovery','unknown'),('stta_rank',0),('stta_rank',301),('stta_rank',2.5),
    ('stta_oversampling',-1),('stta_oversampling',True),('stta_cache_mib',-1),
    ('stta_cache_mib',float('nan')),('reuse_baseline_run','relative/path')])
def test_validate_recovery_and_reuse_settings(key,value):
    config=runner.preset(); config[key]=value
    with pytest.raises(ValueError): runner.validate(config)


def test_zero_oversampling_and_disk_only_cache_are_allowed():
    config=runner.preset(); config.update(stta_oversampling=0,stta_cache_mib=0)
    assert runner.validate(config) is config


def test_wait_preserves_hard_timeout(tmp_path,monkeypatch):
    class Process:
        killed=False
        def poll(self): return None
        def kill(self): self.killed=True
        def wait(self,timeout=None):
            assert timeout is None
            return -9
    clock=iter([0.,0.,11.])
    monkeypatch.setattr(runner.time,'monotonic',lambda:next(clock))
    process=Process()
    assert runner.wait_with_progress(process,tmp_path,tmp_path,lambda _:None,timeout=10)==-999
    assert process.killed


def test_progress_plot_requires_new_history(tmp_path,monkeypatch):
    history=tmp_path/'history.jsonl'; history.write_text('{}\n')
    plotted=[]
    class Process:
        calls=0
        def poll(self): return 0 if self.calls==2 else None
        def wait(self,timeout=None):
            self.calls+=1
            raise subprocess.TimeoutExpired('worker',timeout)
    clock=iter([0.,0.,0.,61.,61.,61.,122.,122.])
    monkeypatch.setattr(runner.time,'monotonic',lambda:next(clock))
    assert runner.wait_with_progress(Process(),tmp_path,tmp_path,lambda p:plotted.append(p),timeout=300)==0
    assert plotted==[tmp_path]


def test_new_comparison_and_explicit_stta_reuse(tmp_path):
    source,current,job=previous_run(tmp_path,method='tt_sdgmres')
    old=json.loads((source/'config.json').read_text())
    for key in ('solution_recovery','stta_rank','stta_oversampling','stta_cache_mib'):
        old[key]=current[key]
    dump(source/'config.json',old)
    path=source/job['directory']/'result.json'
    result=json.loads(path.read_text()); result['summary']['stta_enabled']=True
    dump(path,result)
    current.pop('reuse_baseline_run')
    current.update(sizes=[108,256,512,1024],methods=['tt_dgmres','tt_sdgmres','tt_sdgmres_kr_adaptive'],
                   reuse_method_runs={'tt_sdgmres':str(source)})
    runner.validate(current)
    sources=runner.method_reuse_sources(current)
    record=runner.reuse_method(sources,job,tmp_path/'new')
    assert record['reused'] and record['summary']['algorithm_seconds']==1801.5
    assert 'method_reuse' in record['summary']
    assert runner.reuse_method(sources,dict(job,n=256,directory='n256/tt_sdgmres_seed3'),tmp_path/'new') is None
    current['rows']*=2
    with pytest.raises(ValueError,match='configuration mismatch'):
        runner.method_reuse_sources(current)


@pytest.mark.parametrize('method,special_key',[
    ('tt_sdgmres_kr_adaptive','kr_validation_samples'),
    ('tt_sdgmres_fused','fused_round_initial')])
def test_fifth_line_reuses_matching_nonstta_comparators(tmp_path,method,special_key):
    source,current,job=previous_run(tmp_path,method=method)
    old=json.loads((source/'config.json').read_text())
    for key in ('solution_recovery','stta_rank','stta_oversampling','stta_cache_mib'):
        old[key]=current[key]
    old[special_key]=16;current[special_key]=16
    dump(source/'config.json',old)
    path=source/job['directory']/'result.json';result=json.loads(path.read_text())
    result['summary'].update(stta_enabled=False,kr_adaptive_enabled=method=='tt_sdgmres_kr_adaptive',
                             restarting=False,fusion=dict(outer_A_squared=True))
    dump(path,result)
    current.pop('reuse_baseline_run')
    current['reuse_method_runs']={method:str(source)}
    before=path.read_bytes()
    sources=runner.method_reuse_sources(current)
    copied=runner.reuse_method(sources,job,tmp_path/'new')
    assert copied['reused'] and copied['summary']['algorithm_seconds']==1801.5
    assert path.read_bytes()==before
    assert copied['summary']['method_reuse']['source_sha256']
    current[special_key]=32
    with pytest.raises(ValueError,match='configuration mismatch'):
        runner.method_reuse_sources(current)
