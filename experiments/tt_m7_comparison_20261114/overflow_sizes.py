"""L4 transfer-probability sweep at 12^7 paired with the 7^7 reference."""
from pathlib import Path
import argparse
import base64
import hashlib
import inspect
import json
import re
import struct
import tempfile
import zlib

import overflow_weak as ref

OUT = ref.ROOT / 'overflow_sizes'
NAME = 'Overflow_Sizes_L4.ipynb'
THETA = (.001, .01, .05, 1.)
METHODS = [('baseline', None), ('direct', 200), ('direct', 343)]


def scale(job, theta):
    """The reference job already contains the conditional-routing operator."""
    import hashlib, struct
    cfg, fs = job['config'], job['files']
    assert (cfg['n'], cfg['d'], cfg['N']) == (7, 7, 7**7)
    cfg.update(n=12, N=12**7)
    job['reference_rhs'] = hashlib.sha256(struct.pack('<84d', *([1.]*72+[0.]*11+[1.]))).hexdigest()
    for path, old, new in [
        ('chain_runner.py', '(7,7,7**7)', '(12,7,12**7)'),
        ('compare_baselines.py', 'dims != (7,)*7', 'dims != (12,)*7'),
        ('compare_baselines.py', '7^7 chain problem', '12^7 chain problem'),
        ('chain_models.py', 'self.theta='+repr(job['theta'])+'\n', 'self.theta='+repr(theta)+'\n')
    ]:
        assert fs[path].count(old) == 1, (path, old)
        fs[path] = fs[path].replace(old, new)
    job['theta'] = theta
    return job


def make(theta):
    payload, _ = ref.make(theta=.01)
    job = scale(json.loads(zlib.decompress(base64.b64decode(payload))), theta)
    for name, src in job['files'].items():
        compile(src, name, 'exec')
    raw = json.dumps(job, separators=(',', ':'), sort_keys=True).encode()
    return base64.b64encode(zlib.compress(raw,9)).decode(), hashlib.sha256(raw).hexdigest()


def runner_source():
    check = inspect.getsource(ref.check_row).replace('[7]*7','[12]*7').replace(
        'in (.05,.01,.001)', 'in (1.,.05,.01,.001)').replace(
        "2*r['steps']", "2*r['stats']['attempted_iterations']")
    return check + '\n' + inspect.getsource(ref.run)


def validate(rows, full=True):
    ns = {}
    exec(runner_source(), ns)
    old = json.loads((ref.DIRECT/'records.json').read_text(encoding='utf8'))
    levels = list(dict.fromkeys(r['theta'] for r in rows))
    assert levels and (not full or set(levels) == set(THETA))
    assert len({r['problem']['operator_hash'] for r in rows}) == len(levels)
    for theta in levels:
        group = [r for r in rows if r['theta']==theta]
        payload, h = make(theta)
        job = json.loads(zlib.decompress(base64.b64decode(payload)))
        assert [(r['construction'],r['rank_cap']) for r in group] == METHODS
        for r, match in zip(group, old):
            ns['check_row'](r,False)
            assert r['source_sha256']==h and r['strategy']==match['strategy']
            assert r['env']==rows[0]['env'] and r['problem']==group[0]['problem']
            assert r['problem']['rhs_hash']==job['reference_rhs']
            assert r['config']==dict(match['config'], n=12, N=12**7)
            params=r['problem']['params']
            assert params['capacity']==11 and max(r['precheck'].values()) < 2.e-12
            for v in ('arrival_rates','service_rates'):
                assert params[v]==match['problem']['params'][v]
            print(theta, r['strategy'],r['status'],r.get('correction_directions',r['steps']),
                  r['online'],r['dense_check'],r.get('peak_rank'), r['peak_basis_bytes']/2**20)


def build():
    enc, h = ref.make(theta=.01)
    hashes = {t:make(t)[1] for t in THETA}
    launch = 'import base64,json,zlib,hashlib\n'+runner_source()+'\n'+inspect.getsource(scale)
    launch += '\nhashes='+repr(hashes)+'\npayload=(\n'+'\n'.join(repr(enc[i:i+120]) for i in range(0,len(enc),120))+'\n)\n'
    launch += 'original=zlib.decompress(base64.b64decode(payload))\nassert hashlib.sha256(original).hexdigest()=='+repr(h)+'\n'
    launch += """size_rows=[]
for theta,expected in hashes.items():
    job=scale(json.loads(original),theta)
    packet=json.dumps(job,separators=(',',':'),sort_keys=True).encode()
    assert hashlib.sha256(packet).hexdigest()==expected
    batch=run(base64.b64encode(zlib.compress(packet,9)),expected)
    size_rows.extend(batch)
    print('SIZE_DONE',theta,len(size_rows),flush=True)
assert len({r['problem']['operator_hash'] for r in size_rows})==4
assert len({r['problem']['rhs_hash'] for r in size_rows})==1
print('SIZE_VERIFIED',len(size_rows))
"""
    pack = """from pathlib import Path
import hashlib,base64,zlib,json
assert len(size_rows)==12
for r in size_rows:
    check_row(r,False)
    print('SIZE_REPORT',r['theta'],r['strategy'],r.get('correction_directions',r['steps']),r['online'],r['dense_check'],r.get('peak_rank'),r['peak_basis_bytes']/2**20)
body=json.dumps(size_rows,separators=(',',':'),allow_nan=False).encode()
Path('overflow_sizes_L4.json').write_bytes(body)
data=base64.b64encode(zlib.compress(body,9)).decode()
print('SIZE_ARCHIVE',hashlib.sha256(body).hexdigest(),len(data))
for start in range(0,len(data),1800):
    print('SIZE_PART',start,data[start:start+1800])
print('SIZE_END')
"""
    download = "from google.colab import files\nfiles.download('overflow_sizes_L4.json')\n"
    cells = [dict(cell_type='markdown',metadata={'id':'sizesnote'},source=[
        '### 溢出排队模型 · 12⁷ · NVIDIA L4\n',
        'θ = 0.001, 0.01, 0.05, 1。每档依次执行 DGMRES(40) 和直接构造 TT-sDGMRES（秩上限 200、343）。第一个单元逐组保存，第二个单元校验并打包，第三个下载。'])]
    for i,part in enumerate((launch,pack,download)):
        compile(part,'<cell>','exec')
        cells.append(dict(cell_type='code',execution_count=None,metadata={'id':'size'+str(i)},outputs=[],source=part.splitlines(keepends=True)))
    nb = dict(nbformat=4,nbformat_minor=0,metadata=dict(accelerator='GPU',colab=dict(name=NAME,gpuType='L4',provenance=[]),
              kernelspec=dict(name='python3',display_name='Python 3')),cells=cells)
    OUT.mkdir(exist_ok=True)
    (OUT/NAME).write_text(json.dumps(nb,ensure_ascii=False),encoding='utf8')
    print(hashes)


def read(path):
    text=path.read_text(encoding='utf-8-sig')
    if path.suffix=='.ipynb':
        text='\n'.join(''.join(o.get('text',[])) for c in json.loads(text)['cells'] for o in c.get('outputs',[]))
    if text.lstrip().startswith('['):
        rows=json.loads(text)
    else:
        text='SIZE_ARCHIVE '+text.rsplit('SIZE_ARCHIVE ',1)[1].split('SIZE_END',1)[0]
        h,n=re.findall(r'SIZE_ARCHIVE\s+([a-f0-9]{64})\s+(\d+)',text)[-1]
        data=''
        for offset,piece in re.findall(r'SIZE_PART\s+(\d+)\s+([A-Za-z0-9+/=]+)',text):
            assert int(offset)==len(data)
            data+=piece
        assert len(data)==int(n)
        raw=zlib.decompress(base64.b64decode(data))
        assert hashlib.sha256(raw).hexdigest()==h
        print('Verified', h)
        rows=json.loads(raw)
    validate(rows)
    archive=OUT/'records.json'
    if archive.exists():
        if rows!=json.loads(archive.read_text(encoding='utf8')):
            raise ValueError("Different measurements already exist.")
        return
    with tempfile.TemporaryDirectory(dir=OUT) as work:
        dest=Path(work)/archive.name
        dest.write_text(json.dumps(rows,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
        dest.replace(archive)


def check():
    ns={}
    exec(runner_source(),ns)
    for theta in THETA:
        original,_=ref.make(True,theta)
        pkg=json.loads(zlib.decompress(base64.b64decode(original)))
        ref12=json.loads(zlib.decompress(base64.b64decode(make(theta)[0])))
        for name in ('chain_runner.py','compare_baselines.py','chain_models.py','fast_stencil.py'):
            pkg['files'][name]=ref12['files'][name]
        raw=json.dumps(pkg,sort_keys=True,separators=(',',':')).encode()
        ns['run'](base64.b64encode(zlib.compress(raw)),hashlib.sha256(raw).hexdigest())


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--build',action='store_true')
    ap.add_argument('--check',action='store_true')
    ap.add_argument('--read',type=Path)
    args=ap.parse_args()
    if args.build:build()
    if args.check:check()
    if args.read:read(args.read)
