"""Build a self-contained Colab cell without starting a run."""
import base64
import hashlib
import io
import json
import zlib
import zipfile
from pathlib import Path
from prepare import OUT, payload

def files():
    fs = json.loads(zlib.decompress(base64.b64decode(payload(False)[0])))["files"]
    digest = hashlib.sha256(json.dumps(fs,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    fs["source.sha256"] = digest
    fs["tt_baseline.py"] = Path(__file__).with_name("tt_baseline.py").read_text(encoding="utf8")
    return fs

def build():
    dest = OUT / "tt_baseline"
    dest.mkdir(exist_ok=True, parents=True)
    fs = files()
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name, src in fs.items():
            z.writestr(name, src)
    body = data.getvalue()
    target = dest/"tt_baseline.zip"
    # Preserve the exact archive hash recorded by the Colab notebook.
    if target.exists():
        with zipfile.ZipFile(target) as z:
            if set(z.namelist()) == set(fs) and all(z.read(n) == s.encode('utf8') for n,s in fs.items()):
                body = target.read_bytes()
            elif (dest/'formal'/'summary.csv').exists():
                raise ValueError("The saved run used different code. Keep its matching archive.")
    if not target.exists() or target.read_bytes()!=body:
        target.write_bytes(body)
    content = '''import io, zipfile, base64, subprocess, sys, hashlib, pathlib
td=pathlib.Path("/content/tt_baseline_study")
td.mkdir(exist_ok=True)
b=base64.b64decode("%s")
assert hashlib.sha256(b).hexdigest()=="%s"
for stage, flags in [('pilot','--dims 5 --eps 1e-10 --maxit 60'), ('formal','--eps 1e-13 --maxit 100 --repeats 3')]:
    with zipfile.ZipFile(io.BytesIO(b)) as z:
        z.extractall(td/stage)
    subprocess.run([sys.executable,"-u","tt_baseline.py","--device","cuda","--run",*flags.split()],cwd=td/stage,check=True)
''' % (base64.b64encode(body).decode(), hashlib.sha256(body).hexdigest())
    (dest/"tt_baseline_cell.py").write_text(content, encoding="utf8")
    print(dest, len(content))

if __name__=="__main__":
    build()
