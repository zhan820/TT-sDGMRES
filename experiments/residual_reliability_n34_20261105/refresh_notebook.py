"""Save current code/status/figures in the review notebook without rerunning solvers.

Reuse already audited figures. Avoid a second plot writer racing the periodic
postprocessor, and omit the one-minute monitor only during this saved refresh.
Original cell sources and metadata are restored before saving.
"""
import copy
from pathlib import Path
import nbformat
from nbclient import NotebookClient

root=Path(__file__).resolve().parent
path=root/'Residual_reliability.ipynb'
notebook=nbformat.read(path,as_version=4)
saved=[(c.source,copy.deepcopy(c.metadata)) for c in notebook.cells]
for cell in notebook.cells:
    if cell.cell_type!='code':continue
    if 'for _ in range(12)' in cell.source:
        cell.metadata['tags']=list(cell.metadata.get('tags',[]))+['skip-execution']
    if 'completed = subprocess.run' in cell.source and 'residual_reliability' in cell.source:
        start=cell.source.index('for name in [') if 'for name in [' in cell.source else cell.source.index('display(Image')
        cell.source=cell.source[start:]
NotebookClient(notebook,timeout=180,kernel_name='case3',
               resources={'metadata':{'path':str(root)}}).execute()
for cell,(source,metadata) in zip(notebook.cells,saved):
    cell.source=source;cell.metadata=metadata
temporary=root/'Residual_reliability.refreshed.ipynb'
nbformat.write(notebook,temporary);temporary.replace(path)
print('Review notebook saved; no solver or plot regeneration launched',flush=True)
