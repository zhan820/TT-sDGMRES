"""Export Chinese tables from the coupled experiment's recorded timing runs.

No numerical solve is performed. All planned records are represented, including
OOM and (only with --allow-partial) pending runs. Diagnostic timings are rejected.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
METHODS = ('dgmres', 'tt_dgmres', 'tt_sdgmres')
LABELS = {'dgmres': 'DGMRES', 'tt_dgmres': 'TT-DGMRES', 'tt_sdgmres': 'TT-sDGMRES'}
MIB = 2**20
NUMERIC_FIELDS = ('iterations', 'cycles', 'true_relative_residual', 'relative_solution_error',
                  'solve_call_seconds', 'peak_basis_bytes', 'peak_gpu_allocated_bytes')
CSV_FIELDS = ('运行编号', '配置', 'N', '对流系数', '指标a', '方法', '草图种子', '状态',
              '达到残差容差', '累计Arnoldi步数', '重启周期数', '真实相对变换残差', '相对解误差',
              '完整求解调用耗时_秒', 'Krylov基峰值存储_MiB', 'GPU已分配显存峰值_MiB',
              'Krylov基峰值存储_字节', 'GPU已分配显存峰值_字节', '原始状态')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_key(case):
    return hashlib.sha256(json.dumps(case, sort_keys=True).encode()).hexdigest()[:16]


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def load_records(directory, allow_partial=False):
    directory = Path(directory)
    manifest_path = directory/'manifest.json'
    if not manifest_path.exists():
        raise ValueError('尚无正式计时 manifest；未生成结果表。')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('phase') != 'timing' or not manifest.get('formal_execution_started'):
        raise ValueError('仅接受正式 timing 运行；诊断记录和正确性检查不能作为耗时证据。')
    planned = {run_key(c): c for c in manifest['cases']}
    if len(planned) != len(manifest['cases']):
        raise ValueError('manifest 中存在重复运行。')
    cases = sorted({(c['N'], c['convection']) for c in planned.values()})
    if len(cases) != 4:
        raise ValueError('本表对应四个规模/对流系数组合。')
    identifiers = {c: chr(65+i) for i,c in enumerate(cases)}
    hashes = {str(manifest_path): digest(manifest_path)}
    observed = {}
    for filename, failure in (('results.jsonl', False), ('failed_cases.jsonl', True)):
        path = directory/filename
        if not path.exists():
            continue
        hashes[str(path)] = digest(path)
        for line in path.read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            key = row['run_key']
            if key not in planned or key in observed:
                raise ValueError('结果中存在未计划或重复的运行。')
            if row.get('phase') != 'timing' or any(row.get(k) != v for k,v in planned[key].items()):
                raise ValueError('结果与计划中的运行不一致。')
            if failure:
                if row.get('status') != 'cuda_out_of_memory':
                    raise ValueError('未知失败类型，需先核对记录。')
                status = '显存不足'
            else:
                if row.get('performance_timing_eligible') is not True:
                    raise ValueError('该记录不能用于正式耗时比较。')
                for field in NUMERIC_FIELDS:
                    value = row.get(field)
                    if value is None or not math.isfinite(float(value)) or float(value) < 0:
                        raise ValueError(f'无效或缺失指标：{key}/{field}')
                if float(row['solve_call_seconds']) <= 0:
                    raise ValueError('完整求解耗时必须为正。')
                reached = float(row['true_relative_residual']) <= float(manifest['settings']['tol'])
                if row.get('residual_success') is not reached:
                    raise ValueError('收敛标记与实际残差不一致。')
                status = '已达标' if reached else '未达标'
            observed[key] = dict(row, display_status=status, returned=not failure, pending=False)
    pending = set(planned)-set(observed)
    if pending and not allow_partial:
        raise ValueError(f'尚有 {len(pending)} 组无终值记录；未导出完整结果表。')
    for key in pending:
        observed[key] = dict(planned[key], run_key=key, status='pending',
                             display_status='未完成', returned=False, pending=True)
    rows = sorted(observed.values(), key=lambda r:(r['N'], r['convection'], METHODS.index(r['method']), r['seed']))
    for row in rows:
        row['configuration'] = identifiers[(row['N'], row['convection'])]
    return {'directory':directory, 'manifest':manifest, 'rows':rows, 'cases':cases,
            'hashes':hashes, 'complete':not pending, 'pending_count':len(pending),
            'returned_count':sum(r['returned'] for r in rows),
            'oom_count':sum(r['status']=='cuda_out_of_memory' for r in rows),
            'converged_count':sum(bool(r.get('residual_success')) for r in rows)}


def csv_records(data):
    converted=[]
    for row in data['rows']:
        returned=row['returned']
        values=(row['run_key'], row['configuration'], row['N'], row['convection'], row['index'],
            LABELS[row['method']], row['seed'] if row['method']=='tt_sdgmres' else '', row['display_status'],
            row['residual_success'] if returned else '', row.get('iterations',''), row.get('cycles',''),
            row.get('true_relative_residual',''), row.get('relative_solution_error',''),
            row.get('solve_call_seconds',''), row['peak_basis_bytes']/MIB if returned else '',
            row['peak_gpu_allocated_bytes']/MIB if returned else '', row.get('peak_basis_bytes',''),
            row.get('peak_gpu_allocated_bytes',''), row['status'])
        converted.append(dict(zip(CSV_FIELDS,values)))
    return converted


def aggregate(data):
    summary=[]
    for i,case in enumerate(data['cases']):
        rows=[r for r in data['rows'] if (r['N'],r['convection'])==case and r['method']=='tt_sdgmres']
        returned=[r for r in rows if r['returned']]
        item={'configuration':chr(65+i), 'N':case[0], 'convection':case[1],
              'planned':len(rows), 'returned':len(returned),
              'converged':sum(bool(r.get('residual_success')) for r in rows),
              'oom':sum(r['status']=='cuda_out_of_memory' for r in rows),
              'pending':sum(r['pending'] for r in rows), 'seeds':[r['seed'] for r in returned]}
        for field in NUMERIC_FIELDS:
            values=[r[field] for r in returned]
            item[field] = None if not values else {'median':statistics.median(values),
                                                  'minimum':min(values), 'maximum':max(values)}
        summary.append(item)
    return summary


def write_csv(path, rows, fields):
    with Path(path).open('w', newline='', encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with Path(path).open(newline='', encoding='utf-8-sig') as stream:
        restored=list(csv.DictReader(stream))
    expected=[{k:str(row[k]) for k in fields} for row in rows]
    if restored != expected:
        raise RuntimeError('CSV 回读校验失败。')


def export_summary_csv(path, rows):
    result=[]
    for row in rows:
        converted={key:row[key] for key in ('configuration','N','convection','planned','returned','converged','oom','pending')}
        converted['returned_seeds']=','.join(map(str,row['seeds']))
        for field in NUMERIC_FIELDS:
            for statistic in ('median','minimum','maximum'):
                converted[field+'_'+statistic]=row[field][statistic] if row[field] else ''
        result.append(converted)
    write_csv(path,result,list(result[0]))


def make_pdf(path, data, summary, font_path=None):
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Spacer, PageBreak

    font=Path(font_path or Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'/'simsun.ttc')
    if not font.exists():
        raise FileNotFoundError('请用 --font 指定支持中文的 TrueType 字体。')
    pdfmetrics.registerFont(TTFont('TableChinese',str(font),subfontIndex=0))
    normal=ParagraphStyle('normal',fontName='TableChinese',fontSize=10,leading=14)
    center=ParagraphStyle('center',parent=normal,alignment=TA_CENTER)
    note=ParagraphStyle('note',parent=normal,fontSize=9.5,leading=14)
    title=ParagraphStyle('title',parent=normal,fontSize=15,leading=20,spaceAfter=10)
    numeric=ParagraphStyle('number',fontName='Times-Roman',fontSize=10,leading=13,alignment=TA_RIGHT)
    method=ParagraphStyle('method',parent=numeric,alignment=TA_LEFT)
    numbercenter=ParagraphStyle('numbercenter',parent=numeric,alignment=TA_CENTER)
    doc=SimpleDocTemplate(str(path),pagesize=A4,leftMargin=42,rightMargin=42,
                         topMargin=39,bottomMargin=39,title='耦合算例：终值、耗时与存储',author='')
    width=A4[0]-84

    def p(text,style=normal):
        return Paragraph(str(text),style)

    def value(x,scientific=False):
        if x is None:
            return '--'
        return f'{x:.3e}' if scientific else f'{x:,.4g}'

    def table(headers,rows,widths,groups=()):
        contents=[[p(h,center) for h in headers]]+rows
        tab=Table(contents,colWidths=widths,repeatRows=1,hAlign='LEFT')
        commands=[('LINEABOVE',(0,0),(-1,0),0.8,colors.black),
            ('LINEBELOW',(0,0),(-1,0),0.5,colors.black),
            ('LINEBELOW',(0,-1),(-1,-1),0.8,colors.black),
            ('VALIGN',(0,0),(-1,-1),'MIDDLE'),
            ('LEFTPADDING',(0,0),(-1,-1),4),('RIGHTPADDING',(0,0),(-1,-1),4),
            ('TOPPADDING',(0,0),(-1,0),5),('BOTTOMPADDING',(0,0),(-1,0),6),
            ('TOPPADDING',(0,1),(-1,-1),3.2),('BOTTOMPADDING',(0,1),(-1,-1),3.2)]
        for start in groups:
            commands += [('LINEABOVE',(0,start),(-1,start),0.25,colors.Color(.65,.65,.65)),
                         ('TOPPADDING',(0,start),(-1,start),5.2)]
        tab.setStyle(TableStyle(commands))
        return tab

    environment=data['manifest']['environment']
    gpu=escape(str(environment.get('gpu',environment.get('device','未记录'))))
    status=f"计划 {len(data['rows'])} 组；返回终值 {data['returned_count']} 组；残差达标 {data['converged_count']} 组；显存不足 {data['oom_count']} 组。"
    if not data['complete']:
        status='未完成批次。'+status+f" 尚有 {data['pending_count']} 组未完成。"
    case_text='；'.join(f"{chr(65+i)}：N = {int(case[0]):,}，对流系数 = {case[1]:g}" for i,case in enumerate(data['cases']))+'。'
    settings=data['manifest']['settings']
    intro=[p(f'实际硬件：{gpu}；双精度。{escape(status)}',note),Spacer(1,5),p(escape(case_text),note),Spacer(1,11)]
    story=[p('表 1　终值精度与迭代次数',title),*intro]
    body=[];group_starts=[];previous=None
    for row in data['rows']:
        if previous is not None and row['configuration']!=previous:
            group_starts.append(len(body)+1)
        previous=row['configuration']
        body.append([p(row['configuration'],numbercenter),p(LABELS[row['method']],method),
            p(row['seed'] if row['method']=='tt_sdgmres' else '--',numbercenter),p(row['display_status'],center),
            p(row.get('iterations','--'),numbercenter),p(value(row.get('true_relative_residual'),True),numeric),
            p(value(row.get('relative_solution_error'),True),numeric)])
    story += [table(['配置','方法','种子','残差状态','累计<br/>Arnoldi 步','真实相对<br/>变换残差','相对解误差'],
                    body,[32,93,34,55,62,117,width-393],group_starts),Spacer(1,12)]
    story += [p('真实相对变换残差 = ||A<super>a</super>(b - Ax)||<sub>2</sub> / ||A<super>a</super>b||<sub>2</sub>；'
                '相对解误差 = ||x - x<sub>D</sub>||<sub>2</sub> / ||x<sub>D</sub>||<sub>2</sub>。',note),Spacer(1,4),
              p(f"a = 2；残差容差 {settings['tol']:.0e}；重启长度 {settings['m']}；最多 {settings['max_cycles']} 个周期。"
                '累计 Arnoldi 步数包含全部重启周期。残差状态仅按真实相对变换残差判定，相对解误差另列。',note),Spacer(1,4),
              p('种子只用于 TT-sDGMRES 的随机草图。未达标结果保留最终迭代值；显存不足时用 -- 表示没有终值记录。',note),PageBreak()]

    story += [p('表 2　完整调用耗时与峰值存储',title),*intro]
    body=[]
    for row in data['rows']:
        body.append([p(row['configuration'],numbercenter),p(LABELS[row['method']],method),
            p(row['seed'] if row['method']=='tt_sdgmres' else '--',numbercenter),p(row['display_status'],center),
            p(value(row.get('solve_call_seconds')),numeric),
            p(value(row['peak_basis_bytes']/MIB if row['returned'] else None),numeric),
            p(value(row['peak_gpu_allocated_bytes']/MIB if row['returned'] else None),numeric)])
    story += [table(['配置','方法','种子','残差状态','完整调用<br/>耗时 / s','Krylov 基峰值<br/>存储 / MiB','GPU 已分配显存<br/>峰值 / MiB'],
                    body,[32,93,34,55,90,100,width-404],group_starts),Spacer(1,12)]
    story += [p('耗时使用 solve_call_seconds：在同步 GPU 后测量完整求解调用，包括输入一致性检查、初始化、重启和真实残差核查；不含算例构造与结果导出。未达标运行的耗时是结束时耗时，不能视为达到容差所需的时间。',note),Spacer(1,5),
              p('Krylov 基峰值存储只统计基向量。GPU 已分配显存峰值还包括输入数据、工作空间及完整向量残差核查所需的数据；它不是求解基的存储量。1 MiB = 2<super>20</super> 字节。',note),PageBreak()]

    story += [p('表 3　TT-sDGMRES 的跨种子摘要',title),*intro,
              p('每组原计划采用种子 0、1、2。下表逐项给出中位数及 [最小值, 最大值]，包含返回终值的未达标运行；显存不足和未完成运行计入状态列，不填造数值。',note),Spacer(1,11)]

    def interval(item,field,scale=1,scientific=False):
        stat=item[field]
        if stat is None:
            return p('--',numbercenter)
        return p(value(stat['median']/scale,scientific)+'<br/>['+value(stat['minimum']/scale,scientific)+', '+value(stat['maximum']/scale,scientific)+']',numeric)

    body=[]
    for row in summary:
        state=f"{row['converged']}/{row['planned']} 达标<br/>{row['oom']} 显存不足<br/>{row['pending']} 未完成"
        body.append([p(row['configuration'],numbercenter),p(state,center),interval(row,'iterations'),
                     interval(row,'true_relative_residual',scientific=True),interval(row,'relative_solution_error',scientific=True)])
    story += [table(['配置','状态计数','累计 Arnoldi 步','真实相对变换残差','相对解误差'],body,
                    [32,80,111,144,width-367]),Spacer(1,18)]
    body=[]
    for row in summary:
        body.append([p(row['configuration'],numbercenter),p(f"{row['returned']}/{row['planned']}",numbercenter),
            interval(row,'solve_call_seconds'),interval(row,'peak_basis_bytes',MIB),interval(row,'peak_gpu_allocated_bytes',MIB)])
    story += [table(['配置','返回数 / 计划数','完整调用耗时 / s','基峰值存储 / MiB','GPU 峰值 / MiB'],body,
                    [32,91,128,130,width-381]),Spacer(1,12),
              p('范围反映这几个随机种子的观测差异，不是置信区间，也不是同一配置的独立计时重复。各指标的中位数分别计算，因此同一行不代表一次实际运行。',note),Spacer(1,5),
              p('三种方法的每条原始终值均保存在前两表和配套 CSV 中。该摘要不预设某种方法在耗时、存储或收敛性上占优。',note)]

    def footer(canvas,document):
        canvas.saveState()
        canvas.setFont('TableChinese',9)
        canvas.drawString(42,22,'耦合对流扩散算例 | 正式计时结果')
        canvas.setFont('Times-Roman',9)
        canvas.drawRightString(A4[0]-42,22,str(document.page))
        canvas.restoreState()
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    return str(font)


def render_and_check(pdf, destination):
    """Render every page and verify text; human visual inspection is still needed."""
    import fitz
    import pdfplumber
    pdftoppm=shutil.which('pdftoppm')
    if not pdftoppm:
        raise RuntimeError('pdftoppm 不可用；请安装 Poppler 后运行 --render。')
    destination=Path(destination)
    destination.mkdir(parents=True,exist_ok=True)
    prefix=destination/'coupled_terminal_results'
    subprocess.run([pdftoppm,'-r','140','-png',str(pdf),str(prefix)],check=True,capture_output=True)
    with pdfplumber.open(pdf) as document:
        texts=[page.extract_text() or '' for page in document.pages]
    for phrase in ('终值精度与迭代次数','完整调用耗时与峰值存储','跨种子摘要'):
        if not any(phrase in text for text in texts):
            raise RuntimeError(f'PDF 文字提取缺少标题：{phrase}')
    with fitz.open(pdf) as document:
        spans=[s for page in document for block in page.get_text('dict')['blocks'] if block.get('type')==0
               for line in block['lines'] for s in line['spans'] if s['text'].strip()]
        floor=min(s['size'] for s in spans)
        if floor < 6:
            raise RuntimeError('PDF 中出现过小文字。')
        previews=list(destination.glob('coupled_terminal_results-*.png'))
        if len(previews)!=len(document):
            raise RuntimeError('PDF 页面渲染数不一致。')
        # Cross-render CJK with an independent engine to detect font-display problems.
        document[0].get_pixmap(matrix=fitz.Matrix(1.3,1.3)).save(destination/'coupled_terminal_results-cjk-check.png')
        return {'pages':len(document),'minimum_glyph_pt':floor,'rendered_pages':[str(p) for p in previews],
                'text_checks':'pass','visual_inspection':'pending; inspect every rendered page before delivery'}


def export(directory,allow_partial=False,font_path=None,render=False):
    data=load_records(directory,allow_partial)
    output=Path(directory)
    rows=csv_records(data)
    summary=aggregate(data)
    pdf=output/'coupled_terminal_results.pdf'
    write_csv(output/'coupled_terminal_results.csv',rows,CSV_FIELDS)
    export_summary_csv(output/'coupled_tt_sdgmres_summary.csv',summary)
    font=make_pdf(pdf,data,summary,font_path)
    for path,original in data['hashes'].items():
        if digest(path)!=original:
            raise RuntimeError('结果源文件在导出期间发生变化。')
    metadata={'source_hashes':data['hashes'],'source_unchanged':True,
        'environment':data['manifest']['environment'],'planned_runs':len(data['rows']),
        'returned_runs':data['returned_count'],'converged_runs':data['converged_count'],
        'oom_runs':data['oom_count'],'pending_runs':data['pending_count'],
        'all_planned_attempts_accounted_for':data['complete'], 'csv_round_trip_verified':True,
        'pdf_font':font,'pdf_numeric_precision':'four significant digits',
        'csv_numeric_precision':'unrounded JSON numeric values; raw byte counts included',
        'timing_metric':'solve_call_seconds; complete synchronized solve call',
        'storage_metrics':'basis-only bytes and total allocated GPU bytes are separate',
        'summary':summary,'aggregation':'returned runs only, including nonconverged; median and observed min/max, not confidence intervals',
        'visual_inspection':'pending'}
    if render:
        metadata['render_check']=render_and_check(pdf,output/'table_preview')
    write_json(output/'coupled_terminal_results.metadata.json',metadata)
    print(json.dumps({k:metadata[k] for k in ('planned_runs','returned_runs','converged_runs','oom_runs','pending_runs')},ensure_ascii=False))
    return metadata


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir',type=Path,default=HERE/'results_coupled_timing_cuda')
    parser.add_argument('--font',type=Path)
    parser.add_argument('--allow-partial',action='store_true')
    parser.add_argument('--render',action='store_true')
    args=parser.parse_args()
    export(args.input_dir,args.allow_partial,args.font,args.render)
