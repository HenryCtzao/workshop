"""Offline adapter from the sibling native vision lab into the SQLite station ledger."""
import argparse
from contextlib import closing
from datetime import datetime,timedelta
from hashlib import sha256
import json
from pathlib import Path
import sys

from dashboard import render
from ledger import analyze, connect, ingest, snapshot, history


def make_events(results, labels, cutoff, model):
    """Station, serial, four shifts and review times are synthetic replay metadata."""
    if len(labels)!=len(results) or not results:
        raise ValueError('Need one result and label per frame')
    start=datetime.fromisoformat('2026-05-04T08:00:00+08:00')
    for i,(record,truth) in enumerate(zip(results,labels)):
        score=float(record['score'])
        if record['index']!=i or (score>=cutoff)!=record['alarm']:
            raise ValueError('Native output and model metadata disagree')
        slot=i*4//len(labels)
        t=start+timedelta(hours=12*slot,seconds=30*i)
        common=dict(station='REPLAY',lot=f'V{slot+1}',unit=f'{i:04}',attempt=1)
        yield dict(common,id=f'S{i}',at=t.isoformat(),kind='scan',model=model,score=score,cutoff=cutoff)
        yield dict(common,id=f'R{i}',at=(t+timedelta(seconds=10)).isoformat(),kind='review',
                   revision=1,defect=bool(truth))


def run(cache,dest):
    # The primary demo uses only the standard library. This adapter shares the
    # sibling lab's pinned environment and never reads a test-set prediction.
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'line-inspection'))
    from data import read_grid,partitions
    import native
    model=cache/'deploy'/'ksdd2-0-contrast-17.onnx'
    cfg=json.loads(model.with_suffix('.json').read_text(encoding='utf8'))
    if sha256(model.read_bytes()).hexdigest()!=cfg['onnx_sha256'] or cfg['dataset']!='ksdd2':
        raise ValueError('Model fingerprint mismatch')
    data=read_grid(cache,'ksdd2')
    ix=partitions(data,'ksdd2')[1]
    labels=data['y'][ix].any((1,2)).tolist()
    frames=data['x'][ix].copy()
    del data
    cutoff=cfg['cutoff']
    records=native.execute(native.command(cache,model,cutoff),frames)
    events=list(make_events(records,labels,cutoff,'K2-'+cfg['onnx_sha256'][:12]))
    dest.mkdir(parents=True,exist_ok=True)
    file=dest/'replay.sqlite3'
    if file.exists() or (dest/'replay.html').exists():
        raise FileExistsError('Use a fresh output directory')
    with closing(connect(file)) as db:
        first=ingest(db,reversed(events))
        again=ingest(db,events)
        report=analyze(snapshot(db))
        totals={k:sum(s[k] for s in report['shifts']) for k in ['n','reviewed','tp','fn','fp','tn']}
        native_counts={k:0 for k in ['tp','fn','fp','tn']}
        for row,truth in zip(records,labels):
            native_counts[('tp' if row['alarm'] else 'fn') if truth else ('fp' if row['alarm'] else 'tn')]+=1
        if (totals['n']!=len(labels) or totals['reviewed']!=len(labels)
            or any(totals[k]!=v for k,v in native_counts.items())
            or again['inserted'] or report['orphan_revisions']):
            raise AssertionError('Station counts do not match native decisions')
        example=history(db,'REPLAY','V1','0000')
    render(report,dest/'replay.html',
           'KSDD2 验证集 · C++ 实测分数 · 原标注模拟复核 · 工位、时间和编号均为模拟',
           {'replay':example})
    print(json.dumps(dict(totals=totals,first=first,retry=again,
                          review_flags=sum(r['review'] for r in records)),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache',type=Path)
    p.add_argument('--out',type=Path,default=Path('local'))
    args=p.parse_args()
    run(args.cache,args.out)
