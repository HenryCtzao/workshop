"""Make a reproducible, fully synthetic set of station messages and a local report."""
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from random import Random
import argparse
import json
from ledger import analyze, baseline, connect, ingest, snapshot, history

START=datetime.fromisoformat('2026-05-04T08:00:00+08:00')
BOUNDARY=(START+timedelta(hours=12*10)).strftime('%Y-%m-%d %H:%M')


def simulate(seed=717):
    rng=Random(seed)
    records=[]
    cases={}
    for j in range(20):
        shift=START+timedelta(hours=j*12)
        n=rng.choice([156,172,184,200,216])
        lot=f'L{j+1:02}'
        for k in range(n):
            uid=f'U{k+1:04}'
            t=shift+timedelta(seconds=150*k)
            faulty=rng.random() < (.21 if j==16 else .038)
            detected=rng.random() < (.9 if faulty else (.22 if j==12 else .036))
            score=round((1 if detected else -1)*rng.uniform(.02,3.5),5)
            event=dict(station='AOI-01',lot=lot,unit=uid,attempt=1)
            key=f'{lot}.{uid}'
            scan=dict(event,id=key+'.1',kind='scan',at=t.isoformat(),model='sim-v1',score=score,cutoff=0.)
            records.append(scan)
            if rng.random()<.05:
                records.append(scan.copy())
            # A delay in the last two shifts leaves a selected subset reviewed.
            if j>=18 and not detected and rng.random()>.2:
                continue
            change=rng.random()<.008
            check=dict(event,id=key+'.1.R1',kind='review',at=(t+timedelta(minutes=2)).isoformat(),
                       revision=1,defect=not faulty if change else faulty)
            records.append(check)
            if change:
                records.append(dict(check,id=key+'.1.R2',at=(t+timedelta(minutes=7)).isoformat(),
                                    revision=2,defect=faulty))
                cases.setdefault('corrected',[event['station'],lot,uid])
            if detected and rng.random()<.45:
                outcome=faulty and rng.random()<.38
                records.append(dict(scan,id=key+'.2',at=(t+timedelta(minutes=9)).isoformat(),
                                    attempt=2,score=1. if outcome else -1.))
                records.append(dict(check,id=key+'.2.R1',at=(t+timedelta(minutes=10)).isoformat(),
                                    attempt=2,defect=outcome))
                cases.setdefault('retest',[event['station'],lot,uid])
    rng.shuffle(records)
    return records,cases


def run(folder,html=True):
    folder.mkdir(exist_ok=True,parents=True)
    messages,cases=simulate()
    # Refuse to mix other sources into the demo DB.
    db_path=folder/'demo.sqlite3'
    if db_path.exists():
        raise FileExistsError('Choose a fresh output directory for the demo')
    with closing(connect(db_path)) as conn:
        accepted=ingest(conn,messages)
        replay=ingest(conn,messages)
        snap=snapshot(conn)
        ref=baseline(snap['shifts'],BOUNDARY)
        report=analyze(snap,ref)
        examples={name:history(conn,*key) for name,key in cases.items()}
    with (folder/'reference.json').open('x',encoding='utf8') as f:
        json.dump(ref,f,indent=2)
    if html:
        from dashboard import render
        render(report,folder/'quality.html','模拟工位 · 全部事件均由程序生成',examples)
    summary=dict(messages=len(messages),accepted=accepted,replay=replay,
                 first_scans=sum(r['n'] for r in report['shifts']),states=report['states'],
                 alerts=[r for r in report['shifts'] if r['signal'] in ('high','low')],
                 reviewed=sum(r['reviewed'] for r in report['shifts']),
                 reference=ref,case_keys=cases)
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path,nargs='?',default=Path('local'))
    p.add_argument('--no-viewer',action='store_true')
    args=p.parse_args()
    print(json.dumps(run(args.folder,not args.no_viewer),indent=2,allow_nan=False))
