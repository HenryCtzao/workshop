"""SQLite station ledger. Python 3.11+, SQLite 3.37+. All input events are local."""
import argparse
from contextlib import closing
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import sqlite3

ROOT = Path(__file__).resolve().parent
COLUMNS = 'event_id station lot unit attempt kind revision at_utc model score cutoff defect'.split()
COMMON = {'id','station','lot','unit','attempt','kind','at'}
FIELDS = {'scan':COMMON|{'model','score','cutoff'},'review':COMMON|{'revision','defect'}}
IDENT = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.:-]{0,79}')
KEY = ('station','model','cutoff')


def connect(path):
    conn = sqlite3.connect(path,timeout=10,isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.executescript((ROOT/'schema.sql').read_text(encoding='utf-8'))
    return conn


def stamp(value):
    dt = datetime.fromisoformat(value)
    if dt.utcoffset() is None:
        raise ValueError('Timestamp must include UTC offset')
    return dt.astimezone(timezone.utc).isoformat(timespec='microseconds')


def normalize(obj):
    if not isinstance(obj,dict) or not isinstance(obj.get('kind'),str):
        raise ValueError('Expected an event object')
    kind = obj['kind']
    if kind not in FIELDS or set(obj)!=FIELDS[kind]:
        raise ValueError('Missing or unexpected event fields')
    for key in ['id','station','lot','unit']+(['model'] if kind=='scan' else []):
        if not isinstance(obj[key],str) or not IDENT.fullmatch(obj[key]):
            raise ValueError('Invalid identifier: '+key)
    for key in ['attempt']+(['revision'] if kind=='review' else []):
        if type(obj[key]) is not int or not 1<=obj[key]<=10000:
            raise ValueError('Invalid positive integer: '+key)
    if not isinstance(obj['at'],str):
        raise ValueError('Expected ISO timestamp')
    at = stamp(obj['at'])
    if kind=='scan':
        for k in ['score','cutoff']:
            if type(obj[k]) not in (float,int) or abs(obj[k])>1e8 or not math.isfinite(obj[k]):
                raise ValueError('Expected finite score or cutoff')
    elif type(obj['defect']) is not bool:
        raise ValueError('Expected boolean judgement')
    return (obj['id'],obj['station'],obj['lot'],obj['unit'],obj['attempt'],kind,
            obj.get('revision',0),at,obj.get('model'),obj.get('score'),obj.get('cutoff'),
            obj.get('defect'))


def ingest(conn, events):
    """A retry is harmless. Reuse of an ID for different content fails the whole batch."""
    inserted = retries = 0
    conn.execute('BEGIN IMMEDIATE')
    try:
        for i,event in enumerate(events,1):
            try:
                row = normalize(event)
                old = conn.execute('SELECT * FROM events WHERE event_id=?',(row[0],)).fetchone()
                if old is None:
                    conn.execute('INSERT INTO events VALUES (?,?,?,?,?,?,?,?,?,?,?,?)',row)
                    inserted += 1
                elif tuple(old)==row:
                    retries += 1
                else:
                    raise ValueError('Event ID reused with different payload')
            except (sqlite3.IntegrityError,ValueError,OverflowError) as err:
                raise ValueError(f'Event {i}: {err}') from err
        conn.execute('COMMIT')
    except BaseException:
        conn.execute('ROLLBACK')
        raise
    return dict(inserted=inserted,retries=retries)


def rows(conn,sql,args=()):
    return [dict(r) for r in conn.execute(sql,args)]


def history(conn, station, lot, unit):
    return rows(conn,'SELECT * FROM events WHERE (station,lot,unit)=(?,?,?) ORDER BY at_utc,attempt,revision',
                (station,lot,unit))


def snapshot(conn):
    conn.execute('BEGIN')
    try:
        counts = rows(conn,'SELECT state,count(*) AS n FROM current_units GROUP BY state')
        orphan = conn.execute("""
            SELECT count(*) FROM events r WHERE r.kind='review' AND NOT EXISTS (
              SELECT 1 FROM events s WHERE s.kind='scan'
              AND (s.station,s.lot,s.unit,s.attempt)=(r.station,r.lot,r.unit,r.attempt))""").fetchone()[0]
        shifts = rows(conn,'SELECT * FROM shifts ORDER BY station,model,cutoff,shift')
        return dict(states={r['state']:r['n'] for r in counts},orphan_revisions=orphan,shifts=shifts)
    finally:
        conn.execute('ROLLBACK')


def group(r):
    return tuple(r[k] for k in KEY)


def baseline(shifts, before):
    """Fit an immutable reference from shifts beginning strictly before the boundary."""
    if datetime.strptime(before,'%Y-%m-%d %H:%M').strftime('%Y-%m-%d %H:%M')!=before:
        raise ValueError('Invalid shift label')
    if before[-5:] not in ('08:00','20:00'):
        raise ValueError('Use a station shift boundary')
    result = {}
    for r in shifts:
        if r['shift']>=before:
            continue
        p = result.setdefault(group(r),dict(zip(KEY,group(r)))|dict(n=0,alerts=0,shifts=0))
        p['n']+=r['n']
        p['alerts']+=r['alerts']
        p['shifts']+=1
    if not result:
        raise ValueError('No baseline observations before boundary')
    return dict(before=before,values=list(result.values()))


def limits(ref,n):
    if not n or not ref or not 0 < ref['alerts'] < ref['n']:
        return None
    p = ref['alerts']/ref['n']
    if min(n*p,n*(1-p))<5:
        return None  # project convention to suppress a poor normal approximation
    distance = 3*math.sqrt(p*(1-p)/n)
    return dict(center=p,lower=max(0,p-distance),upper=min(1,p+distance))


def analyze(report, ref=None):
    lookup = {group(p):p for p in ref['values']} if ref else {}
    for r in report['shifts']:
        r['rate'] = r['alerts']/r['n']
        r['coverage'] = r['reviewed']/r['n']
        r['confirmed_rate'] = r['confirmed']/r['reviewed'] if r['reviewed'] else None
        r['limits'] = limits(lookup.get(group(r)),r['n'])
        if not r['limits']:
            r['signal']='unavailable'
        elif r['shift']<ref['before']:
            r['signal']='reference'
        elif r['rate']>r['limits']['upper']:
            r['signal']='high'
        elif r['rate']<r['limits']['lower']:
            r['signal']='low'
        else:
            r['signal']='inside'
    return report


def read_events(path):
    with path.open(encoding='utf-8-sig') as f:
        for i,line in enumerate(f,1):
            if not line.strip(): continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as err:
                raise ValueError(f'Malformed JSON on line {i}') from err


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('db',type=Path)
    ops=p.add_subparsers(dest='op',required=True)
    ops.add_parser('ingest').add_argument('input',type=Path)
    tr=ops.add_parser('history')
    for k in ('station','lot','unit'):
        tr.add_argument(k)
    fit=ops.add_parser('freeze')
    fit.add_argument('before')
    fit.add_argument('output',type=Path)
    show=ops.add_parser('report')
    show.add_argument('--baseline',type=Path)
    show.add_argument('--html',type=Path)
    args=p.parse_args()
    with closing(connect(args.db)) as db:
        if args.op=='ingest':
            result=ingest(db,read_events(args.input))
        elif args.op=='history':
            result=history(db,args.station,args.lot,args.unit)
        elif args.op=='freeze':
            result=baseline(snapshot(db)['shifts'],args.before)
            with args.output.open('x',encoding='utf8') as f:
                json.dump(result,f,indent=2)
        else:
            ref=json.loads(args.baseline.read_text(encoding='utf8')) if args.baseline else None
            result=analyze(snapshot(db),ref)
            if args.html:
                from dashboard import render
                render(result,args.html,'用户导入的本地记录')
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
