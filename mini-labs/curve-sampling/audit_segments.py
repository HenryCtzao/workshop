"""Read a numeric MATLAB control_points literal locally. Never execute the source."""
from argparse import ArgumentParser
from math import dist
from pathlib import Path
import json
import re
from statistics import median

from curves import cubic,uniform,measure,value
from partition import minimize


def read_matrix(source):
    if len(source)>1024*1024:
        raise ValueError('Unexpected source size')
    if re.search(r'(?m)^\s*%[{}]',source):
        raise ValueError('Block comments unsupported')
    text=re.sub(r'%[^\r\n]*','',source)
    candidates=re.findall(r'(?ms)^[ \t]*control_points\s*=\s*\[([^\[\]]*)\]\s*;',text)
    if len(candidates)!=1:
        raise ValueError('Expected one control_points matrix')
    tokens=candidates[0].strip().rstrip(';').split(';')
    out=[]
    for row in tokens:
        parts=re.split(r'[\s,]+',row.strip())
        if len(parts)!=8 or not all(re.fullmatch(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?',s) for s in parts):
            raise ValueError('Expected exactly eight numeric coordinates')
        vals=list(map(float,parts))
        out.append(cubic(list(zip(vals[::2],vals[1::2]))))
    if len(out)>1000:
        raise ValueError('Too many rows')
    return out


def horner(p,t):
    def axis(a,b,c,d):
        first=3*(b-a)
        second=3*(c-b)-first
        return a+t*(first+t*(second+t*(d-a-first-second)))
    return tuple(axis(*col) for col in zip(*p))


def audit(curves):
    unit='original coordinate unit'
    errors=[dist(horner(c,i/50),value(c,i/50)) for c in curves for i in range(51)]
    whole={}
    for label,algorithm in [('uniform',uniform),('grid',minimize)]:
        reports=[measure(c,algorithm(c),64) for c in curves]
        whole[label]=dict(max_error=max(r['worst'] for r in reports),
                          max_bound=max(r['bound'] for r in reports),
                          median_error=median(r['worst'] for r in reports))
    gaps=[dist(a[-1],b[0]) for a,b in zip(curves,curves[1:])]
    return dict(n=len(curves),unit=unit,position_gaps=sum(v>1e-8 for v in gaps),
                implied_straight_join_length=sum(gaps),longest_join=max(gaps,default=0.),
                coincident_endpoints=sum(c[0]==c[-1] for c in curves),
                horner_max_difference=max(errors),**whole)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    args=p.parse_args()
    print(json.dumps(audit(read_matrix(args.source.read_text(encoding='utf-8-sig'))),indent=2,allow_nan=False))
