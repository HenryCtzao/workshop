"""Local curve-to-chord bounds and arc-length brackets for planar cubic Beziers."""
from dataclasses import dataclass
from heapq import heappush, heappop
from math import dist, fsum, hypot, isfinite

LIMIT=16384


def cubic(points):
    if len(points)!=4 or any(len(p)!=2 for p in points):
        raise ValueError('Four control points in the plane required')
    control=tuple(tuple(float(v) for v in p) for p in points)
    if not all(isfinite(v) and abs(v)<=1e9 for p in control for v in p):
        raise ValueError('Non-finite or unsupported coordinate')
    return control


def mix(p,q,t):
    return (p[0]*(1-t)+q[0]*t,p[1]*(1-t)+q[1]*t)


def split(p,t=.5):
    if not 0<=t<=1:
        raise ValueError('Invalid split parameter')
    a,b,c=(mix(p[i],p[i+1],t) for i in range(3))
    d,e=mix(a,b,t),mix(b,c,t)
    f=mix(d,e,t)
    return (p[0],a,d,f),(f,e,c,p[3])


def value(c,t):
    """Direct Bernstein evaluation independent of the subdivision routine."""
    if not 0<=t<=1:
        raise ValueError('Invalid parameter')
    a,b,d,e=c
    s=1-t
    u,v,w,z=s*s*s,3*s*s*t,3*s*t*t,t*t*t
    return (u*a[0]+v*b[0]+w*d[0]+z*e[0],u*a[1]+v*b[1]+w*d[1]+z*e[1])


def distance(p,a,b):
    """Projection to the *segment*, including coincident endpoints."""
    x,y=p[0]-a[0],p[1]-a[1]
    dx,dy=b[0]-a[0],b[1]-a[1]
    norm=dx*dx+dy*dy
    if norm==0:
        return hypot(x,y)
    t=max(0.,min(1.,(x*dx+y*dy)/norm))
    return hypot(x-t*dx,y-t*dy)


@dataclass(frozen=True)
class Leaf:
    lo:float
    hi:float
    control:tuple
    bound:float
    chord:float
    gap:float

    def halves(self):
        mid=(self.lo+self.hi)/2
        if not self.lo<mid<self.hi:
            raise ArithmeticError('No representable split')
        p,q=split(self.control)
        return leaf(self.lo,mid,p),leaf(mid,self.hi,q)


def leaf(lo,hi,c):
    a,b,d,e=c
    bound=.75*max(distance(b,a,e),distance(d,a,e))
    chord=dist(a,e)
    gap=max(0.,fsum([dist(a,b),dist(b,d),dist(d,e),-chord]))
    return Leaf(lo,hi,c,bound,chord,gap)


def count_ok(n):
    if type(n)!=int or not 1<=n<=LIMIT:
        raise ValueError('Invalid number of segments')


def uniform(points,count=50):
    count_ok(count)
    rest=cubic(points)
    out=[]
    for i in range(count-1):
        head,rest=split(rest,1/(count-i))
        out.append(leaf(i/count,(i+1)/count,head))
    return out+[leaf((count-1)/count,1.,rest)]


def refine(parts,by_gap=False,tolerance=None,count=None,cap=LIMIT):
    """Start with a valid partition. Only the public constructors below create inputs."""
    pending=[]
    def push(p):
        heappush(pending,(-(p.gap if by_gap else p.bound),p.lo,p))
    for p in parts:
        push(p)
    total=fsum(p.gap for p in parts)
    while True:
        if count is not None:
            if len(pending)>=count:
                break
        elif by_gap:
            if total<=tolerance:
                total=fsum(p.gap for _,_,p in pending)
                if total<=tolerance:
                    break
        elif -pending[0][0]<=tolerance:
            break
        if len(pending)>=cap:
            raise ArithmeticError('Segment budget exhausted')
        _,_,old=heappop(pending)
        left,right=old.halves()
        total=fsum([total,-old.gap,left.gap,right.gap])
        push(left)
        push(right)
    return sorted((p for _,_,p in pending),key=lambda p:p.lo)


def budget(points,count=50):
    count_ok(count)
    return refine([leaf(0.,1.,cubic(points))],count=count)


def adaptive(points,limit=.05,length_width=None,cap=LIMIT):
    count_ok(cap)
    for t in [limit]+([] if length_width is None else [length_width]):
        if not isfinite(t) or t<=0:
            raise ValueError('Positive finite tolerances required')
    parts=refine([leaf(0.,1.,cubic(points))],tolerance=limit,cap=cap)
    if length_width is not None:
        parts=refine(parts,True,tolerance=length_width,cap=cap)
        if max(p.bound for p in parts)>limit:
            parts=refine(parts,tolerance=limit,cap=cap)
        if fsum(p.gap for p in parts)>length_width:
            raise ArithmeticError('Length bound lost')
    return parts


def measure(control,parts,steps=32,details=False):
    count_ok(steps)
    c=cubic(control)
    if not parts or parts[0].lo!=0 or parts[-1].hi!=1:
        raise ValueError('Incomplete interval')
    last=0
    ends=[parts[0].control[0]]
    errors=[]
    for p in parts:
        if p.lo!=last or p.lo>=p.hi or p.control[0]!=ends[-1]:
            raise ValueError('Broken partition')
        a,b=p.control[0],p.control[3]
        worst=max(distance(value(c,p.lo+(p.hi-p.lo)*i/steps),a,b) for i in range(steps+1))
        if worst>p.bound+1e-8:
            raise ArithmeticError('Bound failed at a sampled point')
        errors.append(worst)
        ends.append(b)
        last=p.hi
    lower=fsum(p.chord for p in parts)
    gap=fsum(p.gap for p in parts)
    record=dict(n=len(parts),worst=max(errors),bound=max(p.bound for p in parts),
                lower=lower,upper=lower+gap,gap=gap)
    if details:
        record.update(points=ends,errors=errors,starts=[p.lo for p in parts])
    return record
