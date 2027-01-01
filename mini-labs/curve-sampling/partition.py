"""Offline minimax partition on a finite grid, exactly k line segments."""
from math import inf,isfinite
from curves import cubic,leaf,value,distance,uniform


def geometry(c,t):
    # Endpoint and tangent / 3 define the restricted cubic exactly.
    s=1-t
    a,b,d,e=c
    tangent=tuple(s*s*(b[k]-a[k])+2*s*t*(d[k]-b[k])+t*t*(e[k]-d[k]) for k in (0,1))
    return value(c,t),tangent


def restricted(left,right,h):
    x,u=left
    y,v=right
    return (x,(x[0]+h*u[0],x[1]+h*u[1]),(y[0]-h*v[0],y[1]-h*v[1]),y)


def solve(costs,n,count):
    """Acyclic bottleneck paths. costs[j] has (predecessor, bound) pairs in order."""
    best=[inf]*(n+1)
    total=[inf]*(n+1)
    best[0]=total[0]=0.
    previous=[]
    for step in range(1,count+1):
        new=[inf]*(n+1)
        new_sum=[inf]*(n+1)
        back=[-1]*(n+1)
        for j in range(step,n-(count-step)+1):
            for i,d in costs[j]:
                if best[i]==inf:
                    continue
                cand=max(best[i],d)
                if cand<new[j] or (cand==new[j] and total[i]+d*d<new_sum[j]):
                    new[j]=cand
                    new_sum[j]=total[i]+d*d
                    back[j]=i
        previous.append(back)
        best,total=new,new_sum
    if not isfinite(best[n]):
        raise ArithmeticError('No feasible grid partition')
    chain=[n]
    for back in reversed(previous):
        chain.append(back[chain[-1]])
    chain.reverse()
    if chain[0]!=0 or any(x>=y for x,y in zip(chain,chain[1:])):
        raise ArithmeticError('Invalid optimal path')
    return chain,best[n]


def minimize(points,count=50,n=200):
    # Require a nested uniform baseline to justify pruning.
    if type(count)!=int or type(n)!=int or not 1<=count<=n<=512 or n%count:
        raise ValueError('Use 1 <= count <= n <= 512 and n divisible by count')
    c=cubic(points)
    baseline=max(s.bound for s in uniform(c,count))
    knots=[geometry(c,i/n) for i in range(n+1)]
    costs=[[] for _ in knots]
    for j in range(1,n+1):
        for i in range(max(0,j-(n-count+1)),j):
            a,b,d,e=restricted(knots[i],knots[j],(j-i)/n)
            score=.75*max(distance(b,a,e),distance(d,a,e))
            if score<=baseline+1e-10 or (i%(n//count)==0 and j-i==n//count):
                costs[j].append((i,score))
    chain,optimum=solve(costs,n,count)
    leaves=[leaf(i/n,j/n,restricted(knots[i],knots[j],(j-i)/n))
            for i,j in zip(chain,chain[1:])]
    if len(leaves)!=count or abs(max(p.bound for p in leaves)-optimum)>1e-9 or optimum>baseline+1e-8:
        raise ArithmeticError('Invalid certificate')
    return leaves
