"""Independent replay, bounded joint-state oracle, and paired warehouse benchmark."""
from argparse import ArgumentParser
from collections import Counter
from itertools import permutations,product
from pathlib import Path
from random import Random
from statistics import mean,median
import json
import subprocess

METHODS=('solo','fixed','cbs','hybrid')


def case(name,grid,pairs,horizon=20,budget=512):
    return dict(name=name,rows=grid,pairs=pairs,horizon=horizon,budget=budget)


def encode(c):
    grid=c['rows']
    header=f"{len(grid[0])} {len(grid)} {len(c['pairs'])} {c['horizon']} {c['budget']}"
    return '\n'.join([header,*grid,*[f'{a} {b}' for a,b in c['pairs']]])+'\n'


def solve(program,cases):
    p=subprocess.run([str(program.resolve())],text=True,input=''.join(map(encode,cases)),
                     capture_output=True,timeout=240)
    if p.returncode:raise ValueError(p.stderr)
    out=[json.loads(s) for s in p.stdout.splitlines()]
    if len(out)!=len(cases):raise ValueError('Missing planner results')
    return out


def graph(grid):
    w=len(grid[0])
    free={i for i,c in enumerate(''.join(grid)) if c=='.'}
    return {a:tuple(b for b in free if abs(a//w-b//w)+abs(a%w-b%w)<=1) for a in free}


def issues(paths):
    """Count each pair once per tick. Pad shorter routes by waiting at the last cell."""
    result=[]
    prev=None
    for t in range(max(map(len,paths),default=0)):
        now=[p[min(len(p)-1,t)] for p in paths]
        for i,a in enumerate(now):
            for j in range(i):
                if now[j]==a:
                    result.append(dict(t=t,kind='vertex',agents=[j,i],cells=[a]))
                elif prev and now[j]==prev[i] and prev[j]==a:
                    result.append(dict(t=t,kind='swap',agents=[j,i],cells=[a,now[j]]))
        prev=now
    return result


def verify(c,r):
    g=graph(c['rows'])
    for name in METHODS:
        q=r[name]
        status=q['status']
        paths=q['paths']
        if not paths:
            if q['cost']!=-1 or status not in ('budget','no_plan_in_horizon','blocked_order'):
                raise ValueError('Invalid failure')
            continue
        if len(paths)!=len(c['pairs']) or sum(len(p)-1 for p in paths)!=q['cost']:
            raise ValueError('Agent count or cost')
        for p,(a,b) in zip(paths,c['pairs']):
            if not p or len(p)>c['horizon']+1 or (p[0],p[-1])!=(a,b):
                raise ValueError('Arrival outside the contract')
            if any(x not in g or y not in g[x] for x,y in zip(p,p[1:])):
                raise ValueError('Jump through a wall or off the board')
        hit=issues(paths)
        if hit and name!='solo':raise ValueError('Unsafe plan')
        if status!=('conflict' if hit else 'ok'):raise ValueError('Wrong status')
        q.update(issues=hit,finish=max(map(len,paths))-1)
    if r['cbs']['status']=='ok' and r['fixed']['status']=='ok' and r['cbs']['cost']>r['fixed']['cost']:
        raise ValueError('CBS worse than a feasible solution')
    if r['cbs']['status']!='budget' and r['hybrid']!=r['cbs']:
        raise ValueError('Unexpected fallback')
    if r['hybrid']['orders']>2*len(c['pairs']):raise ValueError('Unbounded fallback')
    if r['fixed']['status']=='ok' and r['hybrid']['status']!='ok':
        raise ValueError('Dropped a known feasible order')
    return r


def oracle(c):
    """Two-agent exhaustive DP. No decomposition, A*, reservations, or search tree."""
    (a,x),(b,y)=c['pairs']
    g=graph(c['rows'])
    # An agent can park permanently when it is on its goal. Until then every tick costs 1.
    def choices(p,goal,parked):
        if not parked:
            for v in g[p]:yield v,False
        if p==goal:yield p,True
    states={(a,b,False,False):0}
    for _ in range(c['horizon']):
        nxt={}
        for (u,v,halt_u,halt_v),cost in states.items():
            for (u1,hu),(v1,hv) in product(choices(u,x,halt_u),choices(v,y,halt_v)):
                if u1==v1 or (u1==v and v1==u):continue
                key=u1,v1,hu,hv
                step=cost+int(not hu)+int(not hv)
                if key not in nxt or step<nxt[key]:nxt[key]=step
        states=nxt
    return min((v for (u,w,_,_),v in states.items() if u==x and w==y),default=-1)


def exhaustive(program):
    summary=[]
    for board,horizon in [(['...','...'],7),(['...','#.#'],7),(['...'],5)]:
        endpoints=list(permutations(graph(board),2))
        cases=[case('oracle',board,list(zip(a,b)),horizon,4096) for a,b in product(endpoints,repeat=2)]
        got=solve(program,cases)
        feasible=0
        for c,r in zip(cases,got):
            result=verify(c,r)['cbs']
            optimum=oracle(c)
            if result['status']=='budget' or result['cost']!=optimum:
                raise ValueError(f'Inconsistent oracle: {c}, {result}, {optimum}')
            feasible+=int(optimum>=0)
        summary.append(dict(board=board,horizon=horizon,cases=len(cases),feasible=feasible))
    return summary


def trials(seed=20270101,count=200):
    rng=Random(seed)
    grid=['...........','..#..#..#..','..#..#..#..','..#..#..#..','...........',
          '..#..#..#..','..#..#..#..','..#..#..#..','...........']
    cells=sorted(graph(grid))
    return [case(f'仓库 {i+1:03}',grid,list(zip(rng.sample(cells,4),rng.sample(cells,4))),32,512)
            for i in range(count)]


def choke(seed=20270102,count=100):
    # Extra stress suite after the four-cart experiment. One connecting door.
    grid=['....#....','....#....','.........','....#....','....#....']
    rng=Random(seed)
    cells=sorted(graph(grid))
    return [case(f'窄门 {i+1:03}',grid,list(zip(rng.sample(cells,6),rng.sample(cells,6))),24,256)
            for i in range(count)]


def illustrations():
    return [case('窄巷会车',['#####','#...#','##.##','#####'],[(6,8),(8,6)],9),
            case('十字路口',['##.##','##.##','.....','##.##','##.##'],[(10,14),(2,22)],10),
            case('对向换位',['....','....'],[(1,2),(2,1)],8),
            case('终点占道',['.....','.#.#.','.....'],[(7,2),(0,4)],10),
            case('无避让区',['...'],[(0,2),(2,0)],5),
            case('预算用尽',['...','#.#'],[(0,2),(2,0)],9,1)]


def comparison(results):
    matched=[r for r in results if all(r[m]['status']=='ok' for m in ('cbs','fixed'))]
    stats={}
    for m in METHODS:
        valid=[r[m] for r in results if r[m]['status']=='ok']
        stats[m]=dict(counts=dict(Counter(r[m]['status'] for r in results)),
                      solved_mean_cost=mean(r['cost'] for r in valid) if valid else None)
    saved=[r['fixed']['cost']-r['cbs']['cost'] for r in matched]
    recovered=sum(r['cbs']['status']=='budget' and r['hybrid']['status']=='ok' for r in results)
    return dict(status=stats,paired_n=len(matched),recovered=recovered,
                paired_mean_cost={m:mean(r[m]['cost'] for r in matched) for m in ('cbs','fixed')},
                strictly_better=sum(x>0 for x in saved),max_saved=max(saved),mean_saved=mean(saved),
                median_high_level_pops=median(r['cbs']['popped'] for r in results))


def render(folder,items,stats):
    folder.mkdir(parents=True,exist_ok=True)
    data=json.dumps(dict(cases=items,stats=stats),ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')
    template=Path(__file__).with_name('fleet.html.in').read_text(encoding='utf8')
    if template.count('/*DATA*/null')!=1:
        raise ValueError('Template requires one data marker')
    out=folder/'dispatch.html'
    out.write_text(template.replace('/*DATA*/null',data),encoding='utf8')


def run(program,folder,screen=True):
    checks=exhaustive(program)
    examples=illustrations()
    four=trials()
    extra=choke()
    repeat=choke(271828,200)
    for i,c in enumerate(repeat):c['name']=f'复核 {i+1:03}'
    suite=examples+four+extra+repeat
    results=[verify(c,r) for c,r in zip(suite,solve(program,suite))]
    stats=dict(oracle=checks,settings=dict(seed=20270101,count=200,agents=4,horizon=32,budget=512),
               warehouse=comparison(results[len(examples):len(examples)+len(four)]),
               extra_settings=dict(seed=20270102,count=100,agents=6,horizon=24,budget=256),
               choke=comparison(results[-len(extra)-len(repeat):-len(repeat)]),
               replication_settings=dict(seed=271828,count=200,agents=6,horizon=24,budget=256),
               replication=comparison(results[-len(repeat):]))
    if screen:render(folder,[dict(**c,plans=r) for c,r in zip(suite,results)],stats)
    return stats


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('program',type=Path)
    p.add_argument('--out',type=Path,default=Path('local'))
    p.add_argument('--no-screen',action='store_true')
    args=p.parse_args()
    print(json.dumps(run(args.program,args.out,not args.no_screen),indent=2,allow_nan=False))
