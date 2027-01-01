"""Paired, strictly causal tracking study. Standard library only, no training data."""
from argparse import ArgumentParser
from dataclasses import dataclass
from math import atan2, cos, dist, fsum, hypot, isfinite, pi, remainder, sin, sqrt, tanh
from pathlib import Path
from random import Random
from statistics import fmean, median
from subprocess import run
import json
import os

SCENARIOS=('synchronous','delay','spike','blackout')
MOTIONS=('straight','wrap','turn')
METHODS=('lidar','arrival','drop','plain','replay')
COUNTERS=('processed','ignored','late','rejected','recomputed','peak')
TICKS=range(0,12001,50)
EPISODES=60
BASE=Path(__file__).resolve().parent
BINARY=BASE/'local'/('tracker.exe' if os.name=='nt' else 'tracker')


@dataclass(frozen=True)
class Event:
    sensor:str
    capture:int
    arrival:int
    readings:tuple
    spike:bool=False

    def wire(self):
        # No trajectory ID, reference state, corruption flag or future timestamps.
        return ' '.join([self.sensor,str(self.capture),str(self.arrival),*map(repr,self.readings)])


def world(kind,seed):
    """Analytic planar trajectory, returning x, y, vx, vy for a time in milliseconds."""
    index=MOTIONS.index(kind)
    rng=Random(1703+1009*index+seed)
    dx,dy,s,phase=[rng.uniform(-1,1) for _ in range(4)]
    def state(ms):
        t=ms*.001
        if kind=='straight':
            v=-6.25+.25*s
            return (94+dx+v*t, 5+dy-.22*t, v,-.22)
        if kind=='wrap':
            v=5.4+.3*s
            return (-23+dx+.45*t, -32+dy+v*t, .45, v)
        # Smooth lane change with continuous longitudinal deceleration.
        a=tanh(.85*(t-5.25-.4*phase))
        v=8.7+.35*s
        return (14+dx+v*t-.24*t*t, -7+dy+6*(1+a), v-.48*t, 5.1*(1-a*a))
    return state


def feed(motion,seed,scenario):
    if scenario not in SCENARIOS:
        raise ValueError('Unknown condition')
    truth=world(motion,seed)
    rng=Random(29087+2003*MOTIONS.index(motion)+seed)
    start=tuple(value+rng.gauss(0,.18) for value in truth(0)[:2])
    packets=[]
    # Draw all potential parameters before applying an experimental condition.
    for sensor,times in [('L',range(100,12001,100)),('R',range(15,12001,50))]:
        for t in times:
            x,y,vx,vy=truth(t)
            if sensor=='L':
                delay=rng.randint(20,145)
                data=[x+rng.gauss(0,.18),y+rng.gauss(0,.18)]
                axis=rng.randrange(2)
                bump=rng.choice([-6.,6.])
            else:
                delay=rng.randint(5,65)
                r=hypot(x,y)
                data=[r+rng.gauss(0,.28),remainder(atan2(y,x)+rng.gauss(0,.012),2*pi),
                      (x*vx+y*vy)/r+rng.gauss(0,.22)]
                axis,bump=0,7.
            if rng.random()<.05:
                delay+=140
            bad=rng.random()<.03 and scenario in ('spike','blackout')
            if bad:
                data[axis]+=bump
            if scenario=='blackout' and sensor=='L' and (4000<=t<6000 or 9000<=t<10000):
                continue
            at=t if scenario=='synchronous' else t+delay
            if at<=TICKS[-1]:
                packets.append(Event(sensor,t,at,tuple(data),bad))
    packets.sort(key=lambda z:(z.arrival,z.capture,z.sensor))
    return start,packets,truth


def stream(start,packets,ticks=TICKS):
    lines=['S '+' '.join(map(repr,start))]
    count=0
    for t in ticks:
        while count<len(packets) and packets[count].arrival<=t:
            lines.append(packets[count].wire())
            count+=1
        lines.append('T '+str(t))
    if count!=len(packets):
        raise ValueError('Event after end of sequence')
    return '\n'.join(lines)+'\nE\n'


def read_one(lines,ticks=TICKS):
    output={m:[] for m in METHODS}
    for t in ticks:
        row=next(lines).split()
        if row[:2]!=['T',str(t)] or len(row)!=2+7*len(METHODS):
            raise ValueError('Missing time or estimate')
        for i,m in enumerate(METHODS):
            v=tuple(map(float,row[2+7*i:9+7*i]))
            a,b,c=v[4:]
            if not all(map(isfinite,v)) or a<=0 or c<=0 or a*c<=b*b:
                raise ValueError('Invalid covariance or state')
            output[m].append(v)
    tail=next(lines).split()
    if tail[0]!='E' or len(tail)!=1+len(COUNTERS)*len(METHODS):
        raise ValueError('Invalid counters')
    data=list(map(int,tail[1:]))
    stats={m:dict(zip(COUNTERS,data[i*6:i*6+6],strict=True)) for i,m in enumerate(METHODS)}
    return output,stats


def estimate(binary,experiments,ticks=TICKS):
    jobs=[stream(start,packets,ticks) for start,packets,_ in experiments]
    completed=run([str(binary.resolve())],input=''.join(jobs),text=True,capture_output=True,timeout=90)
    if completed.returncode:
        raise ValueError(completed.stderr)
    lines=iter(completed.stdout.splitlines())
    items=[read_one(lines,ticks) for _ in experiments]
    if next(lines,None) is not None:
        raise ValueError('Unexpected output')
    for (_,events,_),(_,counts) in zip(experiments,items,strict=True):
        for m,stat in counts.items():
            if (sum(stat[k] for k in COUNTERS[:3])!=len(events) or
                not 0<=stat['rejected']<=stat['processed'] or
                min(stat.values())<0):
                raise ValueError('Invalid counts for '+m)
    return items


def metrics(states,truth):
    pos,vel,cover=[],[],[]
    for t,v in zip(TICKS,states,strict=True):
        if t<1000:
            continue
        target=truth(t)
        dx,dy=v[0]-target[0],v[1]-target[1]
        a,b,c=v[4:]
        pos.append(hypot(dx,dy))
        vel.append(dist(v[2:4],target[2:]))
        cover.append((c*dx*dx-2*b*dx*dy+a*dy*dy)/(a*c-b*b)<=5.991)
    if len(pos)!=221:
        raise ValueError('Evaluation horizon changed')
    return dict(position_rmse_m=sqrt(fmean(e*e for e in pos)),
                velocity_rmse_mps=sqrt(fmean(e*e for e in vel)),
                fraction_over_2m=fmean(e>2. for e in pos),
                ellipse95_coverage=fmean(cover),max_error_m=max(pos))


def percentile(values,p):
    xs=sorted(values)
    x=(len(xs)-1)*p
    i=int(x)
    return xs[i]+(x-i)*(xs[min(i+1,len(xs)-1)]-xs[i])


def overall(records):
    report={}
    for m in METHODS:
        rows=[r[m] for r in records]
        values=[x['position_rmse_m'] for x in rows]
        worst=max(records,key=lambda r:r[m]['position_rmse_m'])
        report[m]=dict(mean={k:fmean(v[k] for v in rows) for k in rows[0]},
                       trajectory_median_rmse_m=median(values),trajectory_p95_rmse_m=percentile(values,.95),
                       worst_rmse_m=max(values),worst_motion=worst['motion'],worst_seed=worst['seed'],
                       largest_position_error_m=max(x['max_error_m'] for x in rows),
                       max_history_items=max(x['peak'] for x in rows))
    return report


def bootstrap(records):
    paired={}
    for r in records:
        group=paired.setdefault(r['seed'],{})
        if r['motion'] in group:
            raise ValueError('Repeated motion for one seed')
        group[r['motion']]=r['arrival']['position_rmse_m']-r['replay']['position_rmse_m']
    if set(paired)!=set(range(EPISODES)) or any(set(x)!=set(MOTIONS) for x in paired.values()):
        raise ValueError('Expected all matched seeds')
    delta=[fmean(paired[s].values()) for s in sorted(paired)]
    rng=Random(4209)
    draws=[fsum(rng.choices(delta,k=EPISODES))/EPISODES for _ in range(5000)]
    ci=[percentile(draws,p) for p in (.025,.975)]
    return dict(contrast='arrival minus replay trajectory RMSE in metres',seeds=EPISODES,
                motions_per_seed=len(MOTIONS),resamples=len(draws),observed_m=fmean(delta),
                percentile95_m=ci,positive_lower_bound=ci[0]>0,
                trajectories_improved=sum(v>0 for g in paired.values() for v in g.values()))


def example(motion,seed,scenario,source,traces):
    _,events,truth=source
    xy=lambda p:[round(z,4) for z in p[:2]]
    samples=[]
    for z in events:
        if z.sensor=='L':
            pt=xy(z.readings)
        else:
            r,theta,_=z.readings
            pt=xy((r*cos(theta),r*sin(theta)))
        samples.append([z.sensor,z.capture,z.arrival,*pt,int(z.spike)])
    return dict(motion=motion,seed=seed,condition=scenario,events=samples,
                truth=[xy(truth(t)) for t in TICKS],
                tracks={m:[xy(p) for p in vector] for m,vector in traces.items()})


def benchmark(binary):
    trials={s:[] for s in SCENARIOS}
    cases=[]
    top=(-1.,None)
    for motion in MOTIONS:
        for seed in range(EPISODES):
            sources=[feed(motion,seed,s) for s in SCENARIOS]
            for scenario,src,(values,counts) in zip(SCENARIOS,sources,estimate(binary,sources),strict=True):
                if scenario=='synchronous' and not (values['arrival']==values['drop']==values['replay']):
                    raise ValueError('Gated fusion methods disagree at zero latency')
                if counts['replay']['peak']>9:
                    raise ValueError('Unexpected buffer length for these sampling rates')
                trial={'motion':motion,'seed':seed}
                for m in METHODS:
                    trial[m]={**metrics(values[m],src[2]),**counts[m]}
                trials[scenario].append(trial)
                if seed==0 and scenario=='blackout':
                    cases.append(example(motion,seed,scenario,src,values))
                if scenario=='blackout' and trial['replay']['position_rmse_m']>top[0]:
                    top=(trial['replay']['position_rmse_m'],example(motion,seed,scenario,src,values))
        print('Checked',motion,EPISODES*len(SCENARIOS),'sequences',flush=True)
    if top[1]['seed']!=0:
        cases.append(top[1])
    results={'source':'Synthetic observations only','seeds':EPISODES,
             'motions':list(MOTIONS),'episodes_per_condition':len(trials['blackout']),
             'ticks_per_episode':221,'primary':bootstrap(trials['blackout']),
             'scenarios':{s:overall(v) for s,v in trials.items()},
             'by_motion':{s:{k:{m:fmean(r[m]['position_rmse_m'] for r in v if r['motion']==k)
                                for m in METHODS} for k in MOTIONS} for s,v in trials.items()}}
    return results,cases


def save(results,cases,folder,binary=BINARY):
    summary=json.dumps(results,indent=2,allow_nan=False)+'\n'
    (BASE/'results.json').write_text(summary,encoding='utf8')
    from diagnose import inspect_one
    audit,extra=inspect_one(results,binary)
    (BASE/'diagnostic.json').write_text(json.dumps(audit,indent=2,allow_nan=False)+'\n',encoding='utf8')
    page=(BASE/'replay.html.in').read_text('utf8')
    bundle=json.dumps({'results':results,'examples':cases+[extra],'audit':audit},separators=(',',':'),allow_nan=False)
    if page.count('/*STUDY*/null')!=1:
        raise ValueError('Missing report marker')
    folder.mkdir(exist_ok=True,parents=True)
    temp=folder/'tracker.html.tmp'
    temp.write_text(page.replace('/*STUDY*/null',bundle.replace('<',r'\u003c')),encoding='utf8')
    temp.replace(folder/'tracker.html')


if __name__=='__main__':
    arg=ArgumentParser(description=__doc__)
    arg.add_argument('--binary',type=Path,default=BINARY)
    arg.add_argument('--out',type=Path,default=BASE/'local')
    args=arg.parse_args()
    results,cases=benchmark(args.binary)
    save(results,cases,args.out,args.binary)
    print(results['primary'])
