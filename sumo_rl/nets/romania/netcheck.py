import sys, math, collections
sys.path.insert(0,'/usr/share/sumo/tools'); import sumolib
net = sumolib.net.readNet(sys.argv[1], withInternal=False)
E = [e for e in net.getEdges() if e.allows('passenger')]
def nbrs(n): return {x.getToNode() for x in n.getOutgoing() if x.allows('passenger')} | {x.getFromNode() for x in n.getIncoming() if x.allows('passenger')}
fringe = {n for n in net.getNodes() if len(nbrs(n))==1}
ins  = [e for e in E if e.getFromNode() in fringe]
outs = [e for e in E if e.getToNode() in fringe]
print(f"{sys.argv[1]}: {len(E)} car edges, {len(ins)} entries, {len(outs)} exits")
def bfs(start, fwd=True):
    seen={start}; q=[start]
    while q:
        e=q.pop()
        nb = e.getOutgoing().keys() if fwd else e.getIncoming().keys()
        for n in nb:
            if n.allows('passenger') and n not in seen: seen.add(n); q.append(n)
    return seen
reach={e:bfs(e) for e in ins}
bad=[(a.getID(),sum(b not in reach[a] for b in outs)) for a in ins]
bad=[x for x in bad if x[1]]
print(f"entry->exit pairs unreachable: {sum(n for _,n in bad)} of {len(ins)*len(outs)}")
for a,n in sorted(bad,key=lambda x:-x[1])[:15]: print(f"   entry {a}: cannot reach {n}/{len(outs)} exits")
anyin=set().union(*reach.values())
toexit=set().union(*[bfs(o,False) for o in outs])
print("edges never reachable from any entry:", len([e for e in E if e not in anyin]))
print("edges that cannot reach any exit (traps):", [e.getID() for e in E if e not in toexit][:20])
# lanes with no outgoing connection on edges that do have successors -> vehicles must change lane
dead=[]
for e in E:
    if not e.getOutgoing(): continue
    for l in e.getLanes():
        if l.allows('passenger') and not l.getOutgoing(): dead.append(l.getID())
print("lanes with no onward connection (mid-network):", len(dead), dead[:15])
# detour ratio route length / straight line, for reachable pairs
rat=[]
for a in ins:
    for b in outs:
        if b in reach[a] and a!=b:
            p,c=net.getShortestPath(a,b)
            (x1,y1),(x2,y2)=a.getFromNode().getCoord(),b.getToNode().getCoord()
            d=math.hypot(x2-x1,y2-y1)
            if d>300: rat.append((c/d,a.getID(),b.getID(),round(c),round(d)))
rat.sort(reverse=True)
import statistics
print(f"detour ratio (path/straight line, pairs >300 m apart): median {statistics.median(r[0] for r in rat):.2f}, pairs >2.0: {sum(r[0]>2 for r in rat)} of {len(rat)}")
for r in rat[:8]: print(f"   {r[0]:.1f}x  {r[1]} -> {r[2]}  path {r[3]} m vs {r[4]} m")
# turn restrictions: junctions where some incoming edge has no outgoing connection at all
