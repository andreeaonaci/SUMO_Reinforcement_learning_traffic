import sys; sys.path.insert(0,'/usr/share/sumo/tools'); import sumolib
net=sumolib.net.readNet(sys.argv[1]); par={}
def f(x):
    while par.get(x,x)!=x: x=par[x]
    return x
for e in net.getEdges():
    if e.getLength()<float(sys.argv[3]):
        a,b=f(e.getFromNode().getID()),f(e.getToNode().getID())
        if a!=b: par[a]=b
g={}
for n in {x for e in net.getEdges() for x in (e.getFromNode().getID(),e.getToNode().getID())}:
    g.setdefault(f(n),[]).append(n)
groups=[v for v in g.values() if len(v)>1]
with open(sys.argv[2],'w') as o:
    o.write('<nodes>\n'+''.join(f'  <join nodes="{" ".join(v)}"/>\n' for v in groups)+'</nodes>\n')
print(len(groups),'join groups, sizes',sorted(len(v) for v in groups)[-5:])
