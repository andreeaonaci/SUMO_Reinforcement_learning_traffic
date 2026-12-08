import subprocess,sys
sys.path.insert(0,'/usr/share/sumo/tools'); import sumolib
c=sys.argv[1]; src=sys.argv[2]
net=sumolib.net.readNet(src)
pairs=[]
for e in net.getEdges():
    if e.getLength()<7.5:
        p=tuple(sorted((e.getFromNode().getID(),e.getToNode().getID())))
        if p[0]!=p[1] and p not in pairs: pairs.append(p)
groups=[l.split('"')[1].split() for l in open(f'join_{c}.nod.xml') if '<join' in l]
def build(gs,out='t.net.xml'):
    open(f'jt_{c}.nod.xml','w').write('<nodes>\n'+''.join(f'  <join nodes="{" ".join(g)}"/>\n' for g in gs)+'</nodes>\n')
    return subprocess.run(f'netconvert --node-files plain_{c}.nod.xml,jt_{c}.nod.xml --edge-files plain_{c}.edg.xml --type-files plain_{c}.typ.xml -o {out} --tls.default-type static --tls.yellow.time 3 --no-turnarounds.tls --no-warnings',shell=True,capture_output=True).returncode==0
acc=[]
for g in groups:
    if build(acc+[g]): acc.append(g); continue
    for p in pairs:  # fall back to the group's individual short edges
        if set(p)<=set(g) and build(acc+[list(p)]): acc.append(list(p))
print(c,'join groups used',len(acc),'of',len(groups),'(+pairs)'); build(acc,f'{c}_j.net.xml')
