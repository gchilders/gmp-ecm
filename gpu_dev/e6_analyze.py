# E6: expected hours per factor, polynomial vs EDS, from e6_job.sh outputs (e6_*.out in the cwd).
import glob,collections
S1={};P={};S2={};BASE={}
for f in sorted(glob.glob('e6_*.out')):
  for L in open(f):
    w=L.split()
    if not w: continue
    if w[0]=='S1': S1[int(w[1])]=(float(w[2]),float(w[4]))
    elif w[0]=='BASE': BASE[(int(w[1]),int(w[2]))]=int(w[3])
    elif w[0]=='PROB':
      b,B1,m,B2,meth=int(w[1]),w[2],w[3],int(w[4]),w[5]
      c=L.split('|')[1].split()
      P[(b,B1,m,meth)]=(B2,[float(x) for x in c])
    elif w[0]=='S2' and w[-1]=='ok':
      b,meth,B2,C,ms,wall=int(w[1]),w[2],int(w[3]),int(w[4]),w[5],int(w[6])
      S2[(b,meth,B2)]=(wall-BASE[(b,C)])/C, int(ms)/C
DIG=[35,40,45,50,55,60,65,70,75,80]
target={'1e5':[35,40],'1e6':[35,40,45],'1e7':[40,45,50],'1e8':[50,55,60],
        '2.6e8':[55,60,65],'8.5e8':[60,65,70]}
for b in sorted(S1):
  B1s,t1s=S1[b]
  print(f"\n## {b} bits (stage 1 {t1s:.2f} ms/curve at B1 {B1s:g})")
  for B1 in target:
    if (b,B1,'1','poly') not in P: continue
    t1=t1s*float(B1)/B1s
    rows=[]
    for meth in ['poly','eds']:
      for m in ['0.3','1','3','10']:
        k=(b,B1,m,meth)
        if k not in P: continue
        B2,c=P[k]; req=int(round(float(P[(b,B1,m,'eds')][0]))) if (b,B1,m,'eds') in P else None
        # S2 keyed by the requested B2 (= eds B2)
        t2=S2.get((b,meth,req))
        if t2 is None: continue
        rows.append((meth,m,t2[0],[ci*(t1+t2[0])/3.6e6 for ci in c]))
    print(f" B1 {B1}: t1 {t1:.1f} ms; t2 per curve (wall) " + ", ".join(f"{r[0]}x{r[1]} {r[2]:.1f}" for r in rows))
    for d in target[B1]:
      i=DIG.index(d)
      bp=min((r[3][i],r[1]) for r in rows if r[0]=='poly')
      be=min((r[3][i],r[1]) for r in rows if r[0]=='eds')
      dp=[r[3][i] for r in rows if r[0]=='poly' and r[1]=='1'][0]
      de=[r[3][i] for r in rows if r[0]=='eds' and r[1]=='1'][0]
      print(f"   p{d}: default B2 poly {dp:.3g} h, eds {de:.3g} h, eds/poly {de/dp:.3f} | best B2 poly {bp[0]:.3g} h (x{bp[1]}), eds {be[0]:.3g} h (x{be[1]}), ratio {be[0]/bp[0]:.3f}")
