"""Etape 1 (env CloudComPy) : chargement, sous-echantillonnage, ICP iteratif sur zones stables, grilles 0,5 m.
usage : python etape1_icp.py <site> <sortie_dir> <photo> <sub_m> <lhd1> [<lhd2> ...]"""
import cloudComPy as cc, numpy as np, sys, os, time
cc.initCC()
site,O,photo,sub=sys.argv[1],sys.argv[2].rstrip('/')+'/',sys.argv[3],float(sys.argv[4]); tiles=sys.argv[5:]
os.makedirs(O,exist_ok=True); log=open(O+"log_icp.txt","w")
def p(*a):
    s=" ".join(str(x) for x in a); print(s,flush=True); log.write(s+"\n"); log.flush()
def glob_xyz(c): return c.toNpArrayCopy().astype(np.float64)-np.array(c.getGlobalShift())
t0=time.time()
ph=cc.loadPointCloud(photo); p('photo',ph.size(),'pts')
s=cc.CloudSamplingTools.resampleCloudSpatially(ph,sub); phs=ph.partialClone(s); phs=phs[0] if isinstance(phs,tuple) else phs
px=glob_xyz(phs); del ph
p(f'photo sous-ech {sub} m : {len(px)} pts, {time.time()-t0:.0f}s')
bb=np.r_[px.min(0)-30,px.max(0)+30]
L=[];C=[]
for f in tiles:
    c=cc.loadPointCloud(f); xyz=glob_xyz(c)
    cl=[c.getScalarField(i) for i in range(c.getNumberOfScalarFields()) if c.getScalarField(i).getName()=='Classification'][0].toNpArrayCopy()
    m=(xyz[:,0]>bb[0])&(xyz[:,0]<bb[3])&(xyz[:,1]>bb[1])&(xyz[:,1]<bb[4])
    L.append(xyz[m]); C.append(cl[m]); u,k=np.unique(cl[m],return_counts=True); p(os.path.basename(f),dict(zip(u.astype(int),k)))
lx=np.vstack(L); lc=np.concatenate(C); keep=np.isin(lc,[1,2,3,4,5,6]); lx=lx[keep]
SH=np.r_[np.floor(px[:,:2].mean(0)/1000)*1000,0.]
np.savez(O+"donnees.npz",photo=px,lhd=lx,SH=SH)
# grille 1 m pour masques
r=1.0; X0=np.floor(px[:,0].min())-5; Y0=np.floor(px[:,1].min())-5; nx=int(px[:,0].max()-X0)+10; ny=int(px[:,1].max()-Y0)+10
def grid(a):
    i=((a[:,0]-X0)//r).astype(int); j=((a[:,1]-Y0)//r).astype(int)
    m=(i>=0)&(i<nx)&(j>=0)&(j<ny); k=j[m]*nx+i[m]
    s_=np.bincount(k,a[m,2],nx*ny); n=np.bincount(k,None,nx*ny)
    return np.where(n>0,s_/np.maximum(n,1),np.nan).reshape(ny,nx)
def lookup(g,a):
    i=np.clip(((a[:,0]-X0)//r).astype(int),0,nx-1); j=np.clip(((a[:,1]-Y0)//r).astype(int),0,ny-1); return g[j,i]
def dil(m,n):
    o=m.copy()
    for _ in range(n):
        q=o.copy(); q[1:]|=o[:-1]; q[:-1]|=o[1:]; q[:,1:]|=o[:,:-1]; q[:,:-1]|=o[:,1:]; o=q
    return o
gl=grid(lx)
def stats(pts,lab,thr):
    d=grid(pts)-gl; ch=dilate=dil(np.nan_to_num(abs(d),nan=0)>thr,12); st=np.isfinite(d)&~ch
    v=d[st]; med=np.median(v); nm=1.4826*np.median(abs(v-med))
    p(f"{lab}: cellules stables {st.sum()} ({st.sum()/np.isfinite(d).sum()*100:.0f}% du recouvrement) med dz {med:+.3f} NMAD {nm:.3f} moy {v.mean():+.3f} std {v.std():.3f}")
    return st,med,nm,d
def tocloud(a,name):
    c=cc.ccPointCloud(name); c.coordsFromNPArray_copy(np.ascontiguousarray(a-SH,dtype=np.float32)); return c
# pre-calage grossier : recherche XY sur grilles 2 m, puis Z par la mediane
d0=grid(px)-gl; dz0=np.nanmedian(d0); p(f"ecart median brut {dz0:+.2f} m sur {np.isfinite(d0).sum()} cellules")
T0=np.eye(4)
if 1.4826*np.nanmedian(abs(d0-dz0))>1.0:
    def g2(a,ox=0,oy=0):
        rr=2.0; x0=X0-60; y0=Y0-60; nx2=int(nx/rr)+60; ny2=int(ny/rr)+60
        i=((a[:,0]+ox-x0)//rr).astype(int); j=((a[:,1]+oy-y0)//rr).astype(int); m=(i>=0)&(i<nx2)&(j>=0)&(j<ny2); k=j[m]*nx2+i[m]
        s_=np.bincount(k,a[m,2],nx2*ny2); n=np.bincount(k,None,nx2*ny2); return np.where(n>0,s_/np.maximum(n,1),np.nan).reshape(ny2,nx2)
    gL=g2(lx); best=None
    for step,rng,c in [(4,48,(0,0)),(1,6,None)]:
        cx,cy=(0,0) if c else best[1:3]
        for ox in np.arange(cx-rng,cx+rng+.1,step):
            for oy in np.arange(cy-rng,cy+rng+.1,step):
                dd=g2(px,ox,oy)-gL; v=dd[np.isfinite(dd)]
                if v.size<1000: continue
                sc=np.median(abs(v-np.median(v)))
                if best is None or sc<best[0]: best=(sc,ox,oy,np.median(v))
    p(f"pre-calage XY : dx {best[1]:+.0f} dy {best[2]:+.0f} m, dz {-best[3]:+.2f} m (MAD {best[0]:.2f})")
    T0[:3,3]=[best[1],best[2],-best[3]]
else:
    T0[2,3]=-dz0
px=px+T0[:3,3]
d1=grid(px)-gl; st,med,nm,d=stats(px,"avant ICP (apres pre-calage)",max(1.5,3*1.4826*np.nanmedian(abs(d1-np.nanmedian(d1)))))
T=T0.copy(); cur=px.copy()
for it in range(4):
    thr=1.5 if it>0 else max(1.5,3*nm+abs(med))
    ps=cur[lookup(st,cur)]; ls_=lx[lookup(st,lx)]
    cp=tocloud(ps,'ph'); cl=tocloud(ls_,'lhd')
    s=cc.CloudSamplingTools.resampleCloudSpatially(cp,0.25); cps=cp.partialClone(s); cps=cps[0] if isinstance(cps,tuple) else cps
    res=cc.ICP(cps,cl,minRMSDecrease=1e-6,maxIterationCount=200,randomSamplingLimit=2000000,removeFarthestPoints=True,
               method=cc.CONVERGENCE_TYPE.MAX_ERROR_CONVERGENCE,adjustScale=False,finalOverlapRatio=0.9)
    M=np.array(res.transMat.data()).reshape(4,4).T
    p(f'iter {it} RMS {res.finalRMS:.3f} pts {res.finalPointCount} translation {M[:3,3].round(3)}')
    cur=(M[:3,:3]@(cur-SH).T).T+M[:3,3]+SH; T=M@T
    st,med,nm,d=stats(cur,f'apres ICP iter {it}',1.5)
    if np.abs(M[:3,3]).max()<0.02: break
R,t=T[:3,:3],T[:3,3]; Tg=np.eye(4); Tg[:3,:3]=R; Tg[:3,3]=t+SH-R@SH
np.savetxt(O+"matrice_icp_lambert93.txt",Tg,fmt="%.10f"); p('matrice (Lambert 93):\n'+np.array2string(Tg,precision=8,suppress_small=True))
np.savez(O+"aligne.npz",photo=cur,lhd=lx,stable1m=st,X0=X0,Y0=Y0,nx=nx,ny=ny,med=med,nmad=nm)
np.save(O+"dod1m.npy",d)
p(f'fini en {time.time()-t0:.0f}s')
