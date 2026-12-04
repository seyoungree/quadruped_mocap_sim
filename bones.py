import glob, sys
import numpy as np
D='/tmp/AMP_for_hardware/datasets/keypoint_datasets/ai4animation/'
files=sorted(glob.glob(D+'*_joint_pos.txt'))
print(len(files),'clips')
K=27
allp=[]
for f in files:
    d=np.loadtxt(f,delimiter=',')
    allp.append(d.reshape(d.shape[0],K,3))
P=np.concatenate(allp,0)
print('frames',P.shape[0])
dist=np.linalg.norm(P[:,:,None,:]-P[:,None,:,:],axis=-1)   # F x K x K
mean=dist.mean(0); std=dist.std(0)
cv=np.where(mean>1e-6,std/np.maximum(mean,1e-6),np.inf)
np.save(sys.argv[1]+'/cv.npy',cv); np.save(sys.argv[1]+'/mean.npy',mean)
# MST over cv (Prim) rooted at 0
inT={0}; edges=[]
while len(inT)<K:
    best=None
    for a in inT:
        for b in range(K):
            if b in inT: continue
            if best is None or cv[a,b]<best[0]: best=(cv[a,b],a,b)
    edges.append((best[1],best[2],best[0],mean[best[1],best[2]])); inT.add(best[2])
print('MST edges (parent->child, cv, mean length m):')
for a,b,c,m in edges: print(f'  {a:2d} -> {b:2d}  cv={c:.4f}  len={m:.3f}')
