import sys, numpy as np, itertools
S=sys.argv[1]
cv=np.load(S+'/cv.npy'); mean=np.load(S+'/mean.npy')
K=27; TH=2e-4
R=(cv<TH)&~np.eye(K,dtype=bool)
# maximal cliques of rigid relation (small graph) via Bron-Kerbosch
cl=[]
def bk(r,p,x):
    if not p and not x: cl.append(sorted(r)); return
    for v in list(p):
        n={u for u in range(K) if R[v,u]}
        bk(r|{v},p&n,x&n); p=p-{v}; x=x|{v}
bk(set(),set(range(K)),set())
cl=[c for c in cl if len(c)>=3]
cl.sort(key=lambda c:c[0])
print('maximal rigid groups (size>=3):')
for c in cl: print(' ',c)
print('\nnon-rigid but notable pairs (cv): pelvis0-neck3 %.3f, 0-2 %.4f, 1-2 %.4f, 0-1 %.4f, 2-3 %.4f, 3-4 %.4f, 4-5 %.4f'%(cv[0,3],cv[0,2],cv[1,2],cv[0,1],cv[2,3],cv[3,4],cv[4,5]))
print('dist 0-1 %.3f  0-2 %.3f  1-2 %.3f  2-3 %.3f  0-3 %.3f'%(mean[0,1],mean[0,2],mean[1,2],mean[2,3],mean[0,3]))
