import sys, numpy as np, trimesh
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
D=sys.argv[1]
files=[('rest pose (dog_rest_pose.obj)',D+'/dog_rest_pose.obj')]+[(f'dog_walk00 frame {f}',f'{D}/posed/pace_{f}.obj') for f in (201,221,241,261)]
fig,axs=plt.subplots(2,3,figsize=(15,8))
light=np.array([0.3,-0.6,0.75]); light/=np.linalg.norm(light)
for ax,(lab,fn) in zip(axs.ravel(),files):
    m=trimesh.load(fn,process=False); V=np.asarray(m.vertices); F=np.asarray(m.faces)
    # side view: look along +y, screen x = world x (forward), screen y = world z
    tri=V[F]; n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]); n/=np.linalg.norm(n,axis=1,keepdims=True)+1e-12
    vis=n[:,1]<0   # faces towards camera at -y
    depth=tri[:,:,1].mean(1); order=np.argsort(-depth)
    sh=0.35+0.65*np.clip(n@light,0,1)
    polys=[tri[i][:,[0,2]] for i in order if vis[i]]; cols=[(0.72*sh[i],0.55*sh[i],0.36*sh[i]) for i in order if vis[i]]
    ax.add_collection(PolyCollection(polys,facecolors=cols,edgecolors='none'))
    ax.axhline(0,color='#888',lw=1)
    c=V[:,0].mean(); ax.set_xlim(c-0.55,c+0.55); ax.set_ylim(-0.05,0.75); ax.set_aspect('equal'); ax.set_title(lab,fontsize=10); ax.axis('off')
axs.ravel()[5].axis('off')
plt.tight_layout(); plt.savefig(D+'/mesh_strip.png',dpi=110); print('saved mesh_strip.png')
