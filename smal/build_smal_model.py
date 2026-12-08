"""smalst pickles -> smal/smal_model.npz (keys used by the repo scripts). Restricted unpickler: chumpy objects become plain state dicts."""
import pickle, sys, numpy as np, scipy.sparse as sp
class Stub:
    def __init__(self, *a, **k): pass
    def __setstate__(self, st): self.__dict__['_state'] = st
class U(pickle.Unpickler):
    def find_class(self, mod, name):
        if mod.startswith('chumpy'): return Stub
        mod = {'copy_reg': 'copyreg', '__builtin__': 'builtins'}.get(mod, mod)
        if mod.startswith(('numpy', 'scipy', 'copyreg', 'builtins', 'collections')): return super().find_class(mod, name)
        raise pickle.UnpicklingError(f'blocked {mod}.{name}')
def load(p):
    with open(p, 'rb') as f: return U(f, encoding='latin1').load()
src, out = sys.argv[1], sys.argv[2]
m = load(f'{src}/my_smpl_00781_4_all.pkl'); dd = load(f'{src}/my_smpl_data_00781_4_all.pkl')
sd = m['shapedirs']; sd = sd._state['x'] if isinstance(sd, Stub) else sd
jr = m['J_regressor']; jr = jr.toarray() if sp.issparse(jr) else np.asarray(jr)
np.savez(out, v_template=np.asarray(m['v_template']), shapedirs=np.asarray(sd), J_regressor=jr, weights=np.asarray(m['weights']),
         faces=np.asarray(m['f']), kintree=np.asarray(m['kintree_table']), cluster_means=np.asarray(dd['cluster_means']),
         shape_space_std=np.asarray(dd['shape_space_std']))
z = np.load(out); print({k: z[k].shape for k in z.files}); print('kintree row0', z['kintree'][0][:6])
