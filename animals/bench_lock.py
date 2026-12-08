import re, time, sys, jax, mujoco
from mujoco import mjx
src = open('smal_dog.xml').read()
def variant(prefixes):
    s = src
    for p in prefixes:
        s = re.sub(rf'^\s*<joint name="{p}_[xyz]"[^\n]*\n', '', s, flags=re.M)      # drop the hinge -> body is welded to its parent
        s = re.sub(rf'^\s*<motor name="{p}_[xyz]"[^\n]*\n', '', s, flags=re.M)
    return s
def bench(label, s, sub=5, N=2048):
    m = mujoco.MjModel.from_xml_string(s); m.opt.timestep = 0.02 / sub; m.opt.iterations, m.opt.ls_iterations = 8, 12
    mx = mjx.put_model(m); d0 = mjx.make_data(mx); d = jax.vmap(lambda _: d0)(jax.numpy.arange(N))
    f = jax.jit(lambda d: jax.lax.fori_loop(0, sub, lambda i, x: jax.vmap(mjx.step, in_axes=(None, 0))(mx, x), d))
    d = f(d); jax.block_until_ready(d); t = time.time()
    for _ in range(20): d = f(d)
    jax.block_until_ready(d); print(f'{label:28s} nv={m.nv:3d} nu={m.nu:3d}  {20*N/(time.time()-t):6.0f} control-steps/s (sub={sub})', flush=True)
bench('baseline', src)
bench('no neck/head', variant(['neck', 'head']))
bench('no tail', variant(['tail0', 'tail1', 'tail2', 'tail3']))
bench('no neck/head/tail', variant(['neck', 'head', 'tail0', 'tail1', 'tail2', 'tail3']))
