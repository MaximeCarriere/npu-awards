"""The Unitree G1 (12 leg joints) for the browser, without MuJoCo: its body tree and its visual meshes, cut to
~12 % of their triangles. The page poses it from a recorded qpos (root position + quaternion, 12 joint angles)
with the forward kinematics below, checked here against MuJoCo's own.
    python export_vis.py OUT.json
"""
import json, sys
import mujoco, numpy as np, fast_simplification
from pathlib import Path
HERE = Path(__file__).resolve().parent
m = mujoco.MjModel.from_xml_path(str(HERE.parent / "third_party/unitree_rl_gym/resources/robots/g1_description/scene.xml")); d = mujoco.MjData(m)
root = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
bodies = [b for b in range(m.nbody) if b == root or _ancestor(b) if False] if False else None
def is_robot(b):
    while b != 0:
        if b == root: return True
        b = m.body_parentid[b]
    return False
bodies = [b for b in range(m.nbody) if is_robot(b)]
idx = {b: i for i, b in enumerate(bodies)}
tree = []
for b in bodies:
    j = m.body_jntadr[b]; jt = m.jnt_type[j] if j >= 0 else -1
    tree.append(dict(name=m.body(b).name, parent=idx.get(int(m.body_parentid[b]), -1), pos=m.body_pos[b].round(6).tolist(), quat=m.body_quat[b].round(6).tolist(),
                     joint=None if jt != mujoco.mjtJoint.mjJNT_HINGE else dict(q=int(m.jnt_qposadr[j]), axis=m.jnt_axis[j].round(6).tolist(), pos=m.jnt_pos[j].round(6).tolist())))
geoms, ntri0, ntri1 = [], 0, 0
for g in range(m.ngeom):
    if m.geom_group[g] != 1 or m.geom_bodyid[g] not in idx or m.geom_dataid[g] < 0: continue
    k = m.geom_dataid[g]; va, vn, fa, fn = m.mesh_vertadr[k], m.mesh_vertnum[k], m.mesh_faceadr[k], m.mesh_facenum[k]
    v = m.mesh_vert[va:va + vn].astype(np.float32); f = m.mesh_face[fa:fa + fn].astype(np.int32)
    v2, f2 = fast_simplification.simplify(v, f, target_reduction=0.88) if fn > 400 else (v, f)
    ntri0 += fn; ntri1 += len(f2)
    geoms.append(dict(body=idx[int(m.geom_bodyid[g])], pos=m.geom_pos[g].round(6).tolist(), quat=m.geom_quat[g].round(6).tolist(),
                      rgba=m.geom_rgba[g].round(3).tolist(), v=np.round(v2, 4).ravel().tolist(), f=f2.ravel().tolist()))

# the page's forward kinematics, in numpy, against MuJoCo
def qmat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
def axang(a, t):
    a = np.asarray(a) / np.linalg.norm(a); return qmat([np.cos(t / 2), *(np.sin(t / 2) * a)])
def fk(qpos):
    out = []
    for i, b in enumerate(tree):
        if b["parent"] < 0:
            R, p = qmat(qpos[3:7]), np.array(qpos[:3])
        else:
            Rp, pp = out[b["parent"]]; R = Rp @ qmat(b["quat"]); p = pp + Rp @ np.array(b["pos"])
            if b["joint"]:
                jp = np.array(b["joint"]["pos"]); Rj = axang(b["joint"]["axis"], qpos[b["joint"]["q"]])
                p = p + R @ (jp - Rj @ jp); R = R @ Rj
        out.append((R, p))
    return out
rng = np.random.default_rng(0); err = 0
for _ in range(20):
    d.qpos[:] = 0; d.qpos[:3] = rng.normal(0, 1, 3); q = rng.normal(0, 1, 4); d.qpos[3:7] = q / np.linalg.norm(q); d.qpos[7:19] = rng.normal(0, 0.5, 12)
    mujoco.mj_kinematics(m, d)
    for i, (R, p) in enumerate(fk(d.qpos)):
        err = max(err, np.abs(p - d.xpos[bodies[i]]).max(), np.abs(R - d.xmat[bodies[i]].reshape(3, 3)).max())
print(f"{len(tree)} bodies, {len(geoms)} meshes, {ntri0} -> {ntri1} triangles; FK vs MuJoCo max error {err:.2e}")
Path(sys.argv[1]).write_text(json.dumps(dict(tree=tree, geoms=geoms), separators=(",", ":")))
print(Path(sys.argv[1]).stat().st_size / 1e6, "MB")
