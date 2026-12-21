"""Regenerate the Go2 visual meshes in assets/ from Unitree's OBJ files.

The upstream meshes (unitree_mujoco/unitree_robots/go2/assets, BSD-3) are 28 MB
of text OBJ. Visual geoms never collide, so each mesh is written as binary STL
after merging vertices on a cubic grid (4 mm gives 2.5 MB in total).

Usage:
    python convert_meshes.py <unitree_mujoco>/unitree_robots/go2/assets assets 0.004
"""
import struct
import sys
from pathlib import Path

import numpy as np


def load_obj(path):
    verts, faces = [], []
    for line in open(path):
        if line.startswith('v '):
            verts.append([float(x) for x in line.split()[1:4]])
        elif line.startswith('f '):
            idx = [int(tok.split('/')[0]) for tok in line.split()[1:]]
            for k in range(1, len(idx) - 1):  # Fan-triangulate polygons.
                faces.append([idx[0], idx[k], idx[k + 1]])
    v, f = np.asarray(verts), np.asarray(faces)
    f = np.where(f > 0, f - 1, len(v) + f)  # OBJ indices are 1-based or negative.
    return v, f


def cluster(v, f, cell):
    """Merge vertices within one grid cell; drop collapsed and duplicate triangles."""
    if cell <= 0:
        return v, f
    _, inv = np.unique(np.round(v / cell).astype(np.int64), axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    merged = np.zeros((inv.max() + 1, 3))
    count = np.zeros(inv.max() + 1)
    np.add.at(merged, inv, v)
    np.add.at(count, inv, 1)
    merged /= count[:, None]
    faces = inv[f]
    keep = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    faces = faces[keep]
    unique = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)[1]
    return merged, faces[np.sort(unique)]  # Keep the original winding.


def write_stl(path, v, f):
    tri = v[f]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    records = np.zeros(len(f), dtype=[('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')])
    records['n'], records['v'] = normal, tri
    with open(path, 'wb') as stream:
        stream.write(b'go2 visual mesh'.ljust(80, b' '))
        stream.write(struct.pack('<I', len(f)))
        stream.write(records.tobytes())


def main(src, dst, cell):
    dst.mkdir(parents=True, exist_ok=True)
    total = 0
    for obj in sorted(src.glob('*.obj')):
        v, f = load_obj(obj)
        v, reduced = cluster(v, f, cell)
        out = dst / (obj.stem + '.stl')
        write_stl(out, v, reduced)
        total += out.stat().st_size
        print(f'{obj.name:22s} triangles {len(f):7d} -> {len(reduced):7d}')
    print(f'total {total / 1e6:.2f} MB')


if __name__ == '__main__':
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]))
