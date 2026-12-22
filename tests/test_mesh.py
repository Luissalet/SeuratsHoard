"""A 3D mesh as voxels: its shape, its colours and the inside filled."""

from __future__ import annotations

import io
import zipfile

import numpy as np
import pytest

from seurat_hoard import mesh
from seurat_hoard.errors import SeuratError
from seurat_hoard.exporters import to_glb, to_stl
from seurat_hoard.voxels import VoxelModel, apply_ops


def _model():
    m = VoxelModel.empty("m", "Torre", [20, 32, 20], ["#c0392b", "#2f5d8a"])
    apply_ops(m, [{"op": "box", "from": [2, 0, 2], "to": [17, 9, 17], "c": 1}, {"op": "box", "from": [6, 10, 6], "to": [9, 31, 13], "c": 2}])
    return m


def test_a_glb_comes_back_with_its_shape_and_colours():
    out = mesh.voxelize(mesh.read(to_glb(_model())), "n", "Vuelta", side=32, colors=8)
    assert out.size == [16, 32, 16] and out.count == _model().count                     # filled, not a shell
    tone = lambda x, y, z: np.array([int(out.palette[out.grid[x, y, z] - 1][i:i + 2], 16) for i in (1, 3, 5)])          # noqa: E731
    assert np.abs(tone(0, 2, 0) - [192, 57, 43]).max() < 12 and np.abs(tone(5, 30, 5) - [47, 93, 138]).max() < 12
    hollow = mesh.voxelize(mesh.read(to_glb(_model())), "n", "Vuelta", side=32, hollow=True)
    assert 0 < hollow.count < out.count and hollow.grid[8, 5, 8] == 0


def test_an_stl_stands_up_and_an_obj_and_a_3mf_are_read():
    out = mesh.voxelize(mesh.read(to_stl(_model())), "n", "STL", side=32)
    assert out.size == [16, 32, 16] and out.count == _model().count
    cube = "\n".join(f"v {x} {y} {z}" for x in (0, 1) for y in (0, 2) for z in (0, 1)) + "\nf 1 2 4 3\nf 5 7 8 6\nf 1 5 6 2\nf 3 4 8 7\nf 1 3 7 5\nf 2 6 8 4\n"
    assert mesh.voxelize(mesh.read(cube.encode(), ".obj"), "n", "OBJ", side=16).size == [8, 16, 8]
    corners = "".join(f'<vertex x="{x}" y="{y}" z="{z}"/>' for x in (0, 1) for y in (0, 1) for z in (0, 2))
    faces = "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in ((0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)))
    xml = ('<model xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"><resources><basematerials id="5"><base name="r" displaycolor="#C0392BFF"/></basematerials>'
           f'<object id="1" pid="5" pindex="0"><mesh><vertices>{corners}</vertices><triangles>{faces}</triangles></mesh></object></resources><build><item objectid="1"/></build></model>')
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as z:
        z.writestr("3D/3dmodel.model", xml)
    out = mesh.voxelize(mesh.read(data.getvalue()), "n", "3MF", side=16)
    assert out.size == [8, 16, 8] and out.count == 8 * 16 * 8 and out.palette == ["#c0392b"]


def test_what_is_not_a_mesh_says_so():
    for data in (b"hola", b"glTF" + b"\0" * 40, b"PK\3\4rota"):
        with pytest.raises(SeuratError):
            mesh.voxelize(mesh.read(data), "n", "x")
