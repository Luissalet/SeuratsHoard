"""A 3D mesh (STL, OBJ, 3MF, GLB, glTF) as a voxel model: the surface is sampled finer than a voxel, the inside is filled and the colours of
the vertices, the materials and the textures become a small palette. NumPy and Pillow only."""

from __future__ import annotations

import base64
import io
import json
import re
import struct
import zipfile
from dataclasses import dataclass
from typing import Any, Optional
from xml.etree import ElementTree

import numpy as np
from PIL import Image

from .errors import SeuratError
from .voxels import VoxelModel

MAX_TRIANGLES = 2_000_000
MAX_BYTES = 300 * 1024 * 1024
PLAIN = (190, 182, 168)              # a mesh without colours


@dataclass
class Mesh:
    points: np.ndarray               # (n, 3, 3) corners of the triangles, y up
    colours: Optional[np.ndarray] = None      # (n, 3, 3) sRGB 0..255 per corner
    uv: Optional[np.ndarray] = None  # (n, 3, 2)
    texture: Optional[np.ndarray] = None      # (h, w, 3)


def _z_up(points: np.ndarray) -> np.ndarray:
    return np.stack([points[..., 0], points[..., 2], -points[..., 1]], axis=-1)


def read(data: bytes, suffix: str = "") -> list[Mesh]:
    """The meshes of a file; its kind is told by the content first and by the extension when that is not enough."""
    if len(data) > MAX_BYTES:
        raise SeuratError("too_big", "The mesh is larger than 300 MB.")
    suffix = suffix.lower().lstrip(".")
    try:
        if data[:4] == b"glTF":
            return _glb(data)
        if data[:2] == b"PK":
            return _3mf(data)
        if suffix == "gltf" or data.lstrip()[:1] == b"{":
            return _gltf(json.loads(data.decode("utf-8-sig")), b"")
        if len(data) >= 84 and 84 + 50 * struct.unpack("<I", data[80:84])[0] == len(data):
            return [_stl(data)]
        head = data[:4096].decode("utf-8", "replace")
        if head.lstrip().startswith("solid") and "facet" in head:
            numbers = re.findall(r"vertex\s+(\S+)\s+(\S+)\s+(\S+)", data.decode("utf-8", "replace"))
            return [Mesh(_z_up(np.array(numbers, dtype=float).reshape(-1, 3, 3)))]
        if suffix == "obj" or re.search(r"^v\s+[-\d.]", head, re.M):
            return [_obj(data.decode("utf-8", "replace"))]
    except SeuratError:
        raise
    except Exception as exc:  # noqa: BLE001 - whatever a broken file raises is one answer
        raise SeuratError("invalid", f"The mesh could not be read: {type(exc).__name__}.", "Export it again as GLB or STL.") from None
    raise SeuratError("invalid", "Not a mesh Seurat reads.", "Use STL, OBJ, 3MF, GLB or glTF.")


def _stl(data: bytes) -> Mesh:
    rows = np.frombuffer(data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), offset=84)
    return Mesh(_z_up(rows["v"].astype(float)))


def _obj(text: str) -> Mesh:
    points, colours, faces = [], [], []
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "v":
            points.append([float(v) for v in parts[1:4]])
            colours.append([float(v) * 255 for v in parts[4:7]] if len(parts) >= 7 else None)
        elif parts[0] == "f":
            ids = [int(p.split("/")[0]) for p in parts[1:]]
            ids = [i - 1 if i > 0 else len(points) + i for i in ids]
            faces += [[ids[0], ids[k], ids[k + 1]] for k in range(1, len(ids) - 1)]
    f = np.array(faces, dtype=int)
    if not len(f):
        raise SeuratError("invalid", "The OBJ has no faces.")
    tint = None if any(c is None for c in colours) else np.array(colours)[f]
    return Mesh(np.array(points)[f], tint)


def _3mf(data: bytes) -> list[Mesh]:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        names = [n for n in z.namelist() if n.lower().endswith(".model")]
        if not names:
            raise SeuratError("invalid", "The file has no 3D model inside.")
        roots = [ElementTree.fromstring(z.read(n)) for n in names]
    tag = lambda e: e.tag.rsplit("}", 1)[-1]                                                                      # noqa: E731
    colours: dict[str, list[Any]] = {}
    objects: dict[str, tuple[Optional[Mesh], list[tuple[str, np.ndarray]]]] = {}
    items: list[tuple[str, np.ndarray]] = []

    def matrix(text: Optional[str]) -> np.ndarray:
        m = np.eye(4)
        if text:
            m[:, :3] = np.array([float(v) for v in text.split()]).reshape(4, 3)
        return m

    def rgb(value: str) -> list[int]:
        return [int(value.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)]

    for root in roots:
        for e in root.iter():
            if tag(e) in ("basematerials", "colorgroup"):
                colours[e.get("id", "")] = [rgb(c.get("displaycolor") or c.get("color") or "#beb6a8") for c in e]
            elif tag(e) == "object":
                vertices = [[float(v.get(k)) for k in "xyz"] for v in e.iter() if tag(v) == "vertex"]
                triangles = [t for t in e.iter() if tag(t) == "triangle"]
                parts = [(c.get("objectid", ""), matrix(c.get("transform"))) for c in e.iter() if tag(c) == "component"]
                mesh = None
                if triangles:
                    f = np.array([[int(t.get(k)) for k in ("v1", "v2", "v3")] for t in triangles])
                    mesh = Mesh(np.array(vertices)[f])
                    tint = []
                    for t in triangles:
                        group, at = colours.get(t.get("pid") or e.get("pid") or ""), int(t.get("p1") or e.get("pindex") or 0)
                        tint.append(group[at] if group and at < len(group) else None)
                    if any(tint):
                        mesh.colours = np.repeat(np.array([c or PLAIN for c in tint], dtype=float)[:, None], 3, axis=1)
                objects[e.get("id", "")] = (mesh, parts)
            elif tag(e) == "item":
                items.append((e.get("objectid", ""), matrix(e.get("transform"))))
    out: list[Mesh] = []

    def put(ident: str, m: np.ndarray, depth: int = 0) -> None:
        mesh, parts = objects.get(ident, (None, []))
        if mesh is not None:
            out.append(Mesh(_z_up(mesh.points @ m[:3, :3] + m[3, :3]), mesh.colours))
        for child, own in parts if depth < 8 else []:
            put(child, own @ m, depth + 1)

    for ident, m in items or [(k, np.eye(4)) for k in objects]:
        put(ident, m)
    return out


def _glb(data: bytes) -> list[Mesh]:
    at, doc, binary = 12, None, b""
    while at + 8 <= len(data):
        size, kind = struct.unpack("<II", data[at:at + 8])
        body = data[at + 8:at + 8 + size]
        if kind == 0x4E4F534A:
            doc = json.loads(body)
        elif kind == 0x004E4942 and not binary:
            binary = body
        at += 8 + size
    if doc is None:
        raise SeuratError("invalid", "The GLB has no scene.")
    return _gltf(doc, binary)


_PARTS = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def _gltf(doc: dict[str, Any], binary: bytes) -> list[Mesh]:
    if any(e in (doc.get("extensionsRequired") or []) for e in ("KHR_draco_mesh_compression", "EXT_meshopt_compression")):
        raise SeuratError("invalid", "The mesh is compressed.", "Export it again without compression.")

    def buffer(i: int) -> bytes:
        uri = doc["buffers"][i].get("uri")
        if not uri:
            return binary
        if not uri.startswith("data:"):
            raise SeuratError("invalid", "The glTF points to other files.", "Export it as GLB, in one file.")
        return base64.b64decode(uri.split(",", 1)[1])

    def view(i: int) -> tuple[bytes, int]:
        v = doc["bufferViews"][i]
        start = v.get("byteOffset", 0)
        return buffer(v["buffer"])[start:start + v["byteLength"]], v.get("byteStride", 0)

    def accessor(i: int) -> np.ndarray:
        a = doc["accessors"][i]
        kind, width = np.dtype(_PARTS[a["componentType"]]), _WIDTH[a["type"]]
        if "bufferView" not in a:
            return np.zeros((a["count"], width))
        raw, stride = view(a["bufferView"])
        stride = stride or kind.itemsize * width
        need = stride * (a["count"] - 1) + kind.itemsize * width
        block = np.frombuffer(raw, dtype=np.uint8, count=need, offset=a.get("byteOffset", 0))
        rows = np.lib.stride_tricks.as_strided(block, (a["count"], kind.itemsize * width), (stride, 1))
        values = np.frombuffer(rows.tobytes(), dtype=kind).reshape(a["count"], width).astype(float)
        return values / np.iinfo(kind).max if a.get("normalized") else values

    def picture(i: int) -> Optional[np.ndarray]:
        source = doc["textures"][i].get("source")
        if source is None:
            return None
        image = doc["images"][source]
        if "bufferView" in image:
            raw = view(image["bufferView"])[0]
        elif str(image.get("uri") or "").startswith("data:"):
            raw = base64.b64decode(image["uri"].split(",", 1)[1])
        else:
            return None
        picture = Image.open(io.BytesIO(raw)).convert("RGB")
        picture.thumbnail((1024, 1024))
        return np.asarray(picture)

    pictures: dict[int, Optional[np.ndarray]] = {}
    out: list[Mesh] = []

    def primitive(p: dict[str, Any], m: np.ndarray) -> None:
        if p.get("mode", 4) != 4 or "POSITION" not in p["attributes"]:
            return
        points = accessor(p["attributes"]["POSITION"]) @ m[:3, :3].T + m[:3, 3]
        ids = accessor(p["indices"]).astype(int).ravel() if "indices" in p else np.arange(len(points))
        f = ids[:len(ids) // 3 * 3].reshape(-1, 3)
        material = (doc.get("materials") or [{}])[p.get("material", 0)] if p.get("material") is not None and doc.get("materials") else {}
        look = material.get("pbrMetallicRoughness") or {}
        factor = np.array(look.get("baseColorFactor") or [1, 1, 1, 1], dtype=float)[:3]
        tint = np.ones((len(points), 3)) * factor
        if "COLOR_0" in p["attributes"]:
            tint = tint * accessor(p["attributes"]["COLOR_0"])[:, :3]
        plain = not material and "COLOR_0" not in p["attributes"]
        mesh = Mesh(points[f], None if plain else (np.clip(tint, 0, 1) ** (1 / 2.2) * 255)[f])
        texture = (look.get("baseColorTexture") or {})
        if "index" in texture and f"TEXCOORD_{texture.get('texCoord', 0)}" in p["attributes"]:
            i = texture["index"]
            if i not in pictures:
                pictures[i] = picture(i)
            if pictures[i] is not None:
                mesh.uv, mesh.texture = accessor(p["attributes"][f"TEXCOORD_{texture.get('texCoord', 0)}"])[f], pictures[i]
        out.append(mesh)

    def node(i: int, parent: np.ndarray, depth: int = 0) -> None:
        n = doc["nodes"][i]
        m = np.eye(4)
        if "matrix" in n:
            m = np.array(n["matrix"], dtype=float).reshape(4, 4).T
        else:
            x, y, z, w = n.get("rotation") or (0, 0, 0, 1)
            turn = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                             [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
            m[:3, :3] = turn * np.array(n.get("scale") or (1, 1, 1))
            m[:3, 3] = n.get("translation") or (0, 0, 0)
        m = parent @ m
        if "mesh" in n:
            for p in doc["meshes"][n["mesh"]]["primitives"]:
                primitive(p, m)
        for child in n.get("children") or [] if depth < 64 else []:
            node(child, m, depth + 1)

    scenes = doc.get("scenes") or []
    roots = scenes[doc.get("scene", 0)].get("nodes") if scenes else list(range(len(doc.get("nodes") or [])))
    for i in roots or []:
        node(i, np.eye(4))
    if not out:
        for mesh in doc.get("meshes") or []:
            for p in mesh["primitives"]:
                primitive(p, np.eye(4))
    return out


# ------------------------------------------------------------ into voxels
def _samples(size: np.ndarray, points: np.ndarray) -> Any:
    """Batches of (triangle numbers, barycentric weights) that leave no gap larger than half a voxel."""
    edges = np.stack([np.linalg.norm(points[:, (k + 1) % 3] - points[:, k], axis=1) for k in range(3)], axis=1).max(axis=1)
    steps = np.clip(np.ceil(edges / 0.45).astype(int), 1, 1200)
    for n in np.unique(steps):
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        keep = i + j <= n
        weights = np.stack([i[keep], j[keep], n - i[keep] - j[keep]], axis=1) / n
        which = np.flatnonzero(steps == n)
        batch = max(1, 3_000_000 // len(weights))
        for k in range(0, len(which), batch):
            yield which[k:k + batch], weights


def _inside(shell: np.ndarray) -> np.ndarray:
    """The empty cells no path from outside reaches."""
    free = np.pad(~shell, 1, constant_values=True)
    out = np.zeros_like(free)
    out[0], out[-1], out[:, 0], out[:, -1], out[:, :, 0], out[:, :, -1] = (True,) * 6
    count = -1
    while count != (now := int(out.sum())):
        count = now
        for axis in range(3):
            for flip in (False, True):
                a, f = (np.flip(np.moveaxis(v, axis, 0), 0) if flip else np.moveaxis(v, axis, 0) for v in (out, free))
                for k in range(1, len(a)):
                    a[k] |= a[k - 1] & f[k]
    return (free & ~out)[1:-1, 1:-1, 1:-1]


def _fill(grid: np.ndarray, inside: np.ndarray) -> None:
    """Give the inside the colour of the skin nearest to it, layer by layer."""
    while (left := inside & (grid == 0)).any():
        was = grid.copy()
        for axis in range(3):
            for step in (1, -1):
                near = np.roll(was, step, axis)
                take = left & (grid == 0) & (near > 0)
                grid[take] = near[take]


def voxelize(meshes: list[Mesh], model_id: str, name: str, *, side: int = 48, colors: int = 16, hollow: bool = False) -> VoxelModel:
    """The meshes together as a model whose longest side is ``side`` voxels, standing on the floor."""
    meshes = [m for m in meshes if len(m.points)]
    total = sum(len(m.points) for m in meshes)
    if not total:
        raise SeuratError("invalid", "The mesh is empty.")
    if total > MAX_TRIANGLES:
        raise SeuratError("too_big", f"The mesh has {total} triangles; the limit is {MAX_TRIANGLES}.", "Simplify it first.")
    everything = np.concatenate([m.points.reshape(-1, 3) for m in meshes])
    if not np.isfinite(everything).all():
        raise SeuratError("invalid", "The mesh has points that are not numbers.")
    low, high = everything.min(axis=0), everything.max(axis=0)
    scale = side / max(float((high - low).max()), 1e-9)
    size = np.clip(np.ceil((high - low) * scale - 1e-6).astype(int), 1, 256)
    cells = int(np.prod(size))
    hits, tint = np.zeros(cells), np.zeros((cells, 3))
    for m in meshes:
        points = (m.points - low) * scale
        # a face lying between two voxels belongs to the one inside: every triangle a hair smaller and a hair deeper
        middle = points.mean(axis=1, keepdims=True)
        normal = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
        points = middle + (points - middle) * 0.999 - (normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12))[:, None] * 0.02
        for which, w in _samples(size, points):
            at = np.clip(np.floor(np.einsum("sk,tkc->tsc", w, points[which])).astype(int), 0, size - 1).reshape(-1, 3)
            flat = np.ravel_multi_index(tuple(at.T), tuple(size))
            colour = np.einsum("sk,tkc->tsc", w, m.colours[which]).reshape(-1, 3) if m.colours is not None else np.full((len(at), 3), PLAIN, dtype=float)
            if m.texture is not None and m.uv is not None:
                uv = np.einsum("sk,tkc->tsc", w, m.uv[which]).reshape(-1, 2) % 1.0
                h, wide = m.texture.shape[:2]
                colour = m.texture[np.minimum((uv[:, 1] * h).astype(int), h - 1), np.minimum((uv[:, 0] * wide).astype(int), wide - 1)] * (colour / 255.0)
            hits += np.bincount(flat, minlength=cells)
            for c in range(3):
                tint[:, c] += np.bincount(flat, weights=colour[:, c], minlength=cells)
    shell = hits > 0
    shown = np.clip(tint[shell] / hits[shell][:, None], 0, 255).astype(np.uint8)
    strip = Image.fromarray(shown[None], "RGB").quantize(colors=max(2, min(colors, 64)), method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    index = np.asarray(strip)[0]
    used, index = np.unique(index, return_inverse=True)
    rgb = np.array(strip.getpalette()[:768]).reshape(-1, 3)[used]
    grid = np.zeros(cells, dtype=np.uint8)
    grid[shell] = index + 1
    grid = grid.reshape(tuple(size))
    if not hollow:
        _fill(grid, _inside(grid > 0))
    model = VoxelModel.empty(model_id, name, [int(v) for v in size], ["#%02x%02x%02x" % tuple(int(v) for v in c) for c in rgb])
    model.grid = grid
    model.source = {"kind": "imported", "format": "mesh", "triangles": total}
    return model
