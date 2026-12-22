"""What an agent changes in a voxel model, kept apart until the person keeps or discards each change.

The voxels of a call are split into **zones**: for operations, what each one leaves behind (the last to touch a voxel owns it); for a
program or a restored version, the pieces that touch each other. A zone is a set of voxels with the colours they had and the ones they
would get. It lives in ``<data>/proposals/zones/<key>.npz`` and its place is ``zones/<key>``. The zones of a proposal never overlap, so
each one can be kept, discarded or undone on its own. Name, palette colours and the program are changes of their own."""

from __future__ import annotations

import base64
import contextlib
import contextvars
import functools
import hashlib
import io
import re
import time
import zlib
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Optional

import numpy as np

from . import APP_ID
from .errors import SeuratError
from .hoard_link import fam_proposals
from .hoard_link.atomic import write_bytes_atomic
from .voxels import VoxelModel, apply_ops, norm_hex

if TYPE_CHECKING:  # pragma: no cover
    from .services import Services

MISSING = fam_proposals.MISSING
CHUNK = 16
MAX_ZONES = 14                 # the pieces of a program: the biggest ones, and one more with the crumbs
OPS_APART = 24                 # more operations than this without a label are shown by pieces
ZONE_DAYS = 120
READS = ("model_get", "model_list", "model_look", "model_sprite_match")
WRITES = ("model_ops", "model_program", "model_palette", "model_rename", "model_restore", "model_parts_adjust", "model_from_parts")
CREATES = {name: "model" for name in ("model_create", "model_duplicate", "model_import_vox", "model_import_mesh", "build_from_image",
                                      "model_compose")}
KINDS = {"add": "Añade", "take": "Quita", "paint": "Repinta", "change": "Cambia"}
SPOTS = {"top": "arriba", "bottom": "abajo", "left": "a la izquierda", "right": "a la derecha", "front": "delante", "back": "detrás"}
_call: contextvars.ContextVar[Optional[dict[str, Any]]] = contextvars.ContextVar("seurat_proposal_call", default=None)
_wanted: contextvars.ContextVar[tuple[str, ...]] = contextvars.ContextVar("seurat_zones_in_document", default=())


# ------------------------------------------------------------ zones
def _mark(colours: np.ndarray) -> str:
    return hashlib.sha256(colours.astype(np.uint8).tobytes()).hexdigest()[:6]


def describe(colours: np.ndarray, palette: list[str]) -> str:
    """The content of a zone in words that are always the same for the same colours."""
    values, counts = np.unique(colours[colours > 0], return_counts=True)
    order = np.argsort(-counts, kind="stable")
    shown = [f"{palette[int(values[i]) - 1] if int(values[i]) <= len(palette) else '#808080'} × {int(counts[i])}" for i in order[:4]]
    more = f" +{len(order) - 4}" if len(order) > 4 else ""
    return (", ".join(shown) + more if shown else "0") + f" ({_mark(colours)})"


class Zones:
    def __init__(self, data_dir: Path):
        self.dir = Path(data_dir) / "proposals" / "zones"
        self._cached = functools.lru_cache(maxsize=512)(self._read)

    def write(self, model_id: str, at: np.ndarray, before: np.ndarray, after: np.ndarray, palette: list[str], label: str = "", op: str = "") -> str:
        at, before, after = at.astype(np.int16), before.astype(np.uint8), after.astype(np.uint8)
        key = hashlib.sha256(b"|".join([model_id.encode(), at.tobytes(), before.tobytes(), after.tobytes()])).hexdigest()[:20]
        path = self.dir / f"{key}.npz"
        if not path.is_file():
            out = io.BytesIO()
            np.savez_compressed(out, at=at, before=before, after=after, palette=np.array(palette), label=np.array(label), op=np.array(op))
            self.dir.mkdir(parents=True, exist_ok=True)
            write_bytes_atomic(path, out.getvalue())
        return key

    def _read(self, key: str) -> dict[str, Any]:
        with np.load(self.dir / f"{key}.npz", allow_pickle=False) as z:
            return {"at": z["at"].astype(np.int64), "before": z["before"], "after": z["after"], "palette": [str(c) for c in z["palette"]],
                    "label": str(z["label"]), "op": str(z["op"])}

    def get(self, key: str) -> Optional[dict[str, Any]]:
        if not re.fullmatch(r"[0-9a-f]{20}", str(key or "")) or not (self.dir / f"{key}.npz").is_file():
            return None
        return self._cached(key)

    def prune(self) -> None:
        with contextlib.suppress(OSError):
            for f in self.dir.glob("*.npz"):
                if time.time() - f.stat().st_mtime > ZONE_DAYS * 86400:
                    f.unlink(missing_ok=True)


def kind_of(before: np.ndarray, after: np.ndarray) -> str:
    if not before.any():
        return "add"
    if not after.any():
        return "take"
    return "paint" if before.all() and after.all() else "change"


def spots(at: np.ndarray, size: Iterable[int]) -> list[str]:
    """Where a zone is in the model, in at most two words; nothing when it is all over it."""
    size = np.array(list(size), dtype=float)
    span = (at.max(axis=0) - at.min(axis=0) + 1) / size
    middle = (at.mean(axis=0) + 0.5) / size
    out = []
    for axis, low, high in ((1, "bottom", "top"), (0, "left", "right"), (2, "back", "front")):
        if span[axis] < 0.7 and abs(middle[axis] - 0.5) > 0.16:
            out.append((abs(middle[axis] - 0.5), high if middle[axis] > 0.5 else low))
    return [name for _, name in sorted(out, reverse=True)[:2]]


def label_of(zone: dict[str, Any], size: Iterable[int]) -> str:
    if zone["label"]:
        return zone["label"]
    where = [SPOTS[s] for s in spots(zone["at"], size)]
    n = len(zone["at"])
    return f"{KINDS[kind_of(zone['before'], zone['after'])]} {n} {'vóxel' if n == 1 else 'vóxeles'}" + "".join(f", {w}" for w in where)


def pieces(at: np.ndarray, before: np.ndarray, after: np.ndarray, limit: int = MAX_ZONES) -> list[np.ndarray]:
    """The voxels of a change by pieces that touch (what is added, taken and painted apart), biggest first; crumbs together at the end."""
    kinds = np.where(before == 0, 0, np.where(after == 0, 1, 2))
    points = at.tolist()
    index = {tuple(p): i for i, p in enumerate(points)}
    seen = np.zeros(len(at), dtype=bool)
    around = [(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if (x, y, z) != (0, 0, 0)]
    found: list[list[int]] = []
    for i in range(len(at)):
        if seen[i]:
            continue
        seen[i] = True
        group, stack = [i], [i]
        while stack:
            x, y, z = points[stack.pop()]
            for dx, dy, dz in around:
                j = index.get((x + dx, y + dy, z + dz))
                if j is not None and not seen[j] and kinds[j] == kinds[i]:
                    seen[j] = True
                    group.append(j)
                    stack.append(j)
        found.append(group)
    found.sort(key=len, reverse=True)
    big = [g for g in found[:limit] if len(g) >= max(3, len(at) * 0.004)] or found[:1]
    crumbs = [i for g in found[len(big):] for i in g]
    return [np.array(g) for g in big] + ([np.array(crumbs)] if crumbs else [])


# ------------------------------------------------------------ the model as a document
def _pack(values: np.ndarray) -> str:
    return base64.b64encode(zlib.compress(values.astype(np.uint8).tobytes(), 6)).decode()


def _corners(size: Iterable[int]) -> Iterable[tuple[str, tuple[slice, slice, slice]]]:
    sx, sy, sz = size
    for x in range(0, sx, CHUNK):
        for y in range(0, sy, CHUNK):
            for z in range(0, sz, CHUNK):
                yield f"{x // CHUNK}-{y // CHUNK}-{z // CHUNK}", (slice(x, min(x + CHUNK, sx)), slice(y, min(y + CHUNK, sy)), slice(z, min(z + CHUNK, sz)))


def load(svc: "Services", ident: str) -> Any:
    try:
        m = svc.store.get(ident)
    except SeuratError as exc:
        if exc.code == "not_found":
            return None
        raise
    doc = {"name": m.name, "size": m.size, "palette": {str(i): c for i, c in enumerate(m.palette, 1)}, "program": str((m.source or {}).get("program") or ""),
           "chunks": {key: _pack(m.grid[cut]) for key, cut in _corners(m.size) if m.grid[cut].any()}}
    zones = {key: _zone_now(svc, m, key) for key in _wanted.get()}
    if zones:
        doc["zones"] = {k: v for k, v in zones.items() if v is not MISSING}
    return doc


def _zone_now(svc: "Services", m: VoxelModel, key: str) -> Any:
    zone = svc.zones.get(key)
    if zone is None or (zone["at"].max(axis=0) >= np.array(m.size)).any():
        return MISSING
    return describe(m.grid[tuple(zone["at"].T)], zone["palette"])


def read(svc: "Services", ref: fam_proposals.Ref) -> Any:
    if ref.parts[0] == "zones" and len(ref.parts) == 2:
        try:
            return _zone_now(svc, svc.store.get(ref.id), ref.parts[1])
        except SeuratError:
            return MISSING
    return fam_proposals.walk(load(svc, ref.id), ref.parts)


def _model_from(ident: str, doc: dict[str, Any]) -> VoxelModel:
    palette = [c for _, c in sorted((doc.get("palette") or {}).items(), key=lambda kv: int(kv[0]))]
    m = VoxelModel.empty(ident, str(doc.get("name") or "Sin título"), doc.get("size") or [32, 32, 32], palette)
    for key, cut in _corners(m.size):
        if key in (doc.get("chunks") or {}):
            _unpack(m, cut, doc["chunks"][key])
    if doc.get("program"):
        m.source = {"program": doc["program"]}
    return m


def _unpack(m: VoxelModel, cut: tuple[slice, slice, slice], value: Any) -> None:
    m.grid[cut] = 0 if value is MISSING else np.frombuffer(zlib.decompress(base64.b64decode(value)), dtype=np.uint8).reshape(m.grid[cut].shape)


def apply(svc: "Services", ref: fam_proposals.Ref, value: Any) -> Any:
    if not ref.parts:
        if value is MISSING:
            svc.store.delete(ref.id)
        else:
            svc.store.save(_model_from(ref.id, value), version_note="back")
        return None
    m = svc.store.get(ref.id)
    head, rest = ref.parts[0], ref.parts[1:]
    if head == "zones":
        zone = svc.zones.get(rest[0])
        if zone is None:
            raise SeuratError("not_found", "The voxels of that change are not there any more.")
        mark = re.search(r"\(([0-9a-f]{6})\)$", str(value or ""))
        m.grid[tuple(zone["at"].T)] = zone["after"] if mark and mark.group(1) == _mark(zone["after"]) else zone["before"]
    elif head == "chunks":
        cut = dict(_corners(m.size)).get(rest[0])
        if cut is None:
            raise SeuratError("conflict", "The model has another size now.")
        _unpack(m, cut, value)
    elif head == "palette":
        i = int(rest[0])
        if value is MISSING:
            if i == len(m.palette) and not (m.grid == i).any():
                m.palette = m.palette[:-1]
        else:
            m.palette = [*m.palette, *["#808080"] * (i - len(m.palette))]
            m.palette[i - 1] = norm_hex(value)
    elif head == "name":
        m.name = str(value)[:120]
    elif head == "program":
        m.source = {**(m.source or {}), "program": "" if value is MISSING else str(value)}
    elif head == "size":
        m.resize(value, "bottom-center")
    svc.store.save(m, version_note="change")
    return None


def _label(doc: Any, path: str) -> str:
    parts = fam_proposals.split_path(path)
    if not parts:
        return str((doc or {}).get("name") or "")
    if len(parts) > 1 and parts[0] in ("palette", "chunks"):
        return ("Color " if parts[0] == "palette" else "Bloque ") + parts[1]
    return {"name": "Nombre", "size": "Tamaño", "program": "Programa que lo construye"}.get(parts[0], "Vóxeles")


# ------------------------------------------------------------ what a call changes
class ModelProposals(fam_proposals.Proposals):
    """The common proposals, that also remember which one a call belongs to while it is being worked out."""

    def plan(self, name: str, arguments: dict[str, Any], *, write: bool, agent: str = "", session: str = "", mode: str = "", proposal: str = "",
             reason: str = "") -> Any:
        about = {"agent": agent, "session": session, "proposal": str(arguments.get("_proposal") or proposal or "")}
        answer = super().plan(name, arguments, write=write, agent=agent, session=session, mode=mode, proposal=proposal, reason=reason)
        if answer is None or not write:
            return answer

        def inside() -> Any:
            tokens = _call.set(about), _wanted.set(())
            try:
                return answer()
            finally:
                _call.reset(tokens[0])
                _wanted.reset(tokens[1])
        return inside

    def waiting(self, uri: str) -> list[dict[str, Any]]:
        """The pending changes this call works on top of: those of its own proposal about this model."""
        about = _call.get() or {}
        for row in self.list(uri=uri, status=["open", "ready"], limit=20)["proposals"]:
            mine = row["agent"] == about.get("agent", "")[:80] and row["session"] == about.get("session", "")[:120]
            if row["id"] == about.get("proposal") or (not about.get("proposal") and mine):
                return [c for c in self.get(row["id"], check=False)["changes"] if c["status"] in ("pending", "stale") and c["op"] != "call"]
        return []


def _steps(svc: "Services", name: str, args: dict[str, Any], model_id: str) -> tuple[VoxelModel, VoxelModel, list[tuple[np.ndarray, str, str, str]]]:
    """Run the call on the model as it is in the branch: the model before, after, and the voxels it changes in groups (at, label, reason, op)."""
    from .agent_tools import call_tool
    start = svc.store.get(model_id)
    ops = [o for o in args.get("ops") or [] if isinstance(o, dict)] if name == "model_ops" else []
    named = [str(o.get("label") or "").strip()[:120] for o in ops]
    if ops and (any(named) or len(ops) <= OPS_APART):
        end = start.copy()
        owner = np.full(end.grid.shape, -1, dtype=np.int32)
        groups: list[tuple[str, str, str]] = []
        for op, label in zip(ops, named):
            was = end.grid.copy()
            apply_ops(end, [op], atomic=True)
            if not (label and groups and groups[-1][0] == label):       # consecutive operations with one label are one change
                groups.append((label, str(op.get("reason") or op.get("why") or "")[:300], str(op["op"])))
            owner[was != end.grid] = len(groups) - 1
        owner[start.grid == end.grid] = -1
        found = [(np.argwhere(owner == k), *groups[k]) for k in range(len(groups))]
        return start, end, [f for f in found if len(f[0])]
    call_tool(svc, name, args)
    end = svc.store.get(model_id)
    if end.size != start.size:
        return start, end, []
    at = np.argwhere(start.grid != end.grid)
    if not len(at):
        return start, end, []
    return start, end, [(at[group], "", "", name) for group in pieces(at, start.grid[tuple(at.T)], end.grid[tuple(at.T)])]


def changes_of(svc: "Services", proposals: ModelProposals, name: str, args: dict[str, Any]) -> Any:
    """The changes a call means, or None to leave it whole (it makes another model or gives this one another size)."""
    model_id = str(args.get("model_id") or args.get("into") or "")
    if name not in WRITES or not model_id or not svc.store.exists(model_id):
        return None
    uri = f"hoard://{APP_ID}/model/{model_id}"
    real, pending = svc.store.get(model_id), proposals.waiting(uri)
    with svc.store.rehearsal():
        for c in pending:
            apply(svc, fam_proposals.Ref(uri, "model", model_id, c["path"], c["op"], None, c), MISSING if c["op"] == "delete" else c["after"])
        start, end, groups = _steps(svc, name, args, model_id)
    if end.size != real.size:
        return None
    # what the call touches leaves the zones that were waiting: each voxel belongs to the last change that wants it
    touched = start.grid != end.grid
    for c in pending:
        parts = fam_proposals.split_path(c["path"])
        zone = svc.zones.get(parts[1]) if parts[0] == "zones" else None
        if zone is None:
            continue
        stays = ~touched[tuple(zone["at"].T)]
        if stays.all():
            continue
        if not stays.any():
            proposals._drop(c)
            continue
        rest = {**zone, "at": zone["at"][stays], "before": zone["before"][stays], "after": zone["after"][stays]}
        made = svc.zones.write(model_id, rest["at"], rest["before"], rest["after"], rest["palette"], rest["label"], rest["op"])
        proposals._save(c, path=f"zones/{made}", before=describe(rest["before"], rest["palette"]), after=describe(rest["after"], rest["palette"]),
                        label=label_of(rest, real.size))
    changes: list[dict[str, Any]] = []
    if end.name != start.name:
        changes.append({"path": "name", "after": end.name, "split": False})
    for i, colour in enumerate(end.palette, 1):
        if i > len(start.palette) or start.palette[i - 1] != colour:
            changes.append({"path": f"palette/{i}", "after": colour})
    keys = []
    for at, label, why, op in groups:
        before, after = real.grid[tuple(at.T)], end.grid[tuple(at.T)]
        differs = before != after
        if not differs.any():
            continue
        zone = {"at": at[differs], "before": before[differs], "after": after[differs], "label": label}
        key = svc.zones.write(model_id, zone["at"], zone["before"], zone["after"], end.palette, label, op)
        keys.append(key)
        changes.append({"path": f"zones/{key}", "after": describe(zone["after"], end.palette), "label": label_of(zone, real.size), **({"reason": why} if why else {})})
    was, now = str((start.source or {}).get("program") or ""), str((end.source or {}).get("program") or "")
    if now and now != was:
        changes.append({"path": "program", "after": now, "split": False})
    _wanted.set(tuple(keys))
    return {"uri": uri, "changes": changes}


def build(svc: "Services") -> ModelProposals:
    from .agent_tools import TOOLS, call_tool
    from .hoard_link import agentkit
    from .studio import TOOLS as STUDIO

    proposals = ModelProposals(svc.config.data_dir, app=APP_ID, ctx=lambda: svc, sandbox=lambda s: s.store.rehearsal())

    def needs(change: Any, waiting: Any) -> list[str]:
        parts = fam_proposals.split_path(str(change.get("path") or ""))
        zone = svc.zones.get(parts[1]) if len(parts) == 2 and parts[0] == "zones" else None
        used = {f"palette/{int(c)}" for c in np.unique(zone["after"]) if c} if zone else set()
        return [c["id"] for c in waiting if c["path"] in used]

    proposals.kind("model", load=load, apply=apply, read=read, label=_label, title=lambda s, i: s.store.get(i).name, needs=needs, whole=True,
                   url=lambda i, path: f"/#/model/{i}")
    names = {t.name for t in STUDIO}
    proposals.tools([*TOOLS, *STUDIO], rehearse=READS, creates=CREATES,
                    call=lambda s, name, args: agentkit.call_tool(STUDIO, s, name, args, cap=False) if name in names else call_tool(s, name, args),
                    propose=lambda s, name, args: changes_of(s, proposals, name, args),
                    things=lambda name, args, result: [f"hoard://{APP_ID}/model/{i}" for i in [str(args.get("model_id") or args.get("into") or "")] if i],
                    says=says)
    return proposals


def says(name: str, args: dict[str, Any]) -> str:
    size = " × ".join(str(v) for v in args.get("size") or [])
    turned = {"rotate_left": "Gira el modelo a la izquierda", "rotate_right": "Gira el modelo a la derecha", "trim": "Recorta los márgenes vacíos"}
    return {"model_resize": f"Cambia el tamaño a {size}", "model_delete": "Mueve el modelo a la papelera", "model_duplicate": "Hace una copia",
            "model_transform": turned.get(str(args.get("operation")), ""), "generate_start": "Genera una versión con el modelo de lenguaje",
            "model_compose": "Compone dos modelos en uno nuevo", "model_program": "Reconstruye el modelo con un programa"}.get(name, "")


def on_the_model(svc: "Services", proposal: dict[str, Any]) -> list[dict[str, Any]]:
    """The changes of a proposal for the editor; a zone carries its voxels flat: ``[x, y, z, before, after, ...]``."""
    out: list[dict[str, Any]] = []
    try:
        size = svc.store.get(str(proposal["uri"]).rsplit("/", 1)[-1]).size
    except SeuratError:
        return out
    for c in proposal["changes"]:
        parts = fam_proposals.split_path(c["path"])
        row = {k: c[k] for k in ("id", "n", "op", "path", "label", "reason", "status", "stale_reason", "undoable", "depends_on")}
        zone = svc.zones.get(parts[1]) if len(parts) == 2 and parts[0] == "zones" else None
        if zone is None:
            before, after = (c[k] if isinstance(c[k], (str, int, float)) else None for k in ("before", "after"))
            out.append({**row, "kind": parts[0] if parts else c["op"], "before": before, "after": after})
            continue
        colours = zone["after"] if zone["after"].any() else zone["before"]
        out.append({**row, "kind": kind_of(zone["before"], zone["after"]), "count": len(zone["at"]), "where": spots(zone["at"], size), "named": bool(zone["label"]),
                    "colours": [int(v) for v in np.unique(colours) if v][:6],
                    "voxels": np.concatenate([zone["at"], zone["before"][:, None], zone["after"][:, None]], axis=1).astype(int).ravel().tolist()})
    return out
