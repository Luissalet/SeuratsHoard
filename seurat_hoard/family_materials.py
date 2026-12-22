"""What the studio gives to the other apps: voxel models (as a mesh or a picture) and reference pictures. What it takes is in the
manifest, under ``x-family.materials``."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from .errors import SeuratError
from .hoard_link import fam_materials as fm

if TYPE_CHECKING:  # pragma: no cover
    from .services import Services

FILES = {"mesh/glb": "glb", "mesh/stl": "stl", "mesh/vox": "vox", "image/png": "png"}
PICTURES = {"png": "image/png", "jpg": "image/jpeg", "gif": "image/gif", "webp": "image/webp"}
SHOWN = {"lit": "con luz", "front": "de frente", "left": "de lado", "back": "por detrás", "top": "desde arriba"}


def _revision(row: dict[str, Any]) -> str:
    return "r-" + hashlib.sha1(json.dumps([row.get("name"), row.get("updated")]).encode()).hexdigest()[:12]


def install(app: Any) -> None:
    def svc() -> "Services":
        return app.state.services

    def things(q: fm.Query) -> list[dict[str, Any]]:
        out = []
        if not q.kinds or "model" in q.kinds:
            for m in svc().store.list_models():
                if q.id and m["id"] != q.id:
                    continue
                size = " × ".join(str(v) for v in m["size"] or [])
                out.append(fm.thing("model", m["id"], m["name"], updated=m["updated"], created=m["created"], revision=_revision(m),
                                    summary=f"{m['count']} vóxeles, {size}", **({} if m["count"] else {"formats": []})))
        if not q.kinds or "reference" in q.kinds:
            for r in svc().store.references():
                if q.id and r["id"] != q.id:
                    continue
                out.append(fm.thing("reference", r["id"], r["name"], updated=r["added"], created=r["added"], revision=r["id"],
                                    summary=f"{r['width']} × {r['height']} px", formats=[PICTURES.get(Path(r["file"]).suffix[1:], "image/png")]))
        return out

    def written(model_id: str, fmt: str, view: str = "iso", size: Optional[int] = None) -> str:
        """An export kept by revision, so that asking twice makes it once."""
        from .agent_tools import export_model
        m = svc().store.get(model_id)
        folder = svc().config.data_dir / "exports" / "family" / hashlib.sha1(f"{model_id}{m.updated}".encode()).hexdigest()[:16] / f"{fmt}-{view}-{size or 0}"
        if folder.is_dir():
            for path in folder.iterdir():
                return str(path)
        data, filename = export_model(svc(), model_id, fmt, view, size)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / filename).write_bytes(data)
        return str(folder / filename)

    def preview(ref: fm.Ref) -> Any:
        try:
            if ref.kind == "reference":
                r = svc().store.reference(ref.id)
                return [fm.image(str(svc().store.reference_path(ref.id)), alt=r["name"], width=r["width"], height=r["height"])]
            m = svc().store.get(ref.id)
        except SeuratError:
            return None
        if not m.count:
            return [fm.text("Modelo vacío")]
        pictures = [fm.image(written(ref.id, "png", v, 640 if v == "lit" else None), alt=f"{m.name}, {t}") for v, t in SHOWN.items()]
        lo, hi = m.bounds() or ([0, 0, 0], [0, 0, 0])
        w, h, d = (round((b - a + 1) * svc().settings["voxel_mm"], 1) for a, b in zip(lo, hi))
        used = sorted(m.colors_used().items(), key=lambda kv: -kv[1])
        return [fm.gallery(pictures, total=len(pictures)), fm.mesh(written(ref.id, "glb"), size_mm=[w, d, h], image=written(ref.id, "png", "lit", 640)),
                fm.colors([{"name": m.palette[i - 1], "value": m.palette[i - 1]} for i, _ in used if i <= len(m.palette)][:12])]

    def material(ref: fm.Ref, type: str) -> Any:
        try:
            if ref.kind == "reference":
                return fm.file(str(svc().store.reference_path(ref.id)))
            m = svc().store.get(ref.id)
        except SeuratError:
            return None
        if not m.count:
            raise SeuratError("invalid", "The model is empty.")
        fmt = FILES[type]
        return fm.file(written(ref.id, fmt, *(("lit", 1024) if fmt == "png" else ())), type, title=m.name)

    fm.install_fastapi(app, "seurat", things=things, preview=preview, material=material)
