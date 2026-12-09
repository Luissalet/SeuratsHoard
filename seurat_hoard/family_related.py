"""Family address and "Related across the family" for a voxel model.

A model is ``hoard://seurat/model/<id>`` and the studio opens it at ``/#/model/<id>`` (``x-family.open`` in
``faustus-plugin.json``). On top of the shared routes (:func:`fam_related.install_fastapi`) this app keeps three rules:

* **The question is built here, from the stored model**: its name and nothing else, never what the page sends.
  ``title`` and ``text`` from the browser are ignored, and no reference picture, prompt or model answer travels.
* **A URI that names no model of this app, or a model that still has the default name, asks nothing**
  (``reason: no_query``): an untitled model has nothing to be related to.
* **The scope is imposed**: models live in the personal sphere, whatever the page's ``scope`` parameter says, and
  this app's own items are left out.
"""

from __future__ import annotations

import asyncio
import re
from typing import Any, Callable, Optional
from urllib.parse import quote, unquote

from .hoard_link import fam_related

APP = "seurat"
SCOPE = {"sphere": "personal"}
URI_PREFIX = "hoard://seurat/model/"
OPEN_PATH = "/#/model/{id}"
TITLE_CHARS = 120
ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
UNTITLED = frozenset({"sin titulo", "sin t\u00edtulo", "untitled", "modelo", "model"})


def model_uri(model_id: Any) -> str:
    return URI_PREFIX + quote(str(model_id), safe="")


def model_id_of(uri: Any) -> Optional[str]:
    text = str(uri or "").strip().split("#", 1)[0]
    if not text.startswith(URI_PREFIX):
        return None
    ident = unquote(text[len(URI_PREFIX):]).strip()
    return ident if ID_RE.match(ident) else None


def _clip(value: Any, limit: int) -> str:
    return " ".join(str(value or "").split())[:limit].rstrip()


def question_for(lookup: Callable[[str], Any], uri: Any) -> dict[str, Any]:
    """``{"uri", "title", "text"}`` asked for this model: its name. Nothing for an unknown or untitled one."""
    ident = model_id_of(uri)
    model = None
    if ident:
        try:
            model = lookup(ident)
        except Exception:  # noqa: BLE001 - an unknown id asks nothing
            model = None
    name = _clip(getattr(model, "name", None), TITLE_CHARS)
    if model is None or not name or name.casefold() in UNTITLED:
        return {"uri": None, "title": None, "text": None}
    return {"uri": model_uri(getattr(model, "id", ident)), "title": name, "text": None}


def install(app: Any) -> dict[str, Any]:
    """The shared routes (open, element) plus this app's own ``GET /api/family/related`` ahead of the shared one."""
    from starlette.responses import JSONResponse

    installed = fam_related.install_fastapi(app, scope=SCOPE, exclude_app=APP)

    async def related_route(request: Any) -> Any:
        q = request.query_params
        try:
            limit = int(q.get("limit") or fam_related.DEFAULT_LIMIT)
        except ValueError:
            limit = fam_related.DEFAULT_LIMIT
        store = request.app.state.services.store
        asked = await asyncio.to_thread(question_for, store.get, q.get("uri"))
        body = await asyncio.to_thread(fam_related.related, uri=asked["uri"], title=asked["title"], text=asked["text"],
                                       scope=SCOPE, exclude_app=APP, limit=limit)
        return JSONResponse(body, headers={"Cache-Control": "no-store"})

    routes = app.router.routes
    before = len(routes)
    app.add_route(fam_related.RELATED_PATH, related_route, methods=["GET"], include_in_schema=False)
    ours = routes[before:]
    del routes[before:]
    routes[0:0] = ours                  # ahead of the shared route of the same path (and of the SPA catch-all)
    return {**installed, "question": "model name", "scope": SCOPE}