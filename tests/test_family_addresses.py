"""A model's family address: the manifest patterns checked by the Hub's own resolver, the page route that opens a
model by id, and "Related across the family" asking a minimal, scoped question. The memory is a fake (no hub)."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from seurat_hoard import family_related
from seurat_hoard.hoard_link import fam_related

from .test_app import app_client  # noqa: F401 - the app fixture

ROOT = Path(__file__).resolve().parent.parent
HUB = Path(os.environ.get("HOARD_HUB_DIR") or ROOT.parent / "Hoard Hub")

# (uri, locator, path expected under the app's address)
CASES = [
    ("hoard://seurat/model/ab12cd34ef", None, "/#/model/ab12cd34ef"),
    ("hoard://seurat/export/ab12cd34ef", None, "/#/export/ab12cd34ef"),
    ("hoard://seurat/export/ab12cd34ef/glb", None, "/#/export/ab12cd34ef/glb"),
    ("hoard://seurat/reference/ref1", None, "/#/reference/ref1"),
    ("hoard://seurat/reference/ref1", "frames", "/#/reference/ref1/frames"),
    ("hoard://seurat/version/ab12cd34ef/123", None, "/#/version/ab12cd34ef/123"),
    ("hoard://seurat/generation/gen1", None, "/#/generation/gen1"),
    ("hoard://seurat/round/gen1/0", None, "/#/round/gen1/0"),
    ("hoard://seurat/model/ab12cd34ef#anything", None, "/#/model/ab12cd34ef"),
]
NOT_LINKED = ["hoard://seurat/palette/p1", "hoard://seurat/model/a/b"]

RESOLVER = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
from hoard_link.hub.open_uri import declared_patterns, resolve
data = json.loads(sys.stdin.read())
family = data["manifest"].get("x-family") or {}
patterns, errors = declared_patterns(family)
apps = [{"id": data["manifest"]["id"], "name": data["manifest"]["name"], "url": "http://app.test", "state": "running",
         "launchable": True, "family": family}]
print(json.dumps({"patterns": len(patterns), "errors": errors,
                  "results": [resolve(c[0], c[1], apps) for c in data["cases"]]}))
"""


def _manifest() -> dict:
    return json.loads((ROOT / "faustus-plugin.json").read_text(encoding="utf-8"))


def _hub_resolve(tmp_path: Path, cases: list) -> dict:
    python = next((HUB / rel for rel in (".venv/Scripts/python.exe", ".venv/bin/python", "venv/Scripts/python.exe",
                                         "venv/bin/python") if (HUB / rel).is_file()), None)
    if python is None or not (HUB / "hoard_link" / "hub" / "open_uri.py").is_file():
        pytest.skip("the Hub repository (with its venv) is not next to this one; set HOARD_HUB_DIR")
    script = tmp_path / "resolve_with_hub.py"
    script.write_text(RESOLVER, encoding="utf-8")
    out = subprocess.run([str(python), str(script), str(HUB)], input=json.dumps({"manifest": _manifest(), "cases": cases}),
                         capture_output=True, text=True, timeout=120, cwd=str(tmp_path))
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


def hit(uri, title, scope=None):
    return {"uri": uri, "title": title, "kind": uri.split("/")[3], "by_app": uri.split("/")[2], "snippet": "An invented passage",
            "scope": scope or {"sphere": "personal", "project": None, "world": None}, "score": 0.5, "source": {}}


@pytest.fixture
def memory(monkeypatch):
    """Replaces the central memory: records each recall and answers invented hits."""
    calls = []
    hits = [hit("hoard://links/link/l1", "Sprite sheet notes for an invented house"),
            hit("hoard://seurat/model/other", "Another project of this app"),
            hit("hoard://talos/minutes/m1", "Work meeting", scope={"sphere": "work"})]

    def recall(query, scope=None, **kw):
        calls.append({"query": query, "scope": scope, **kw})
        return {"ok": True, "result": {"hits": hits}}

    monkeypatch.setattr(fam_related._know, "recall", recall)
    monkeypatch.setattr(fam_related, "_apps", lambda timeout: {"links": {"name": "Links Hoard", "url": "http://127.0.0.1:9"}})
    fam_related.forget()
    yield calls
    fam_related.forget()


def test_open_patterns_are_valid_for_the_hub(tmp_path):
    declared = _manifest()["x-family"]["open"]
    answer = _hub_resolve(tmp_path, [])
    assert answer["errors"] == [] and answer["patterns"] == len(declared) == len(CASES) - 1
    assert declared[0] == {"uri": family_related.URI_PREFIX + "{id}", "path": family_related.OPEN_PATH}


def test_each_uri_opens_the_exact_page(tmp_path):
    answer = _hub_resolve(tmp_path, [[u, loc] for u, loc, _ in CASES] + [[u, None] for u in NOT_LINKED])
    results = answer["results"]
    for (uri, locator, path), res in zip(CASES, results):
        assert res["ok"] and res["exact"], (uri, res)
        assert res["url"] == "http://app.test" + path, (uri, locator, res["url"])
    for uri, res in zip(NOT_LINKED, results[len(CASES):]):
        assert res["exact"] is False and res["url"] == "http://app.test/", uri


def test_the_route_exists_in_the_interface(app_client):
    c, _, _ = app_client
    page = c.get("/")
    assert page.status_code == 200 and '<hoard-related id="related"' in page.text
    assert page.text.index('id="related"') < page.text.index('class="side"')
    for script in ("related", "uri-links"):
        response = c.get(f"/api/family/{script}.js")
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("application/javascript")
        assert "customElements.define" in response.text
    model = c.post("/api/models", json={"name": "Casa inventada", "size": [8, 8, 8]}).json()
    ident = model["id"]
    assert family_related.ID_RE.fullmatch(ident)
    assert c.get(f"/api/models/{ident}").json()["uri"] == f"hoard://seurat/model/{ident}"
    assert c.get("/api/models").json()["models"][0]["uri"] == f"hoard://seurat/model/{ident}"
    c.put(f"/api/models/{ident}", json={"name": "Casa de ensayo"})
    [version] = c.get(f"/api/models/{ident}/versions").json()["versions"]
    assert version["uri"] == f"hoard://seurat/version/{ident}/{version['version']}"


def test_manifest_addresses_stand_alone():
    declared = _manifest()["x-family"]["open"]
    assert {row["path"].split("/")[2] for row in declared} == {
        "model", "reference", "version", "generation", "round", "export",
    }
    assert len({(row["uri"], row.get("locator")) for row in declared}) == len(declared)


def test_related_asks_the_model_name_in_the_personal_scope(app_client, memory):
    c, _, _ = app_client
    model = c.post("/api/models", json={"name": "casa inventada", "size": [8, 8, 8]}).json()
    uri = family_related.model_uri(model["id"])
    r = c.get("/api/family/related", params={"uri": uri, "title": "Page title ignored", "scope": "work",
                                             "text": "secret words from the page"})
    body = r.json()
    assert r.status_code == 200 and body["ok"] is True and r.headers["cache-control"] == "no-store"
    [asked] = memory
    assert asked["query"] == "casa inventada"
    assert asked["scope"] == {"sphere": "personal"}
    assert asked["timeout_s"] == family_related.RELATED_TIMEOUT_S
    assert [item["uri"] for item in body["items"]] == ["hoard://links/link/l1"]     # no own items, no other sphere


def test_an_unknown_or_untitled_model_asks_nothing(app_client, memory):
    c, _, _ = app_client
    untitled = c.post("/api/models", json={"name": "Sin t\u00edtulo", "size": [8, 8, 8]}).json()
    for uri in ("hoard://seurat/model/nope", "hoard://seurat/model/..%2Fx", "hoard://links/link/l1", "",
                family_related.model_uri(untitled["id"])):
        body = c.get("/api/family/related", params={"uri": uri, "title": "A page title", "text": "page text"}).json()
        assert body["reason"] == "no_query" and body["items"] == []
    assert memory == []

@pytest.mark.parametrize("value", ["", "javascript:void(0)", "https://fixtures.invalid/item", "//localhost/item",
                                 "http://localhost@fixtures.invalid/item", "http://localhost:invalid"])
def test_nonlocal_related_links_are_ignored(value):
    assert not family_related.local_url(value)


def test_related_strips_foreign_destinations(app_client, memory, monkeypatch):
    c, _, _ = app_client
    monkeypatch.setattr(fam_related, "_apps", lambda timeout: {
        "links": {"name": "Fixture", "url": "https://fixtures.invalid/item"},
    })
    model = c.post("/api/models", json={"name": "Invented house", "size": [8, 8, 8]}).json()
    response = c.get("/api/family/related", params={"uri": family_related.model_uri(model["id"])})
    assert response.json()["apps"] == [{"app": "links", "name": "Fixture", "url": "", "count": 1}]


def test_unavailable_memory_is_distinct_from_no_matches(app_client, monkeypatch):
    c, _, _ = app_client
    fam_related.forget()
    model = c.post("/api/models", json={"name": "Invented castle", "size": [8, 8, 8]}).json()
    params = {"uri": family_related.model_uri(model["id"])}
    monkeypatch.setattr(fam_related._know, "recall", lambda *a, **k: {"ok": False, "error": {"kind": "timeout"}})
    failed = c.get("/api/family/related", params=params).json()
    assert failed["ok"] is False
    fam_related.forget()
    monkeypatch.setattr(fam_related._know, "recall", lambda *a, **k: {"ok": True, "result": {"hits": []}})
    monkeypatch.setattr(fam_related, "_apps", lambda timeout: {})
    empty = c.get("/api/family/related", params=params).json()
    assert empty["ok"] is True and empty["items"] == []
    fam_related.forget()
