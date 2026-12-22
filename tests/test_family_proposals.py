"""An agent's changes to a model as a proposal: kept one by one, discarded, undone; nothing written before that."""

from __future__ import annotations

import numpy as np
import pytest

from .test_app import app_client  # noqa: F401 - the app over HTTP


@pytest.fixture
def studio(app_client):  # noqa: F811
    c, svc, _ = app_client

    def call(name, arguments, session="s1", **extra):
        r = c.post("/api/agent/call", json={"name": name, "arguments": arguments, **extra},
                   headers={"Authorization": f"Bearer {svc.token}", "X-Agent-Session": session, "X-Agent-Name": "tester"})
        body = r.json()
        assert r.status_code == 200, body
        return body.get("result", body)

    model = svc.create_model("Barca", [16, 16, 16], ["#112233", "#aabbcc", "#ff0000"])
    svc.apply(model.id, [{"op": "box", "from": [2, 0, 2], "to": [13, 3, 13], "c": 1}])
    return c, svc, call, model.id


def _grid(svc, model_id):
    return svc.store.get(model_id).grid


def test_each_operation_is_a_change_of_its_own(studio):
    c, svc, call, mid = studio
    before = _grid(svc, mid).copy()
    opened = call("proposal_open", {"uri": f"hoard://seurat/model/{mid}", "request": "Ponle un mástil y una bandera"})
    pid = (opened.get("proposal") or opened)["id"]
    out = call("model_ops", {"model_id": mid, "ops": [
        {"op": "line", "from": [8, 4, 8], "to": [8, 14, 8], "c": 2, "label": "Mástil", "reason": "Lo pidió"},
        {"op": "box", "from": [9, 11, 8], "to": [12, 14, 8], "c": 3, "label": "Bandera"},
        {"op": "box", "from": [2, 3, 2], "to": [13, 3, 2], "c": 0}]})
    assert out["proposal"]["applied"] is False and len(out["proposal"]["changes"]) == 3
    assert np.array_equal(_grid(svc, mid), before)                                            # nothing written yet
    assert call("model_get", {"model_id": mid})["count"] == int(np.count_nonzero(before)) + 11 + 16 - 12        # the agent sees its branch
    call("proposal_ready", {"proposal": pid, "summary": "Mástil y bandera"})

    shown = c.get(f"/api/models/{mid}/proposal").json()
    assert [x["label"] for x in shown["changes"]] == ["Mástil", "Bandera", "Quita 12 vóxeles, detrás, abajo"]
    assert [x["kind"] for x in shown["changes"]] == ["add", "add", "take"]
    assert len(shown["changes"][0]["voxels"]) == 11 * 5
    mast, flag, edge = (x["id"] for x in shown["changes"])

    r = c.post(f"/api/family/proposals/{pid}/decide", json={"keep": [mast, edge], "discard": [flag]}).json()
    assert set(r["kept"]) == {mast, edge} and r["discarded"] == [flag] and not r["stale"] and not r["failed"]
    now = _grid(svc, mid)
    assert (now[8, 4:15, 8] == 2).all() and not now[9:13, 11:15, 8].any() and not now[2:14, 3, 2].any()
    c.post(f"/api/family/proposals/{pid}/undo", json={"changes": [edge]})
    assert (_grid(svc, mid)[2:14, 3, 2] == 1).all() and _grid(svc, mid)[8, 10, 8] == 2


def test_a_later_change_takes_the_voxels_from_the_earlier_one(studio):
    c, svc, call, mid = studio
    pid = call("model_ops", {"model_id": mid, "ops": [{"op": "box", "from": [4, 4, 4], "to": [11, 7, 11], "c": 2, "label": "Cabina"}]}, mode="propose")["proposal"]["id"]
    call("model_ops", {"model_id": mid, "ops": [{"op": "box", "from": [4, 7, 4], "to": [11, 7, 11], "c": 3, "label": "Techo"}]}, mode="propose")
    changes = c.get(f"/api/models/{mid}/proposal").json()["changes"]
    assert [(x["label"], x["count"], x["status"]) for x in changes] == [("Cabina", 192, "pending"), ("Techo", 64, "pending")]
    assert c.post(f"/api/family/proposals/{pid}/decide", json={"keep": [changes[1]["id"]]}).json()["kept"] == [changes[1]["id"]]
    now = _grid(svc, mid)
    assert (now[4:12, 7, 4:12] == 3).all() and not now[4:12, 4:7, 4:12].any()
    # painting over everything that was waiting takes its place
    call("model_ops", {"model_id": mid, "ops": [{"op": "box", "from": [4, 4, 4], "to": [11, 6, 11], "c": 1, "label": "Otra cabina"}]}, mode="propose", proposal=pid)
    assert [x["label"] for x in c.get(f"/api/models/{mid}/proposal").json()["changes"] if x["status"] == "pending"] == ["Otra cabina"]


def test_colours_come_with_what_uses_them_and_an_edit_makes_it_stale(studio):
    c, svc, call, mid = studio
    pid = call("model_palette", {"model_id": mid, "set": {"4": "#00ff00"}}, mode="propose")["proposal"]["id"]
    call("model_ops", {"model_id": mid, "ops": [{"op": "voxel", "at": [0, 0, 0], "c": 4}]}, mode="propose", proposal=pid)
    colour, voxel = c.get(f"/api/models/{mid}/proposal").json()["changes"]
    assert colour["path"] == "palette/4" and colour["after"] == "#00ff00" and voxel["depends_on"] == [colour["id"]]
    svc.apply(mid, [{"op": "voxel", "at": [0, 0, 0], "c": 1}])                          # the person draws there meanwhile
    assert c.get(f"/api/models/{mid}/proposal").json()["changes"][1]["status"] == "stale"
    svc.apply(mid, [{"op": "voxel", "at": [0, 0, 0], "c": 0}])
    r = c.post(f"/api/family/proposals/{pid}/decide", json={"keep": [voxel["id"]]}).json()
    assert r["also_kept"] == [colour["id"]] and svc.store.get(mid).palette[3] == "#00ff00" and _grid(svc, mid)[0, 0, 0] == 4


def test_a_program_is_shown_by_pieces_and_another_size_is_one_call(studio):
    c, svc, call, mid = studio
    code = "PALETTE = ['#112233', '#aabbcc', '#ff0000']\ndef build(g):\n    g[2:14, 0:4, 2:14] = 1\n    g[3:5, 4:9, 3:5] = 2\n    g[10:12, 4:9, 10:12] = 3\n"
    pid = call("model_program", {"model_id": mid, "code": code}, mode="propose")["proposal"]["id"]
    changes = c.get(f"/api/models/{mid}/proposal").json()["changes"]
    assert sorted(x["kind"] for x in changes) == ["add", "add", "program"]
    r = c.post(f"/api/family/proposals/{pid}/decide", json={"keep": "all"}).json()
    assert len(r["kept"]) == 3 and svc.store.get(mid).source["program"] == code
    call("model_resize", {"model_id": mid, "size": [20, 20, 20]}, session="s2", mode="propose")
    change, = [x for x in c.get(f"/api/models/{mid}/proposal").json()["changes"] if x["status"] == "pending"]
    assert change["op"] == "call" and change["label"] == "Cambia el tamaño a 20 × 20 × 20" and svc.store.get(mid).size == [16, 16, 16]


def test_what_the_studio_gives(studio):
    c, svc, call, mid = studio
    ref = svc.store.add_reference(__import__("tests.test_core", fromlist=["sprite_png"]).sprite_png(), "Sprite")
    things = c.get("/api/family/things").json()["things"]
    assert {t["uri"] for t in things} == {f"hoard://seurat/model/{mid}", f"hoard://seurat/reference/{ref['id']}"}
    shown = c.get("/api/family/things/preview", params={"uri": f"hoard://seurat/model/{mid}"}).json()
    assert [b["as"] for b in shown["blocks"]] == ["gallery", "mesh", "colors"] and shown["blocks"][1]["size_mm"] == [24, 24, 8]
    for type_, head in (("mesh/glb", b"glTF"), ("mesh/vox", b"VOX "), ("image/png", b"\x89PNG")):
        r = c.get("/api/family/material", params={"uri": f"hoard://seurat/model/{mid}", "type": type_, "raw": 1})
        assert r.status_code == 200 and r.content.startswith(head)
