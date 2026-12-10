"""The whole app over HTTP with a stand-in for the language model: references, instant builders, a generation with
review rounds, editing, versions, exports and the agent tools."""

from __future__ import annotations

import asyncio
import json
import threading
from types import SimpleNamespace

import pytest

from .test_core import sprite_png


class FakeLink:
    """Answers like the model: first round builds, second round corrects, third says done."""

    def __init__(self):
        self.calls = []
        self.sync = SimpleNamespace(chat=self.chat, resolve=self.resolve)

    def resolve(self, capability):
        return SimpleNamespace(state="resolved", url="http://spark:8888/v1/chat/completions", model="deepseek-v4.1-flash",
                               provider="test", api="link", reason="test")

    def chat(self, messages, images=None, **kw):
        self.calls.append({"messages": messages, "images": images or [], **kw})
        n = len(self.calls)
        if n == 1:
            answer = {"notes": "body and eyes", "palette_add": ["#123456"],
                      "ops": [{"op": "sphere", "center": [6.5, 6, 3], "radii": [6, 5, 3], "c": 1},
                              {"op": "box", "from": [99, 0, 0], "to": [100, 1, 1], "c": 2},          # outside: clipped, fine
                              {"op": "nonsense"}]}
            text = "Here it is:\n```json\n" + json.dumps(answer) + "\n```"
        elif n == 2:
            text = json.dumps({"notes": "feet", "ops": [{"op": "box", "from": [3, 0, 2], "to": [10, 1, 4], "c": 3}]})
        else:
            text = json.dumps({"done": True, "notes": "good", "ops": []})
        return SimpleNamespace(text=text, model="deepseek-v4.1-flash")


@pytest.fixture
def app_client(tmp_path):
    from fastapi.testclient import TestClient

    from seurat_hoard.config import Config
    from seurat_hoard.main import create_app
    from seurat_hoard.services import Services

    cfg = Config(data_dir=tmp_path / "data", port=5250, data_dir_configured=True, background=False)
    link = FakeLink()
    svc = Services(cfg, link_factory=lambda: link)
    svc.settings.update({"method": "ops"})          # these tests answer with operations; code mode has its own test
    app = create_app(cfg, services=svc)
    with TestClient(app, base_url="http://127.0.0.1:5250", client=("127.0.0.1", 50000)) as c:
        yield c, svc, link


def test_health_and_status(app_client):
    c, svc, _ = app_client
    assert c.get("/api/health").json()["service"] == "seurats-hoard"
    st = c.get("/api/status").json()
    assert st["llm"]["available"] is True and st["llm"]["model"] == "deepseek-v4.1-flash"
    assert c.get("/").status_code == 200


def test_copilot_info_only_discovers_on_explicit_recheck(app_client, monkeypatch):
    from seurat_hoard.hoard_link import where

    c, _, _ = app_client
    probes = []

    def offline(*args, **kwargs):
        probes.append(True)
        return []

    monkeypatch.setattr(where, "faustus_urls", offline)
    response = c.get("/api/copilot/info")
    assert probes == []
    assert response.status_code == 200
    assert response.json()["panel_url"] == "/api/copilot/panel.js"
    assert response.json()["settings_url"] is None
    assert response.json()["destination"] == "unknown"

    assert c.get("/api/copilot/info?recheck=1").status_code == 503
    assert len(probes) == 1


def test_reference_builders_and_generation(app_client):
    c, svc, link = app_client
    ref = c.post("/api/references?name=slime", content=sprite_png(), headers={"Content-Type": "image/png"}).json()
    assert ref["width"] == 64 and ref["name"] == "slime"
    assert c.get(f"/references/{ref['id']}").headers["content-type"] == "image/png"
    grid = c.get(f"/api/references/{ref['id']}/grid?max_side=32").json()
    assert grid["width"] == 14 and grid["rows"][0] == "....222222...."
    assert c.get(f"/api/references/{ref['id']}/indexed.png").status_code == 200

    built = c.post("/api/build", json={"reference_id": ref["id"], "mode": "inflate"}).json()
    assert built["count"] > 100 and built["size"][:2] == [14, 13]

    job = c.post("/api/generate", json={"references": [{"id": ref["id"], "role": "front"}], "prompt": "a cute slime",
                                        "rounds": 2, "name": "Slime voxel"}).json()
    st = c.get(f"/api/jobs/{job['job_id']}").json()
    assert st["status"] == "done", st
    assert [r["round"] for r in st["rounds"]] == [0, 1, 2, 3] and st["rounds"][1]["errors"]           # the nonsense op reported
    assert st["llm"] == "deepseek-v4.1-flash" and any("da el resultado por bueno" in line["text"] for line in st["log"])
    model = c.get(f"/api/models/{st['model_id']}").json()
    assert model["name"] == "Slime voxel" and "#123456" in model["palette"] and model["source"]["kind"] == "generated"
    assert c.get(f"/renders/{st['rounds'][1]['render']}").status_code == 200
    first, second = link.calls[0], link.calls[1]
    user = first["messages"][1]["content"]
    assert "plane front, origin [0,0]" in user and "....222222...." in user and "Palette (index(character)" in user
    assert len(first["images"]) == 1                                  # auto with the model: sculpted from an empty grid
    assert "Review round 2" in second["messages"][1]["content"] and "FAILED" in second["messages"][1]["content"]
    assert first["capability"] == "vision"


def test_generation_without_model_and_refine_current(app_client):
    c, svc, link = app_client
    ref = c.post("/api/references", content=sprite_png(), headers={"Content-Type": "image/png"}).json()
    job = c.post("/api/generate", json={"references": [{"id": ref["id"]}], "use_model": False, "start": "extrude"}).json()
    st = c.get(f"/api/jobs/{job['job_id']}").json()
    assert st["status"] == "done" and not link.calls and len(st["rounds"]) == 1
    mid = st["model_id"]
    job2 = c.post("/api/generate", json={"references": [{"id": ref["id"]}], "into": mid, "start": "current", "rounds": 0}).json()
    st2 = c.get(f"/api/jobs/{job2['job_id']}").json()
    assert st2["status"] == "done" and st2["model_id"] == mid
    assert c.get(f"/api/models/{mid}/versions").json()["versions"]                                 # the extrude is a version now
    bad = c.post("/api/generate", json={"references": [{"id": "r_nope"}]})
    assert bad.status_code == 404


def test_editor_round_trip_versions_and_exports(app_client, tmp_path):
    c, svc, _ = app_client
    m = c.post("/api/models", json={"name": "casa", "size": [8, 8, 8]}).json()
    mid = m["id"]
    c.put(f"/api/models/{mid}", json={"voxels": [[1, 0, 1, 3], [2, 0, 1, 4]], "palette": m["palette"][:10], "name": "casa"})
    got = c.get(f"/api/models/{mid}").json()
    assert got["voxels"] == [[1, 0, 1, 3], [2, 0, 1, 4]] and len(got["palette"]) == 10
    r = c.post(f"/api/models/{mid}/ops", json={"ops": [{"op": "box", "from": [0, 0, 0], "to": [7, 0, 7], "c": 2}]}).json()
    assert r["count"] == 64
    bad = c.post(f"/api/models/{mid}/ops", json={"ops": [{"op": "box", "from": [0, 0, 0]}]})
    assert bad.status_code == 400 and "Operation 0" in bad.json()["error"]
    versions = c.get(f"/api/models/{mid}/versions").json()["versions"]
    assert len(versions) >= 2
    restored = c.post(f"/api/models/{mid}/restore", json={"version": versions[0]["version"]}).json()
    assert restored["count"] == 2
    for fmt, magic in (("vox", b"VOX "), ("glb", b"glTF"), ("png", b"\x89PNG"), ("sprites", b"\x89PNG")):
        res = c.get(f"/api/models/{mid}/export/{fmt}")
        assert res.status_code == 200 and res.content[:4] == magic[:4] and "attachment" in res.headers["content-disposition"]
    assert c.get(f"/api/models/{mid}/export/stl").content[:6] == b"Seurat"
    imported = c.post("/api/models/import-vox?name=back", content=c.get(f"/api/models/{mid}/export/vox").content).json()
    assert imported["count"] == 2
    dup = c.post(f"/api/models/{mid}/duplicate").json()
    assert dup["id"] != mid
    assert c.delete(f"/api/models/{dup['id']}").json()["deleted"] == dup["id"]
    assert c.get(f"/api/models/{dup['id']}").status_code == 404


def test_agent_tools(app_client, tmp_path):
    c, svc, _ = app_client
    head = {"Authorization": "Bearer " + svc.token}
    tools = {t["name"] for t in c.get("/api/agent/tools").json()["tools"]}
    assert {"model_ops", "model_look", "generate_start", "model_export", "reference_add", "build_from_image"} <= tools
    pic = tmp_path / "ref.png"
    pic.write_bytes(sprite_png())
    call = lambda name, args: c.post("/api/agent/call", json={"name": name, "arguments": args}, headers=head).json()
    ref = call("reference_add", {"path": str(pic)})
    built = call("build_from_image", {"reference_id": ref["id"], "mode": "extrude", "depth": 2})
    look = call("model_look", {"model_id": built["id"], "view": "sheet"})
    assert look["_image"]["mime"] == "image/png" and len(look["_image"]["data"]) > 1000
    out = call("model_export", {"model_id": built["id"], "format": "stl", "folder": str(tmp_path / "out")})
    assert out["path"].endswith(".stl") and (tmp_path / "out").exists()
    ops = call("model_ops", {"model_id": built["id"], "ops": [{"op": "clear"}], "note": "wipe"})
    assert ops["count"] == 0
    denied = c.post("/api/agent/call", json={"name": "model_delete", "arguments": {"model_id": built["id"]}}, headers=head)
    assert denied.status_code == 400 and denied.json()["code"] == "confirm_required"
    assert c.post("/api/agent/call", json={"name": "status", "arguments": {}}).status_code == 401


def test_editor_autosaves_share_one_version(app_client):
    c, svc, _ = app_client
    mid = c.post("/api/models", json={"name": "v", "size": [4, 4, 4]}).json()["id"]
    c.post(f"/api/models/{mid}/ops", json={"ops": [{"op": "voxel", "at": [0, 0, 0], "c": 1}], "note": "before editing"})
    for i in range(5):
        c.put(f"/api/models/{mid}", json={"voxels": [[i % 4, 0, 0, 2]], "version_note": "editor"})
    notes = [v["note"] for v in c.get(f"/api/models/{mid}/versions").json()["versions"]]
    assert len(notes) <= 3, notes                       # empty start, the ops result, one editor run


def test_rapid_operations_keep_distinct_restore_points(app_client, monkeypatch):
    from seurat_hoard import store

    c, _, _ = app_client
    mid = c.post("/api/models", json={"name": "Versions", "size": [4, 4, 4]}).json()["id"]
    monkeypatch.setattr(store, "time", SimpleNamespace(time=lambda: 1_800_000_000.0))
    for x in range(3):
        response = c.post(f"/api/models/{mid}/ops", json={"ops": [{"op": "voxel", "at": [x, 0, 0], "c": 1}]})
        assert response.status_code == 200

    versions = c.get(f"/api/models/{mid}/versions").json()["versions"]
    assert [v["count"] for v in versions] == [2, 1, 0]
    restored = c.post(f"/api/models/{mid}/restore", json={"version": versions[1]["version"]})
    assert restored.json()["count"] == 1


def test_failed_settings_write_leaves_previous_settings(app_client, monkeypatch):
    from seurat_hoard import config

    c, svc, _ = app_client
    before = c.get("/api/settings").json()

    def fail_write(path, data):
        raise OSError("simulated settings write failure")

    with monkeypatch.context() as patch:
        patch.setattr(config, "write_json_atomic", fail_write)
        with pytest.raises(OSError, match="simulated settings write failure"):
            c.post("/api/settings", json={"colors": 31})

    assert c.get("/api/settings").json() == before
    assert config.Settings(svc.config.settings_path).get() == before
    c.post("/api/settings", json={"max_side": 40}).raise_for_status()
    assert config.Settings(svc.config.settings_path)["colors"] == before["colors"]


def test_failed_reference_index_write_leaves_no_upload(app_client, monkeypatch):
    from seurat_hoard import store

    c, svc, _ = app_client
    png = sprite_png()
    existing = c.post("/api/references", content=png).json()
    before = sorted(path.name for path in svc.store.refs_dir.iterdir())

    def fail_index_write(path, data):
        raise OSError("simulated reference index write failure")

    with monkeypatch.context() as patch:
        patch.setattr(store, "write_json_atomic", fail_index_write)
        with pytest.raises(OSError, match="simulated reference index write failure"):
            c.post("/api/references", content=png)

    assert c.get("/api/references").json()["references"] == [
        {**existing, "uri": f"hoard://seurat/reference/{existing['id']}"}
    ]
    assert sorted(path.name for path in svc.store.refs_dir.iterdir()) == before
    assert c.get(f"/references/{existing['id']}").content == png


def test_reference_upload_stops_at_existing_byte_limit(app_client, monkeypatch):
    from httpx import ASGITransport, AsyncClient

    from seurat_hoard import images

    c, svc, _ = app_client
    monkeypatch.setattr(images, "MAX_BYTES", 4)
    chunks = []

    async def upload():
        for chunk in (b"abc", b"def", b"ghi"):
            chunks.append(chunk)
            yield chunk

    async def post():
        async with AsyncClient(transport=ASGITransport(app=c.app), base_url="http://127.0.0.1:5250") as client:
            return await client.post("/api/references", content=upload())

    response = asyncio.run(post())
    assert response.status_code == 413 and response.json()["code"] == "too_big"
    assert chunks == [b"abc", b"def"]
    assert not list(svc.store.refs_dir.iterdir())


def test_shutdown_cancels_waiting_generation(app_client, monkeypatch):
    c, svc, _ = app_client
    generator = svc.generator
    started = threading.Event()
    release = threading.Event()

    def run(job):
        started.set()
        assert release.wait(5)

    monkeypatch.setattr(generator, "run", run)
    monkeypatch.setattr(svc.config, "background", True)
    generator.start()
    try:
        running = c.post("/api/generate", json={"prompt": "First fixture"}).json()["job_id"]
        assert started.wait(5)
        waiting = c.post("/api/generate", json={"prompt": "Second fixture"}).json()["job_id"]
        assert generator.get(waiting).status == "queued"

        svc.stop()

        assert generator.get(running).cancel.is_set()
        waiting_job = c.get(f"/api/jobs/{waiting}").json()
        assert waiting_job["status"] == "cancelled" and waiting_job["finished"] > 0
        assert c.post("/api/generate", json={"prompt": "Late fixture"}).status_code == 503
    finally:
        release.set()
        svc.stop()
        for thread in generator._threads:
            thread.join(5)

    assert generator.get(running).status == "cancelled"
    assert not c.get("/api/health").json()["generating"]


def test_a_model_failure_keeps_the_starting_model(app_client):
    c, svc, link = app_client

    def broken(*a, **kw):
        raise RuntimeError("spark down")

    link.sync.chat = broken
    ref = c.post("/api/references", content=sprite_png(), headers={"Content-Type": "image/png"}).json()
    job = c.post("/api/generate", json={"references": [{"id": ref["id"]}], "rounds": 1}).json()
    st = c.get(f"/api/jobs/{job['job_id']}").json()
    assert st["status"] == "done" and st["model_id"] and "spark down" in st["warning"]
    assert c.get(f"/api/models/{st['model_id']}").json()["count"] > 100


def test_generation_from_a_description_alone(app_client):
    c, svc, link = app_client
    bad = c.post("/api/generate", json={"references": []})
    assert bad.status_code >= 400
    job = c.post("/api/generate", json={"prompt": "a small red mushroom house on a grass tile", "rounds": 1,
                                        "size": [24, 24, 24]}).json()
    st = c.get(f"/api/jobs/{job['job_id']}").json()
    assert st["status"] == "done", st
    model = c.get(f"/api/models/{st['model_id']}").json()
    assert model["size"] == [24, 24, 24] and model["name"].startswith("a small red mushroom")
    user = link.calls[0]["messages"][1]["content"]
    assert "no pictures" in user and "mushroom" in user and not link.calls[0]["images"]


def test_cancel_before_anything_is_built_saves_nothing(app_client):
    c, svc, link = app_client
    before = len(c.get("/api/models").json()["models"])

    def cancelled(*a, **kw):
        job = next(iter(svc.generator.jobs.values()))
        job.cancel.set()
        raise RuntimeError("cut")

    link.sync.chat = cancelled
    job = c.post("/api/generate", json={"prompt": "a tree", "rounds": 0, "size": [16, 16, 16]}).json()
    st = c.get(f"/api/jobs/{job['job_id']}").json()
    assert not st["model_id"] and len(c.get("/api/models").json()["models"]) == before


class CodeLink(FakeLink):
    """Answers voxel programs: a failing one, then a working one, then done."""

    def chat(self, messages, images=None, **kw):
        if messages[0]["content"].startswith("You are a voxel art director"):
            self.briefs = getattr(self, "briefs", []) + [messages]
            return SimpleNamespace(text=json.dumps({"brief": "A small round bird: body ellipsoid, two wings of four feathers."}),
                                   model="deepseek-v4.1-flash")
        self.calls.append({"messages": messages, "images": images or [], **kw})
        n = len(self.calls)
        if n == 1:
            code = "PALETTE = ['#ff0000']\ndef build(g):\n    import os\n"
        elif n == 2:
            code = ("PALETTE = ['#f0f0f0', '#2040a0']\n"
                    "def build(g):\n"
                    "    ellipsoid(g, 1, (X/2, Y/2, Z/2), (X/3, Y/4, Z/3))\n"
                    "    capsule(g, 2, (X/2, Y/2, Z/2), (X/2, Y-3, Z-3), 2, 1)\n"
                    "    for i in range(4):\n"
                    "        capsule(g, 2, (4, Y/2, Z/2), (2 + i, Y/2 + 3 + i, 4), 1.2)\n"
                    "    mirror_x(g)\n")
        else:
            return SimpleNamespace(text=json.dumps({"done": True, "notes": "good", "code": ""}), model="deepseek-v4.1-flash")
        return SimpleNamespace(text=json.dumps({"notes": f"try {n}", "code": code}), model="deepseek-v4.1-flash")


def test_code_generation_runs_the_program_and_keeps_it(tmp_path):
    from fastapi.testclient import TestClient

    from seurat_hoard.config import Config
    from seurat_hoard.main import create_app
    from seurat_hoard.services import Services

    cfg = Config(data_dir=tmp_path / "data", port=5250, data_dir_configured=True, background=False)
    link = CodeLink()
    svc = Services(cfg, link_factory=lambda: link)
    with TestClient(create_app(cfg, services=svc), base_url="http://127.0.0.1:5250", client=("127.0.0.1", 50000)) as c:
        job = c.post("/api/generate", json={"prompt": "a small bird", "rounds": 2, "size": [24, 24, 24], "method": "code"}).json()
        st = c.get(f"/api/jobs/{job['job_id']}").json()
        assert st["status"] == "done", st
        assert not st["rounds"][1]["errors"] and any("se pide el arreglo" in l["text"] for l in st["log"])   # fixed in place
        model = c.get(f"/api/models/{st['model_id']}").json()
        assert model["count"] > 100 and model["palette"][:2] == ["#f0f0f0", "#2040a0"] and model["size"] == [24, 24, 24]
        assert "mirror_x(g)" in model["source"]["program"] and model["source"]["method"] == "code"
        second = link.calls[1]["messages"][1]["content"]
        assert "FAILED" in second and "import os" in second and link.calls[1]["effort"] == "off"   # the quick fix
        assert "DESIGN BRIEF" in link.calls[0]["messages"][1]["content"] and "four feathers" in second
        assert model["source"]["brief"].startswith("A small round bird") and st["brief"]


def test_program_sandbox_limits():
    from seurat_hoard.program import ProgramError, run_program
    import pytest as _pytest
    for bad in ("PALETTE=['#fff']\ndef build(g):\n    open('x','w')\n",
                "PALETTE=['#fff']\ndef build(g):\n    __import__('os')\n",
                "PALETTE=['#fff']\nimport random\ndef build(g):\n    import json\n    g[0,0,0]=1\n"):
        with _pytest.raises(ProgramError):
            run_program(bad, [4, 4, 4])
    with _pytest.raises(ProgramError) as e:
        run_program("PALETTE=['#fff']\ndef build(g):\n    while True:\n        pass\n", [4, 4, 4], timeout=2)
    assert "longer than" in e.value.message
    res = run_program("PALETTE=['#fff','#000']\ndef build(g):\n    box(g, 2, (0,0,0), (1,1,1))\n    g[3,3,3] = 9\n", [4, 4, 4])
    assert res.count == 8 and res.grid[3, 3, 3] == 0      # index 9 has no colour: dropped


def test_model_program_tool(app_client):
    c, svc, link = app_client
    code = "PALETTE = ['#aa3322']\ndef build(g):\n    sphere(g, 1, (X/2, Y/2, Z/2), 4)\n"
    r = c.post("/api/ui/call", json={"name": "model_program", "arguments": {"code": code, "name": "Bola", "size": [12, 12, 12]}})
    out = r.json()
    res = out.get("result", out)
    assert res["count"] > 100 and res["name"] == "Bola"
    m = c.get(f"/api/models/{res['id']}").json()
    assert m["source"]["program"] == code
    bad = c.post("/api/ui/call", json={"name": "model_program", "arguments": {"code": "PALETTE=['#fff']\ndef build(g):\n    import os\n"}}).json()
    assert "not allowed" in json.dumps(bad)


class AgentLink(FakeLink):
    """An agent: a failing run, a working run, a look, done."""

    def chat(self, messages, images=None, **kw):
        if messages[0]["content"].startswith("You are a voxel art director"):
            return SimpleNamespace(text=json.dumps({"brief": "A round bird."}), model="deepseek-v4.1-flash")
        self.calls.append({"messages": messages, "images": images or [], **kw})
        n = len(self.calls)
        good = ("PALETTE = ['#f0f0f0']\ndef build(g):\n    ellipsoid(g, 1, (X/2, Y/2, Z/2), (X/3, Y/4, Z/3))\n")
        answers = [{"action": "run", "notes": "first", "code": "PALETTE = ['#fff']\ndef build(g):\n    g[ys <= gx] = 1\n"},
                   {"action": "run", "notes": "fixed", "code": good},
                   {"action": "look", "view": "left", "notes": "check depth"},
                   {"action": "done", "notes": "good"}]
        return SimpleNamespace(text=json.dumps(answers[min(n, 4) - 1]), model="deepseek-v4.1-flash")


def test_agent_generation_runs_looks_and_stops(tmp_path):
    from fastapi.testclient import TestClient

    from seurat_hoard.config import Config
    from seurat_hoard.main import create_app
    from seurat_hoard.services import Services

    cfg = Config(data_dir=tmp_path / "data", port=5250, data_dir_configured=True, background=False)
    link = AgentLink()
    svc = Services(cfg, link_factory=lambda: link)
    with TestClient(create_app(cfg, services=svc), base_url="http://127.0.0.1:5250", client=("127.0.0.1", 50000)) as c:
        job = c.post("/api/generate", json={"prompt": "a bird", "size": [16, 12, 16], "method": "agent", "steps": 8}).json()
        st = c.get(f"/api/jobs/{job['job_id']}").json()
        assert st["status"] == "done", st
        assert len(link.calls) == 4 and any("terminado" in l["text"] for l in st["log"])
        second = link.calls[1]["messages"][-1]["content"]
        text = second[0]["text"] if isinstance(second, list) else second
        assert "FAILED" in text and "line" in text
        third_imgs = link.calls[2]["images"]
        assert third_imgs                                     # the contact sheet after a working run
        assert link.calls[3]["images"]                        # the look picture
        hist = link.calls[3]["messages"]
        assert any(m["role"] == "assistant" and "ellipsoid" in str(m["content"]) for m in hist)   # its own code is remembered
        model = c.get(f"/api/models/{st['model_id']}").json()
        assert model["count"] > 50 and model["source"]["method"] == "agent" and "ellipsoid" in model["source"]["program"]


def test_sprite_target_judges_runs_from_the_game_camera(tmp_path):
    from fastapi.testclient import TestClient

    from seurat_hoard.config import Config
    from seurat_hoard.main import create_app
    from seurat_hoard.services import Services

    cfg = Config(data_dir=tmp_path / "data", port=5250, data_dir_configured=True, background=False)
    link = AgentLink()
    svc = Services(cfg, link_factory=lambda: link)
    with TestClient(create_app(cfg, services=svc), base_url="http://127.0.0.1:5250", client=("127.0.0.1", 50000)) as c:
        ids = {}
        for role in ("front", "back", "side"):
            ids[role] = c.post(f"/api/references?name={role}", content=sprite_png(),
                               headers={"Content-Type": "image/png"}).json()["id"]
        job = c.post("/api/generate", json={"references": [{"id": i, "role": r} for r, i in ids.items()], "method": "agent",
                                            "steps": 8, "prompt": "the sprite in 3D"}).json()
        st = c.get(f"/api/jobs/{job['job_id']}").json()
        assert st["status"] == "done", st
        assert st["target"] == "sprite" and 0 < st["match"] <= 1
        system = link.calls[0]["messages"][0]["content"]
        assert "SPRITE TARGET" in system and "45 degrees" in system and "TRUE PROFILE" in system and "carve_side" in system
        user0 = link.calls[0]["messages"][-1]["content"]
        user0 = user0[0]["text"] if isinstance(user0, list) else user0
        assert "SPRITE_PALETTE" in user0 and "SIDE sprite" in user0 and "z = " in user0
        assert len(link.calls[0]["images"]) == 1                      # the labelled sprite board
        after_run = link.calls[2]["messages"][-1]["content"]
        text = after_run[0]["text"] if isinstance(after_run, list) else after_run
        assert "silhouette match" in text and "FRONT sprite" in text and "SIDE sprite" in text
        assert "px at" in text                                          # where each view differs, in numbers
        assert len(link.calls[2]["images"]) == 2                      # sprite comparison + contact sheet
        good = [r for r in st["rounds"] if r.get("sprite_render")]
        assert good and len(good[0]["views"]) == 3 and (cfg.data_dir / "renders" / good[0]["sprite_render"]).exists()
        model = c.get(f"/api/models/{st['model_id']}").json()
        assert 16 <= model["size"][0] <= 32                            # one voxel per sprite pixel plus a margin
        # the same check as a tool
        head = {"Authorization": "Bearer " + svc.token}
        res = c.post("/api/agent/call", json={"name": "model_sprite_match", "arguments": {
            "model_id": st["model_id"], "references": [{"id": ids["front"], "role": "front"}, {"id": ids["side"], "role": "side"}]}},
            headers=head).json()
        assert len(res["views"]) == 2 and res["_image"]["mime"] == "image/png" and "silhouette match" in res["summary"][0]
        look = c.post("/api/agent/call", json={"name": "model_look", "arguments": {"model_id": st["model_id"], "view": "overworld_back"}},
                      headers=head).json()
        assert look["_image"]["mime"] == "image/png"
        free = c.post("/api/generate", json={"references": [{"id": ids["front"], "role": "front"}], "method": "agent", "steps": 4,
                                             "target": "free"}).json()
        assert c.get(f"/api/jobs/{free['job_id']}").json()["target"] == "free"


def test_model_program_with_sprite_tools(app_client, tmp_path):
    c, svc, _ = app_client
    head = {"Authorization": "Bearer " + svc.token}
    ref = c.post("/api/references?name=side", content=sprite_png(), headers={"Content-Type": "image/png"}).json()
    res = c.post("/api/agent/call", json={"name": "model_program", "arguments": {
        "code": "PALETTE = SPRITE_PALETTE\ndef build(g):\n    extrude_side(g, X//2-2, X//2+2)\n",
        "name": "perfil", "sprites": [{"id": ref["id"], "role": "side"}]}}, headers=head).json()
    assert res["count"] > 100 and res["size"][2] >= 16, res


class BestLink(FakeLink):
    """A sprite agent whose second run is worse than its first: the first is kept."""

    def chat(self, messages, images=None, **kw):
        if messages[0]["content"].startswith("You are a voxel art director"):
            return SimpleNamespace(text=json.dumps({"brief": "The sprite in 3D."}), model="deepseek-v4.1-flash")
        self.calls.append({"messages": messages, "images": images or [], **kw})
        n = len(self.calls)
        good = "PALETTE = SPRITE_PALETTE\ndef build(g):\n    extrude_side(g, X//2-3, X//2+3)\n"
        bad = "PALETTE = SPRITE_PALETTE\ndef build(g):\n    box(g, 1, (0, 0, 0), (2, 2, 2))\n"
        answers = [{"action": "run", "notes": "good", "code": good}, {"action": "run", "notes": "worse", "code": bad},
                   {"action": "done", "notes": "stop"}]
        return SimpleNamespace(text=json.dumps(answers[min(n, 3) - 1]), model="deepseek-v4.1-flash")


def test_sprite_agent_keeps_the_best_version_and_can_continue(tmp_path):
    from fastapi.testclient import TestClient

    from seurat_hoard.config import Config
    from seurat_hoard.main import create_app
    from seurat_hoard.services import Services

    cfg = Config(data_dir=tmp_path / "data", port=5250, data_dir_configured=True, background=False)
    link = BestLink()
    svc = Services(cfg, link_factory=lambda: link)
    with TestClient(create_app(cfg, services=svc), base_url="http://127.0.0.1:5250", client=("127.0.0.1", 50000)) as c:
        side = c.post("/api/references?name=side", content=sprite_png(), headers={"Content-Type": "image/png"}).json()["id"]
        refs = [{"id": side, "role": "side"}]
        st = c.get(f"/api/jobs/{c.post('/api/generate', json={'references': refs, 'method': 'agent', 'steps': 5}).json()['job_id']}").json()
        assert st["status"] == "done", st
        worse = link.calls[2]["messages"][-1]["content"]
        worse = worse[0]["text"] if isinstance(worse, list) else worse
        assert "WORSE than your best" in worse
        assert any("mejor versión" in l["text"] for l in st["log"])
        model = c.get(f"/api/models/{st['model_id']}").json()
        assert "extrude_side" in model["source"]["program"] and model["count"] > 100
        # carry on from that model: no new brief, the program comes in the first message
        link.calls.clear()
        job = c.post("/api/generate", json={"references": refs, "method": "agent", "steps": 3, "continue_from": st["model_id"]}).json()
        st2 = c.get(f"/api/jobs/{job['job_id']}").json()
        assert st2["status"] == "done" and st2["model_id"] == st["model_id"], st2
        first = link.calls[0]["messages"][-1]["content"]
        first = first[0]["text"] if isinstance(first, list) else first
        assert "CONTINUING" in first and "extrude_side" in first and any("se continúa" in l["text"] for l in st2["log"])
        assert c.get(f"/api/models/{st['model_id']}").json()["count"] == model["count"]   # the worse run did not stick


class EditLink(FakeLink):
    """An agent that runs, edits part of its program, makes a bad edit, reverts and stops."""

    def chat(self, messages, images=None, **kw):
        if messages[0]["content"].startswith("You are a voxel art director"):
            return SimpleNamespace(text=json.dumps({"brief": "The sprite in 3D."}), model="deepseek-v4.1-flash")
        self.calls.append({"messages": messages, "images": images or [], **kw})
        n = len(self.calls)
        code = "PALETTE = SPRITE_PALETTE\ndef build(g):\n    extrude_side(g, X//2-1, X//2+1)\n"
        answers = [{"action": "run", "notes": "base", "code": code},
                   {"action": "edit", "notes": "wider", "edits": [{"old": "X//2-1, X//2+1", "new": "X//2-4, X//2+4"}]},
                   {"action": "edit", "notes": "typo", "edits": [{"old": "not in the program", "new": "x"}]},
                   {"action": "edit", "notes": "worse", "edits": [{"old": "extrude_side(g, X//2-4, X//2+4)", "new": "box(g, 1, (0, 0, 0), (1, 1, 1))"}]},
                   {"action": "revert", "notes": "back"},
                   {"action": "done", "notes": "ok"}]
        return SimpleNamespace(text=json.dumps(answers[min(n, 6) - 1]), model="deepseek-v4.1-flash")


def test_agent_edits_parts_of_its_program_and_reverts(tmp_path):
    from fastapi.testclient import TestClient

    from seurat_hoard.config import Config
    from seurat_hoard.main import create_app
    from seurat_hoard.services import Services

    cfg = Config(data_dir=tmp_path / "data", port=5250, data_dir_configured=True, background=False)
    link = EditLink()
    svc = Services(cfg, link_factory=lambda: link)
    with TestClient(create_app(cfg, services=svc), base_url="http://127.0.0.1:5250", client=("127.0.0.1", 50000)) as c:
        side = c.post("/api/references?name=side", content=sprite_png(), headers={"Content-Type": "image/png"}).json()["id"]
        job = c.post("/api/generate", json={"references": [{"id": side, "role": "side"}], "method": "agent", "steps": 8}).json()
        st = c.get(f"/api/jobs/{job['job_id']}").json()
        assert st["status"] == "done", st
        text = lambda i: (lambda m: m[0]["text"] if isinstance(m, list) else m)(link.calls[i]["messages"][-1]["content"])
        assert "X//2-4, X//2+4" in text(2) and "after your edits" in text(2)      # the edited program is shown back
        assert "NOT applied" in text(3)
        assert "Back to your best version" in text(5)
        assert "edit" in link.calls[0]["messages"][0]["content"] and "revert" in link.calls[0]["messages"][0]["content"]
        model = c.get(f"/api/models/{st['model_id']}").json()
        assert "extrude_side" in model["source"]["program"] and "box(" not in model["source"]["program"]   # the best, not the bad edit
