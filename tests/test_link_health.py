from fastapi.testclient import TestClient


def test_link_health_is_passive_on_canonical_and_slash_routes(tmp_path, monkeypatch):
    from seurat_hoard import main
    from seurat_hoard.config import Config
    from seurat_hoard.hoard_link import family, skills

    class TokenOnly:
        config = Config(data_dir=tmp_path)
        token = "synthetic-agent-token-for-testing"
        proposals = None

        def start(self):
            pass

        def stop(self):
            pass

        def __getattr__(self, name):
            raise AssertionError(f"Probe accessed {name}")

    def forbidden(*args, **kwargs):
        raise AssertionError("Probe triggered audit or skill refresh")

    monkeypatch.setattr(family, "record_call", forbidden)
    monkeypatch.setattr(skills.Shelf, "refresh_soon", forbidden)
    svc = TokenOnly()
    with TestClient(main.create_app(services=svc), base_url=f"http://127.0.0.1:{svc.config.port}") as client:
        catalogue = client.get("/api/agent/tools").json()["tools"]
        probe = next(row for row in catalogue if row["name"] == "seurat_link_health")
        assert probe["annotations"]["readOnlyHint"] is True
        assert not probe["inputSchema"].get("required")
        body = {"name": probe["name"], "arguments": {}}
        headers = {"Authorization": f"Bearer {svc.token}"}
        for path, history in (("/api/agent/call", []), ("/api/agent/call/", [307])):
            assert client.post(path, json=body).status_code == 401
            result = client.post(path, json=body, headers=headers)
            assert result.status_code == 200
            assert result.json() == {"ok": True, "app": "seurat", "status": "ready"}
            assert [row.status_code for row in result.history] == history
        for path in ("/api/agent/CALL", "/api/agent/CALL/"):
            assert client.post(path, json=body, headers=headers).status_code in (404, 405)
        assert client.post("/api/agent/call", json={**body, "arguments": {"extra": True}},
                           headers=headers).status_code == 400
