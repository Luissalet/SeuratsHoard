from .test_app import app_client


def test_compose_uses_offsets_rotation_and_both_palettes(app_client):
    client, service, _ = app_client
    base = service.create_model("Base", (2, 1, 1), ["#ff0000"])
    piece = service.create_model("Piece", (2, 1, 1), ["#00ff00"])
    base.grid[0, 0, 0] = 1
    piece.grid[1, 0, 0] = 1
    service.store.save(base)
    service.store.save(piece)
    arguments = {"base_id": base.id, "piece_id": piece.id, "offset": [-1, 0, 0], "turn": 90}

    response = client.post("/api/studio/compose", json=arguments)
    assert response.status_code == 200
    output = response.json()
    assert output["size"] == [3, 1, 2]
    assert output["palette"] == ["#ff0000", "#00ff00"]
    assert client.get(f"/api/models/{output['id']}").json()["voxels"] == [[0, 0, 1, 2], [1, 0, 0, 1]]

    headers = {"Authorization": f"Bearer {service.token}"}
    catalog = client.get("/api/agent/tools", headers=headers).json()["tools"]
    assert any(tool["name"] == "model_compose" for tool in catalog)
    result = client.post("/api/agent/call", headers=headers, json={"name": "model_compose", "arguments": arguments}).json()
    assert result["count"] == 2
    assert service.store.get(base.id).voxel_list() == [[0, 0, 0, 1]]
