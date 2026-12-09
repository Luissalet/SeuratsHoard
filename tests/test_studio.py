import base64
from io import BytesIO

from PIL import Image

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


def test_pose_strip_keeps_frame_scale_and_order(app_client):
    client, service, _ = app_client
    first = service.create_model("First", (2, 1, 1), ["#ff0000"])
    second = service.create_model("Second", (1, 2, 1), ["#00ff00"])
    first.grid[1, 0, 0] = 1
    second.grid[0, 1, 0] = 1
    service.store.save(first)
    service.store.save(second)
    arguments = {"model_ids": [first.id, second.id, first.id]}
    response = client.post("/api/studio/pose-strip", json=arguments)
    assert response.status_code == 200
    image = Image.open(BytesIO(response.content))
    assert image.size == (48, 16)
    assert image.getpixel((8, 8)) == (255, 0, 0, 255)
    assert image.getpixel((16, 0)) == (0, 255, 0, 255)
    assert image.getpixel((24, 8))[3] == 0
    assert image.getpixel((40, 8)) == (255, 0, 0, 255)
    outcome = client.post("/api/agent/call", headers={"Authorization": f"Bearer {service.token}"},
                          json={"name": "model_pose_strip", "arguments": arguments}).json()
    assert base64.b64decode(outcome["_image"]["data"]) == response.content


def test_transform_preserves_previous_grids_as_versions(app_client):
    client, service, _ = app_client
    model = service.create_model("Piece", (5, 6, 8))
    model.grid[2, 1, 3] = 1
    model.grid[4, 3, 6] = 2
    service.store.save(model)
    result = client.post("/api/studio/transform", json={"model_id": model.id, "operation": "trim"})
    assert result.json()["size"] == [3, 3, 4]
    assert service.store.get(model.id).voxel_list() == [[0, 0, 0, 1], [2, 2, 3, 2]]
    outcome = client.post("/api/agent/call", headers={"Authorization": f"Bearer {service.token}"},
                          json={"name": "model_transform", "arguments": {
                              "model_id": model.id, "operation": "rotate_left"}})
    assert outcome.json()["size"] == [4, 3, 3]
    assert service.store.get(model.id).voxel_list() == [[0, 2, 2, 2], [3, 0, 0, 1]]
    assert len(service.store.versions(model.id)) == 3
