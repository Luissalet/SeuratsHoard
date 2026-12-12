import base64
from io import BytesIO

import pytest
from PIL import Image

from .test_app import app_client


def make_pose(service, size=(5, 6, 3), foot=(2, 0, 1)):
    model = service.create_model("Pose", size, ["#ff0000", "#00ff00"])
    model.grid[foot] = 1
    model.grid[foot[0], foot[1] + 1, foot[2]] = 2
    service.store.save(model)
    return model.id


def render(client, args):
    response = client.post("/api/studio/pose-sequence", json=args)
    assert response.status_code == 200, response.text
    result = response.json()
    image = Image.open(BytesIO(base64.b64decode(result["_image"]["data"])))
    assert image.mode == "RGBA"
    return result["manifest"], image


def test_frame_isolation_and_recipe_round_trip(app_client):
    client, service, _ = app_client
    first = make_pose(service)
    middle = make_pose(service, (15, 20, 1), (6, 2, 0))
    originals = client.get("/api/models").json()
    args = {"frames": [{"model_id": first, "duration_ms": t} for t in (70, 165, 900)],
            "width": 6, "height": 5, "scale": 3}
    _, before = render(client, args)
    args["frames"][1]["model_id"] = middle
    manifest, sheet = render(client, args)
    assert sheet.size == before.size == (54, 15)
    assert manifest["cell_px"] == [18, 15]
    assert manifest["pivot_px"] == [9, 15]
    assert manifest["duration_ms"] == 1135
    assert [c["start_ms"] for c in manifest["cells"]] == [0, 70, 235]
    assert [c["jump"] for c in manifest["cells"]] == [[0, 0], [-1, 2], [1, -2]]
    assert sheet.getpixel((9, 14)) == (255, 0, 0, 255)
    assert sheet.getpixel((24, 8)) == (255, 0, 0, 255)
    assert sheet.getpixel((27, 8))[3] == 0
    for i in range(3):
        box = (i * 18, 0, i * 18 + 18, 15)
        assert (sheet.crop(box).tobytes() == before.crop(box).tobytes()) == (i != 1)
    recipe = manifest["sequence"]
    again, repeated = render(client, recipe)
    assert again == manifest
    assert repeated.tobytes() == sheet.tobytes()
    x, y = manifest["cells"][1]["contact_anchor"]
    recipe["frames"][1].update(anchor_x=x, anchor_y=y)
    corrected, after = render(client, recipe)
    assert all(c["jump"] == [0, 0] for c in corrected["cells"])
    assert before.tobytes() == after.tobytes()
    assert client.get("/api/models").json() == originals


@pytest.mark.parametrize("view", ["front", "left", "right", "back"])
def test_match_agent_and_http_with_negative_anchor(app_client, view):
    client, service, _ = app_client
    args = {"view": view, "frames": [{"model_id": make_pose(service), "anchor_y": -1}]}
    result = client.post("/api/studio/pose-sequence", json=args).json()
    assert result["manifest"]["cells"][0]["support_offset"] == [0, 1]
    headers = {"Authorization": f"Bearer {service.token}"}
    assert any(t["name"] == "model_pose_sequence" for t in client.get("/api/agent/tools", headers=headers).json()["tools"])
    agent = client.post("/api/agent/call", headers=headers, json={"name": "model_pose_sequence", "arguments": args})
    assert agent.json() == result


def test_opaque_cell_and_loop_closure(app_client):
    client, service, _ = app_client
    mid = make_pose(service)
    args = {"width": 1, "height": 2, "frames": [{"model_id": mid}]}
    manifest, _ = render(client, args)
    assert manifest["cells"][0]["opaque"]
    args.update(height=3, frames=[{"model_id": mid}, {"model_id": mid, "anchor_y": -1}])
    manifest, _ = render(client, args)
    assert not manifest["cells"][0]["opaque"]
    assert [c["jump"] for c in manifest["cells"]] == [[0, -1], [0, 1]]


def test_reject_clipping_empty_and_oversized_sheet(app_client):
    client, service, _ = app_client
    url = "/api/studio/pose-sequence"
    first = make_pose(service)
    second = service.create_model("Empty", (1, 1, 1)).id
    body = {"frames": [{"model_id": first}, {"model_id": second}]}
    result = client.post(url, json=body)
    assert result.status_code == 400 and result.json()["reason"] == "empty"
    for axis, value in (("x", -20), ("x", 20), ("y", 1), ("y", -32)):
        body["frames"][1] = {"model_id": first, "anchor_" + axis: value}
        result = client.post(url, json=body)
        assert result.status_code == 400 and result.json()["frame"] == 2 and result.json()["reason"] == "clipped"
    for size in ({"width": 256, "height": 256, "scale": 8}, {"width": 128, "height": 1, "scale": 8}):
        result = client.post(url, json={**size, "frames": [{"model_id": first}] * 20})
        assert result.status_code == 413
    for frames in ([], [{"model_id": first}] * 33, [{"model_id": first, "duration_ms": 0}],
                   [{"model_id": first, "anchor_x": True}], [{"model_id": first, "duration": 30}]):
        assert client.post(url, json={"frames": frames}).status_code in (400, 422)
