"""Operations that use more than one saved voxel model."""

from __future__ import annotations

import base64
from typing import Literal

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

from .errors import SeuratError
from .hoard_link.agentkit import Tool, ann
from .render import ortho, png_bytes
from .sequence import SequenceArgs, pose_sequence
from .services import Services
from .voxels import VoxelModel


class ComposeArgs(BaseModel):
    base_id: str
    piece_id: str
    offset: tuple[int, int, int] = (0, 0, 0)
    turn: Literal[0, 90, 180, 270] = 0
    name: str = ""


def compose(service: Services, args: ComposeArgs) -> dict:
    base = service.store.get(args.base_id)
    piece = service.store.get(args.piece_id)
    rotated = np.rot90(piece.grid, args.turn // 90, axes=(0, 2))
    start = np.minimum(0, args.offset)
    end = np.maximum(base.size, [offset + side for offset, side in zip(args.offset, rotated.shape)])
    result = VoxelModel.empty(service.store.new_id(), args.name.strip() or f"{base.name} + {piece.name}", end - start)
    result.source = {"kind": "composition", "models": [base.id, piece.id], "offset": list(args.offset), "turn": args.turn}

    colors: dict[str, int] = {}
    for model, grid, origin in ((base, base.grid, -start), (piece, rotated, np.asarray(args.offset) - start)):
        lookup = np.zeros(256, dtype=np.uint8)
        for index in model.colors_used():
            color = model.palette[index - 1] if index <= len(model.palette) else "#000000"
            mapped = colors.setdefault(color, len(colors) + 1)
            if mapped > 255:
                raise SeuratError("invalid", "The combined model uses more than 255 colors.")
            lookup[index] = mapped
        target = result.grid[tuple(slice(int(coord), int(coord) + side) for coord, side in zip(origin, grid.shape))]
        occupied = grid != 0
        target[occupied] = lookup[grid[occupied]]
    result.palette = list(colors) or result.palette
    service.store.save(result)
    return {**result.to_dict(voxels=False), "uri": f"hoard://seurat/model/{result.id}"}


class PoseStripArgs(BaseModel):
    model_ids: list[str] = Field(min_length=1, description="Saved models in frame order; repeats are allowed.")
    view: Literal["front", "left", "back", "right", "top"] = "front"


def pose_strip(service: Services, args: PoseStripArgs) -> bytes:
    models = [service.store.get(model_id) for model_id in args.model_ids]
    scale = max(1, min(8, 320 // max(max(model.size) for model in models)))
    frames = [ortho(model, args.view, scale=scale, shade=False) for model in models]
    width = max(frame.width for frame in frames)
    height = max(frame.height for frame in frames)
    strip = Image.new("RGBA", (width * len(frames), height))
    for index, frame in enumerate(frames):
        strip.paste(frame, (index * width, height - frame.height))
    return png_bytes(strip)


def pose_strip_image(service: Services, args: PoseStripArgs) -> dict:
    png = pose_strip(service, args)
    return {"frames": len(args.model_ids), "_image": {"mime": "image/png", "data": base64.b64encode(png).decode("ascii")}}


class TransformArgs(BaseModel):
    model_id: str
    operation: Literal["rotate_left", "rotate_right", "trim"]


def transform(service: Services, args: TransformArgs) -> dict:
    model = service.store.get(args.model_id)
    if args.operation == "trim":
        bounds = model.bounds()
        if bounds is None or bounds == [[0, 0, 0], [side - 1 for side in model.size]]:
            return model.to_dict(voxels=False)
        lower, upper = bounds
        model.grid = model.grid[tuple(slice(lo, hi + 1) for lo, hi in zip(lower, upper))].copy()
    else:
        turns = 1 if args.operation == "rotate_left" else -1
        model.grid = np.rot90(model.grid, turns, axes=(0, 2)).copy()
    return service.store.save(model, version_note=args.operation).to_dict(voxels=False)


TOOLS = [
    Tool("model_compose", "Overlay one saved model on another and save a new model with a combined palette. "
         "Offset is in voxels on X, Y, Z. Turn rotates the added model around Y before placing it.",
         ComposeArgs, ann(draft_safe=True), compose),
    Tool("model_pose_strip", "Render saved models in the supplied order as a transparent PNG strip. "
         "Each frame uses the same voxel scale and cell size.",
         PoseStripArgs, ann(read_only=True), pose_strip_image, capped=False),
    Tool("model_pose_sequence", "Render ordered saved voxel poses into a fixed-cell transparent PNG and timing manifest. "
         "Each projected anchor lands at the bottom centre. Inspect cells.jump for changes of support in voxels. "
         "Pass manifest.sequence back to reproduce the sheet with current models.",
         SequenceArgs, ann(read_only=True), pose_sequence, capped=False),
    Tool("model_transform", "Rotate a whole model around Y or trim its empty margins. The previous grid remains a version.",
         TransformArgs, ann(), transform),
]
