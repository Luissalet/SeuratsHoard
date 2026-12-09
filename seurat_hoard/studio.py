"""Operations that use more than one saved voxel model."""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel

from .errors import SeuratError
from .hoard_link.agentkit import Tool, ann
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


TOOLS = [
    Tool("model_compose", "Overlay one saved model on another and save a new model with a combined palette. "
         "Offset is in voxels on X, Y, Z. Turn rotates the added model around Y before placing it.",
         ComposeArgs, ann(draft_safe=True), compose),
]
