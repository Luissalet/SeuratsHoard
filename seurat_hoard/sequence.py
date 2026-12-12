"""Transparent pose sheets with a fixed pixel grid and a reusable timing manifest."""

from __future__ import annotations

import base64
from typing import Literal

from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from .errors import SeuratError
from .render import ortho, png_bytes
from .services import Services


class Pose(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_id: str = Field(min_length=1, max_length=128)
    duration_ms: int = Field(default=150, ge=20, le=60000, strict=True)
    anchor_x: int | None = Field(default=None, ge=-256, le=512, strict=True,
                                 description="Grid lines right of the projected left edge. Defaults to half the width, rounded down.")
    anchor_y: int = Field(default=0, ge=-256, le=512, strict=True,
                          description="Grid lines up from the projected bottom edge. Negative lifts the pose.")


class SequenceArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    frames: list[Pose] = Field(min_length=1, max_length=32)
    view: Literal["front", "left", "back", "right"] = "front"
    width: int = Field(default=32, ge=1, le=256, strict=True, description="Cell width in voxels.")
    height: int = Field(default=32, ge=1, le=256, strict=True, description="Cell height in voxels.")
    scale: int = Field(default=4, ge=1, le=8, strict=True, description="Pixels per voxel.")


def pose_sequence(service: Services, args: SequenceArgs) -> dict:
    w, h = args.width * args.scale, args.height * args.scale
    sheet_width = w * len(args.frames)
    if sheet_width > 16384 or sheet_width * h > 4_194_304:
        raise SeuratError("too_big", "Reduce scale or split the sequence (maximum 16384 px wide and 4 Mi pixels).")
    sheet = Image.new("RGBA", (sheet_width, h))
    projections = {}
    cells = []
    elapsed = 0
    recipe = args.model_dump()
    for i, pose in enumerate(args.frames):
        if pose.model_id not in projections:
            projections[pose.model_id] = ortho(service.store.get(pose.model_id), args.view, scale=1, shade=False)
        image = projections[pose.model_id]
        bounds = image.getbbox()
        if not bounds:
            raise SeuratError("invalid", f"Frame {i + 1} is empty.", frame=i + 1, reason="empty")
        left, top, right, bottom = bounds
        anchor_x = image.width // 2 if pose.anchor_x is None else pose.anchor_x
        recipe["frames"][i]["anchor_x"] = anchor_x
        x = args.width // 2 - anchor_x
        y = args.height - image.height + pose.anchor_y
        if x + left < 0 or y + top < 0 or x + right > args.width or y + bottom > args.height:
            raise SeuratError("invalid", f"Frame {i + 1} would be clipped. Adjust its anchor or enlarge the cell.",
                              frame=i + 1, reason="clipped")
        # Only transparent margins may extend outside a cell. Never paste into a neighbouring frame.
        cropped = image.crop(bounds)
        if args.scale != 1:
            cropped = cropped.resize((cropped.width * args.scale, cropped.height * args.scale), Image.Resampling.NEAREST)
        sheet.paste(cropped, (i * w + (x + left) * args.scale, (y + top) * args.scale))

        # Reproducible contact estimate, even when two feet touch different columns.
        row = image.crop((0, bottom - 1, image.width, bottom)).getbbox()
        contact = [(row[0] + row[2]) // 2, image.height - bottom]
        support = [contact[0] - anchor_x, contact[1] - pose.anchor_y]
        opaque = cropped.size == (w, h) and cropped.getchannel("A").getextrema()[0] == 255
        cells.append({"x_px": i * w, "start_ms": elapsed, "contact_anchor": contact,
                      "support_offset": support, "opaque": opaque})
        elapsed += pose.duration_ms

    for i, cell in enumerate(cells):
        # Include the last-to-first transition of the loop.
        cell["jump"] = [a - b for a, b in zip(cell["support_offset"], cells[i - 1]["support_offset"])]
    manifest = {"schema": "seurat.sequence.v1", "sequence": recipe, "duration_ms": elapsed,
                "cell_px": [w, h], "pivot_px": [args.width // 2 * args.scale, h], "cells": cells}
    return {"manifest": manifest, "_image": {"mime": "image/png", "data": base64.b64encode(png_bytes(sheet)).decode("ascii")}}
