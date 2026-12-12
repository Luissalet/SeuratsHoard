"""HTTP routes for studio operations."""

from fastapi import APIRouter, Request

from fastapi.responses import Response

from ..sequence import SequenceArgs, pose_sequence
from ..studio import ComposeArgs, PoseStripArgs, TransformArgs, compose, pose_strip, transform
from .deps import services

router = APIRouter(prefix="/api/studio")


@router.post("/compose")
def compose_models(request: Request, body: ComposeArgs):
    return compose(services(request), body)


@router.post("/pose-strip")
def export_pose_strip(request: Request, body: PoseStripArgs):
    return Response(pose_strip(services(request), body), media_type="image/png")


@router.post("/pose-sequence")
def export_pose_sequence(request: Request, body: SequenceArgs):
    return pose_sequence(services(request), body)


@router.post("/transform")
def transform_model(request: Request, body: TransformArgs):
    return transform(services(request), body)
