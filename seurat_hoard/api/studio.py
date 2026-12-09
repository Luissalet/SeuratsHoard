"""HTTP routes for studio operations."""

from fastapi import APIRouter, Request

from ..studio import ComposeArgs, compose
from .deps import services

router = APIRouter(prefix="/api/studio")


@router.post("/compose")
def compose_models(request: Request, body: ComposeArgs):
    return compose(services(request), body)
