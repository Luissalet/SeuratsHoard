from .agent import router as agent_router
from .studio import router as studio_router
from .ui import router as ui_router

ROUTERS = [agent_router, ui_router, studio_router]
