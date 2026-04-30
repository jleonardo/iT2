from __future__ import annotations

import os
from contextlib import asynccontextmanager

# Desabilitar paralelismo en tokenizers para evitar deadlocks con múltiples workers
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.controllers.api import router as api_router
from app.controllers.web import router as web_router
from app.core.config import settings
from app.core.services import build_services


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.services = build_services()
    yield


def create_app() -> FastAPI:
    app = FastAPI(title=settings.project_name, lifespan=lifespan)

    app.mount("/static", StaticFiles(directory="app/views/static"), name="static")
    app.include_router(web_router)
    app.include_router(api_router)

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
