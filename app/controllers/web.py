from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

router = APIRouter(tags=["web"])
templates = Jinja2Templates(directory="app/views/templates")


@router.get("/", response_class=HTMLResponse)
def home(request: Request):
    services = request.app.state.services
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "translation_models": services.translator.available_models(),
            "vision_models": services.moondream.available_models(),
            "summary_models": services.summary.available_models(),
            "default_visual_model": services.settings.default_visual_model,
            "default_summary_model": services.settings.default_summary_model,
        },
    )
