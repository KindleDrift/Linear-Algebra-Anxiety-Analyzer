from fastapi import FastAPI, APIRouter, Query, Request
from fastapi.responses import RedirectResponse, HTMLResponse, Response
from fastapi.templating import Jinja2Templates

app = FastAPI()

@app.get("/", response_class=HTMLResponse)
async def index(request):
    try:
        return templates.TemplateResponse(
            "index.html", {"request": request}
        )
    except Exception as e:
        return Response(status_code=500)