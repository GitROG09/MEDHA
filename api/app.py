from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from api.execution_manager import WebExecutionManager
from api.routes import router
from config import settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not hasattr(app.state, "execution_manager"):
        app.state.execution_manager = WebExecutionManager()
    yield
    await app.state.execution_manager.shutdown()


def create_app(manager: WebExecutionManager | None = None) -> FastAPI:
    app = FastAPI(
        title="MEDHA Intelligence Workspace API",
        version="1.0.0",
        description="Loopback API for the existing MEDHA orchestration engine.",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type", "Last-Event-ID"],
    )
    app.include_router(router)

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, error: RequestValidationError):
        return JSONResponse(
            status_code=422,
            content={"detail": "Request data failed validation."},
        )

    if manager is not None:
        app.state.execution_manager = manager

    frontend_dist = Path(settings.BASE_DIR) / "frontend" / "dist"
    assets_path = frontend_dist / "assets"
    if assets_path.is_dir():
        app.mount("/assets", StaticFiles(directory=assets_path), name="frontend-assets")

    @app.get("/", include_in_schema=False)
    async def frontend_index():
        index_path = frontend_dist / "index.html"
        if index_path.is_file():
            return FileResponse(index_path)
        return {
            "service": "MEDHA Intelligence Workspace API",
            "frontend": "Run the Vite development server from frontend/.",
            "api_docs": "/docs",
        }

    @app.get("/{frontend_path:path}", include_in_schema=False)
    async def frontend_routes(frontend_path: str):
        if frontend_path == "api" or frontend_path.startswith("api/"):
            from fastapi import HTTPException

            raise HTTPException(status_code=404, detail="API route not found.")
        index_path = frontend_dist / "index.html"
        if index_path.is_file():
            return FileResponse(index_path)
        return {"error": "Frontend build is unavailable. Run the Vite development server from frontend/."}

    return app


app = create_app()
