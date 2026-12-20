"""Application entry point."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app import __version__
from app.api.errors import register_exception_handlers
from app.api.middleware import AccessLogMiddleware, RequestContextMiddleware
from app.api.rate_limit import close_redis
from app.api.v1 import (
    appointments,
    auth,
    chat,
    dashboard,
    documents,
    health,
    leads,
    properties,
    webhooks,
)
from app.core.config import settings
from app.core.logging import configure_logging, get_logger
from app.db.session import dispose_engine
from app.llm.gateway import close_providers

WEB_DIR = Path(__file__).resolve().parent / "web"
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    configure_logging()
    logger.info(
        "service.starting",
        version=__version__,
        environment=settings.environment,
        llm_provider=settings.llm_provider,
        database="postgresql" if settings.is_postgres else "sqlite",
    )
    settings.document_storage_dir.mkdir(parents=True, exist_ok=True)
    try:
        yield
    finally:
        # Schema changes are applied by Alembic, never on startup: two
        # instances booting at once would race to create the same tables.
        await close_providers()
        await close_redis()
        await dispose_engine()
        logger.info("service.stopped")


def create_app() -> FastAPI:
    app = FastAPI(
        title="Estate AI",
        description=(
            "Multi-tenant real estate intelligence: document extraction, "
            "buyer assistant, lead qualification and site-visit booking."
        ),
        version=__version__,
        lifespan=lifespan,
        docs_url="/docs" if settings.environment != "production" else None,
        redoc_url=None,
    )

    # Outermost first: the request id must exist before anything logs.
    app.add_middleware(AccessLogMiddleware)
    app.add_middleware(RequestContextMiddleware)
    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
            expose_headers=["x-request-id"],
        )

    register_exception_handlers(app)

    app.include_router(health.router)
    for module in (
        auth,
        properties,
        leads,
        chat,
        appointments,
        documents,
        dashboard,
        webhooks,
    ):
        app.include_router(module.router)

    if WEB_DIR.is_dir():

        @app.get("/", include_in_schema=False)
        async def home() -> FileResponse:
            return FileResponse(WEB_DIR / "index.html")

        # Mounted last so it cannot shadow an API route.
        app.mount("/", StaticFiles(directory=WEB_DIR), name="web")

    return app


app = create_app()
