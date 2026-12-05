"""FastAPI application factory.

Run with ``uvicorn finance_agent.api.app:create_app --factory`` or
``python -m finance_agent.cli serve``.
"""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from finance_agent import __version__
from finance_agent.agent.chat import FinanceAgent
from finance_agent.api.deps import Services
from finance_agent.api.routes import router
from finance_agent.api.security import BodySizeLimitMiddleware, RateLimiter, SecurityHeadersMiddleware
from finance_agent.categorization.classifiers import Classifier, LLMClassifier, OfflineClassifier
from finance_agent.config import Settings, load_settings
from finance_agent.crypto import DecryptionError, FieldCipher
from finance_agent.db import open_db
from finance_agent.errors import (
    BrokerError,
    ConfigError,
    ConflictError,
    FinanceError,
    LimitViolation,
    NotFoundError,
    PermissionDenied,
    TradingHalted,
    ValidationFailed,
)
from finance_agent.investing.brokers import Broker, build_broker
from finance_agent.ledger.importer import MAX_IMPORT_BYTES
from finance_agent.llm import LLMProvider, build_provider

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
logger = logging.getLogger("finance_agent")

_STATUS: tuple[tuple[type[FinanceError], int], ...] = (
    (NotFoundError, 404),
    (ValidationFailed, 422),
    (ConflictError, 409),
    (LimitViolation, 409),
    (PermissionDenied, 403),
    (TradingHalted, 423),
    (BrokerError, 502),
    (DecryptionError, 500),
    (ConfigError, 500),
)


async def _finance_error(_: Request, exc: Exception) -> JSONResponse:
    status = next((code for cls, code in _STATUS if isinstance(exc, cls)), 400)
    body: dict[str, object] = {"detail": str(exc)}
    if isinstance(exc, ValidationFailed) and exc.details:
        body["errors"] = exc.details
    if status >= 500:
        logger.error("request failed: %s", type(exc).__name__)
    return JSONResponse(body, status_code=status)


async def _validation_error(_: Request, exc: Exception) -> JSONResponse:
    # Report where the input is wrong without echoing the submitted values back.
    errors = exc.errors() if isinstance(exc, RequestValidationError) else []
    details = [{"loc": list(e.get("loc", ())), "msg": e.get("msg", "invalid")} for e in errors]
    return JSONResponse({"detail": "invalid request", "errors": details}, status_code=422)


def create_app(
    settings: Settings | None = None,
    *,
    llm_provider: LLMProvider | None = None,
    broker: Broker | None = None,
) -> FastAPI:
    settings = settings or load_settings()
    if not settings.api_token:
        raise ConfigError("FINANCE_AGENT_TOKEN is not set; run `python -m finance_agent.cli generate-token`")
    if not settings.encryption_key:
        raise ConfigError("FIELD_ENCRYPTION_KEY is not set; run `python -m finance_agent.cli generate-key`")

    open_db(settings.db_path).close()
    provider = llm_provider if llm_provider is not None else build_provider(settings)
    classifier: Classifier = LLMClassifier(provider) if provider else OfflineClassifier()
    services = Services(
        settings=settings,
        cipher=FieldCipher.from_b64(settings.encryption_key),
        classifier=classifier,
        broker=broker or build_broker(settings),
        agent=FinanceAgent(settings, provider),
        limiter=RateLimiter(settings.rate_limit_per_minute),
    )

    app = FastAPI(
        title="Personal Finance Agent",
        version=__version__,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.services = services
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=MAX_IMPORT_BYTES + 64 * 1024)
    app.add_middleware(SecurityHeadersMiddleware)
    app.add_exception_handler(FinanceError, _finance_error)
    app.add_exception_handler(RequestValidationError, _validation_error)

    @app.get("/health", include_in_schema=False)
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/", include_in_schema=False)
    def dashboard() -> FileResponse:
        # A static shell with no data; every data call it makes needs the bearer token.
        return FileResponse(STATIC_DIR / "index.html", media_type="text/html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    app.include_router(router)
    return app
