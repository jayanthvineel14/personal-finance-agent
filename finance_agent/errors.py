"""Domain errors. The API layer maps each class to an HTTP status code."""

from __future__ import annotations


class FinanceError(Exception):
    """Base class for expected, user-facing errors."""


class ConfigError(FinanceError):
    """Configuration is missing or unsafe."""


class NotFoundError(FinanceError):
    pass


class ValidationFailed(FinanceError):
    """Input passed schema validation but breaks a business rule."""

    def __init__(self, message: str, details: list[str] | None = None) -> None:
        super().__init__(message)
        self.details = details or []


class ConflictError(FinanceError):
    pass


class PermissionDenied(FinanceError):
    pass


class TradingHalted(FinanceError):
    """The kill switch is engaged."""


class LimitViolation(FinanceError):
    """An order would break one of the configured trading limits."""


class BrokerError(FinanceError):
    """The broker refused or failed to accept an order."""
