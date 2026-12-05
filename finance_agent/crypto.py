"""Field-level encryption for free-text notes (AES-256-GCM).

Each value gets a fresh 96-bit nonce. The associated data binds a ciphertext to
the table, column and row it belongs to, so a value copied into another row
fails to decrypt instead of silently showing the wrong note.
"""

from __future__ import annotations

import base64
import binascii
import os

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from finance_agent.errors import ConfigError, FinanceError

_PREFIX = "v1:"
_NONCE_BYTES = 12


class DecryptionError(FinanceError):
    pass


def generate_key() -> str:
    """Return a new random 256-bit key, URL-safe base64 encoded."""
    return base64.urlsafe_b64encode(os.urandom(32)).decode("ascii")


class FieldCipher:
    def __init__(self, key: bytes) -> None:
        if len(key) != 32:
            raise ConfigError("FIELD_ENCRYPTION_KEY must decode to exactly 32 bytes")
        self._aead = AESGCM(key)

    @classmethod
    def from_b64(cls, encoded: str) -> FieldCipher:
        try:
            key = base64.urlsafe_b64decode(encoded.encode("ascii"))
        except (binascii.Error, UnicodeEncodeError) as exc:
            raise ConfigError("FIELD_ENCRYPTION_KEY is not valid base64") from exc
        return cls(key)

    def encrypt(self, plaintext: str, context: str) -> str:
        nonce = os.urandom(_NONCE_BYTES)
        sealed = self._aead.encrypt(nonce, plaintext.encode("utf-8"), context.encode("utf-8"))
        return _PREFIX + base64.urlsafe_b64encode(nonce + sealed).decode("ascii")

    def decrypt(self, token: str, context: str) -> str:
        if not token.startswith(_PREFIX):
            raise DecryptionError("unknown ciphertext format")
        try:
            blob = base64.urlsafe_b64decode(token[len(_PREFIX) :].encode("ascii"))
        except (binascii.Error, UnicodeEncodeError) as exc:
            raise DecryptionError("ciphertext is not valid base64") from exc
        if len(blob) <= _NONCE_BYTES:
            raise DecryptionError("ciphertext is truncated")
        try:
            plain = self._aead.decrypt(blob[:_NONCE_BYTES], blob[_NONCE_BYTES:], context.encode("utf-8"))
        except InvalidTag as exc:
            raise DecryptionError("ciphertext failed authentication") from exc
        return plain.decode("utf-8")


def note_context(table: str, row_id: int) -> str:
    return f"{table}.notes:{row_id}"
