"""Secure API credential storage for Windows desktop use.

The preferred backend is the system keyring (Windows Credential Manager).  If
it is unavailable on Windows, credentials are encrypted with per-user Windows
DPAPI and persisted in a dedicated file.  On unsupported platforms the final
fallback is intentionally session-only memory; a secret is never persisted in
plaintext.
"""

from __future__ import annotations

import base64
import json
import os
import sys
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from platformdirs import user_data_dir


class SecretStorageUnavailable(RuntimeError):
    """Raised when a requested persistent secret backend is unavailable."""


@dataclass(frozen=True, slots=True)
class SecretStorageStatus:
    backend: str
    persistent: bool
    secure: bool
    warning: str = ""


class _Backend(Protocol):
    status: SecretStorageStatus

    def get(self, account: str) -> str | None: ...

    def set(self, account: str, value: str) -> None: ...

    def delete(self, account: str) -> None: ...


class _KeyringBackend:
    def __init__(self, service_name: str) -> None:
        import keyring  # type: ignore[import-not-found]

        backend = keyring.get_keyring()
        priority = getattr(backend, "priority", 0)
        if callable(priority):
            priority = priority()
        backend_name = f"{backend.__class__.__module__}.{backend.__class__.__name__}".casefold()
        if not priority or any(marker in backend_name for marker in ("fail", "null", "plaintext")):
            raise SecretStorageUnavailable(f"No secure system keyring backend: {backend_name}")
        self._keyring = keyring
        self._service_name = service_name
        self.status = SecretStorageStatus(
            backend="Windows Credential Manager" if sys.platform == "win32" else "System keyring",
            persistent=True,
            secure=True,
        )

    def get(self, account: str) -> str | None:
        return self._keyring.get_password(self._service_name, account)

    def set(self, account: str, value: str) -> None:
        self._keyring.set_password(self._service_name, account, value)

    def delete(self, account: str) -> None:
        try:
            self._keyring.delete_password(self._service_name, account)
        except Exception as exc:
            if exc.__class__.__name__ not in {"PasswordDeleteError", "InitError"}:
                raise


class _DPAPIBackend:
    _ENTROPY = b"CrossSystemTableAgent/v1"

    def __init__(self, path: Path) -> None:
        if sys.platform != "win32":
            raise SecretStorageUnavailable("Windows DPAPI is only available on Windows")
        self._path = path
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.status = SecretStorageStatus(
            backend="Windows DPAPI encrypted file",
            persistent=True,
            secure=True,
            warning=(
                "Windows Credential Manager is unavailable. The API key is encrypted "
                "with DPAPI for the current Windows user and cannot roam to another account."
            ),
        )

    @staticmethod
    def _protect(data: bytes) -> bytes:
        import ctypes
        from ctypes import wintypes

        class DATA_BLOB(ctypes.Structure):
            _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_byte))]

        def blob(payload: bytes) -> tuple[DATA_BLOB, ctypes.Array[ctypes.c_char]]:
            buffer = ctypes.create_string_buffer(payload)
            return (
                DATA_BLOB(len(payload), ctypes.cast(buffer, ctypes.POINTER(ctypes.c_byte))),
                buffer,
            )

        source, source_buffer = blob(data)
        entropy, entropy_buffer = blob(_DPAPIBackend._ENTROPY)
        destination = DATA_BLOB()
        crypt32 = ctypes.windll.crypt32
        kernel32 = ctypes.windll.kernel32
        if not crypt32.CryptProtectData(
            ctypes.byref(source),
            "CrossSystemTableAgent credential",
            ctypes.byref(entropy),
            None,
            None,
            0x1,
            ctypes.byref(destination),
        ):
            raise ctypes.WinError()
        try:
            return ctypes.string_at(destination.pbData, destination.cbData)
        finally:
            kernel32.LocalFree(destination.pbData)
            del source_buffer, entropy_buffer

    @staticmethod
    def _unprotect(data: bytes) -> bytes:
        import ctypes
        from ctypes import wintypes

        class DATA_BLOB(ctypes.Structure):
            _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_byte))]

        def blob(payload: bytes) -> tuple[DATA_BLOB, ctypes.Array[ctypes.c_char]]:
            buffer = ctypes.create_string_buffer(payload)
            return (
                DATA_BLOB(len(payload), ctypes.cast(buffer, ctypes.POINTER(ctypes.c_byte))),
                buffer,
            )

        source, source_buffer = blob(data)
        entropy, entropy_buffer = blob(_DPAPIBackend._ENTROPY)
        destination = DATA_BLOB()
        crypt32 = ctypes.windll.crypt32
        kernel32 = ctypes.windll.kernel32
        if not crypt32.CryptUnprotectData(
            ctypes.byref(source),
            None,
            ctypes.byref(entropy),
            None,
            None,
            0x1,
            ctypes.byref(destination),
        ):
            raise ctypes.WinError()
        try:
            return ctypes.string_at(destination.pbData, destination.cbData)
        finally:
            kernel32.LocalFree(destination.pbData)
            del source_buffer, entropy_buffer

    def _read(self) -> dict[str, str]:
        if not self._path.exists():
            return {}
        try:
            payload = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise SecretStorageUnavailable("Encrypted credential file is unreadable") from exc
        return payload if isinstance(payload, dict) else {}

    def _write(self, payload: dict[str, str]) -> None:
        handle, temporary_name = tempfile.mkstemp(
            prefix="credentials-", suffix=".tmp", dir=self._path.parent
        )
        temporary = Path(temporary_name)
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as stream:
                json.dump(payload, stream, ensure_ascii=True, sort_keys=True)
                stream.flush()
                os.fsync(stream.fileno())
            os.chmod(temporary, 0o600)
            os.replace(temporary, self._path)
        finally:
            if temporary.exists():
                temporary.unlink(missing_ok=True)

    def get(self, account: str) -> str | None:
        with self._lock:
            encoded = self._read().get(account)
            if not encoded:
                return None
            try:
                return self._unprotect(base64.b64decode(encoded)).decode("utf-8")
            except Exception as exc:
                raise SecretStorageUnavailable(
                    "Credential cannot be decrypted for the current Windows user"
                ) from exc

    def set(self, account: str, value: str) -> None:
        with self._lock:
            payload = self._read()
            payload[account] = base64.b64encode(self._protect(value.encode("utf-8"))).decode("ascii")
            self._write(payload)

    def delete(self, account: str) -> None:
        with self._lock:
            payload = self._read()
            if account in payload:
                del payload[account]
                self._write(payload)


class _SessionMemoryBackend:
    def __init__(self, reason: str) -> None:
        self._values: dict[str, str] = {}
        self._lock = threading.RLock()
        self.status = SecretStorageStatus(
            backend="Session memory only",
            persistent=False,
            secure=True,
            warning=(
                f"Persistent secure credential storage is unavailable ({reason}). "
                "The API key will be kept only until this application process exits."
            ),
        )

    def get(self, account: str) -> str | None:
        with self._lock:
            return self._values.get(account)

    def set(self, account: str, value: str) -> None:
        with self._lock:
            self._values[account] = value

    def delete(self, account: str) -> None:
        with self._lock:
            self._values.pop(account, None)


class SecretStore:
    """Store LLM credentials without ever placing plaintext in SQLite."""

    API_KEY_ACCOUNT = "llm_api_key"

    def __init__(
        self,
        *,
        service_name: str = "CrossSystemTableAgent",
        data_dir: str | Path | None = None,
        backend: _Backend | None = None,
    ) -> None:
        if data_dir is None:
            data_dir = user_data_dir("CrossSystemTableAgent", "CrossSystemTableAgent")
        self._service_name = service_name
        self._data_dir = Path(data_dir).expanduser().resolve()
        self._backend: _Backend = backend or self._select_backend()

    def _select_backend(self) -> _Backend:
        try:
            return _KeyringBackend(self._service_name)
        except Exception as keyring_error:
            return self._fallback_backend(f"system keyring: {keyring_error}")

    def _fallback_backend(self, reason: str) -> _Backend:
        if sys.platform == "win32":
            try:
                return _DPAPIBackend(self._data_dir / "credentials.dpapi.json")
            except Exception as dpapi_error:
                reason = f"{reason}; DPAPI: {dpapi_error}"
        return _SessionMemoryBackend(reason)

    def _switch_after_backend_failure(self, operation: str, exc: Exception) -> None:
        # A credential-manager backend can be present during startup but later
        # become unavailable (locked vault, policy change, service failure).
        # Fall back without ever serializing the plaintext key ourselves.
        if isinstance(self._backend, (_DPAPIBackend, _SessionMemoryBackend)):
            raise SecretStorageUnavailable(
                f"Secure credential backend failed during {operation}: {exc}"
            ) from exc
        self._backend = self._fallback_backend(
            f"{self._backend.status.backend} failed during {operation}: {exc}"
        )

    @property
    def status(self) -> SecretStorageStatus:
        return self._backend.status

    def get_secret(self, account: str) -> str | None:
        try:
            return self._backend.get(account)
        except Exception as exc:
            self._switch_after_backend_failure("read", exc)
            return self._backend.get(account)

    def set_secret(self, account: str, value: str) -> None:
        if not account.strip():
            raise ValueError("Secret account cannot be empty")
        if not value:
            self.delete_secret(account)
            return
        try:
            self._backend.set(account, value)
        except Exception as exc:
            self._switch_after_backend_failure("write", exc)
            self._backend.set(account, value)

    def delete_secret(self, account: str) -> None:
        try:
            self._backend.delete(account)
        except Exception as exc:
            self._switch_after_backend_failure("delete", exc)
            self._backend.delete(account)

    def get_api_key(self) -> str | None:
        return self.get_secret(self.API_KEY_ACCOUNT)

    def set_api_key(self, value: str) -> None:
        self.set_secret(self.API_KEY_ACCOUNT, value)

    def delete_api_key(self) -> None:
        self.delete_secret(self.API_KEY_ACCOUNT)

    def has_api_key(self) -> bool:
        return bool(self.get_api_key())


__all__ = ["SecretStorageStatus", "SecretStorageUnavailable", "SecretStore"]
