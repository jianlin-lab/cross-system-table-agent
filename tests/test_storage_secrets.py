from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from cross_system_table_agent.storage import SecretStorageStatus, SecretStore, WorkflowRepository


class FakeSecureBackend:
    status = SecretStorageStatus(
        backend="test secure vault", persistent=True, secure=True
    )

    def __init__(self) -> None:
        self.values: dict[str, str] = {}

    def get(self, account: str) -> str | None:
        return self.values.get(account)

    def set(self, account: str, value: str) -> None:
        self.values[account] = value

    def delete(self, account: str) -> None:
        self.values.pop(account, None)


class FailingSystemBackend:
    status = SecretStorageStatus(
        backend="unavailable system vault", persistent=True, secure=True
    )

    def get(self, account: str) -> str | None:
        raise OSError("vault locked")

    def set(self, account: str, value: str) -> None:
        raise OSError("vault locked")

    def delete(self, account: str) -> None:
        raise OSError("vault locked")


def test_injected_secure_backend_round_trip() -> None:
    backend = FakeSecureBackend()
    store = SecretStore(backend=backend)

    assert not store.has_api_key()
    store.set_api_key("sk-enterprise-secret")
    assert store.has_api_key()
    assert store.get_api_key() == "sk-enterprise-secret"
    assert store.status.secure
    store.delete_api_key()
    assert store.get_api_key() is None


def test_default_fallback_never_persists_plaintext(tmp_path: Path) -> None:
    store = SecretStore(data_dir=tmp_path)
    secret = "sk-not-plaintext-in-any-file-123456"
    store.set_api_key(secret)

    assert store.get_api_key() == secret
    assert store.status.secure
    if store.status.persistent:
        payload = b"".join(path.read_bytes() for path in tmp_path.rglob("*") if path.is_file())
        assert secret.encode("utf-8") not in payload


def test_runtime_keyring_failure_switches_to_restricted_fallback(tmp_path: Path) -> None:
    store = SecretStore(data_dir=tmp_path, backend=FailingSystemBackend())
    store.set_api_key("sk-runtime-fallback")
    assert store.get_api_key() == "sk-runtime-fallback"
    assert store.status.backend != "unavailable system vault"
    assert store.status.secure


def test_api_key_cannot_leak_into_sqlite_settings(tmp_path: Path) -> None:
    repository = WorkflowRepository(tmp_path / "state.sqlite3")
    store = SecretStore(backend=FakeSecureBackend())
    store.set_api_key("sk-private-value")
    repository.set_setting("llm_base_url", "https://llm.example/v1")
    repository.set_setting("llm_model", "enterprise-model")

    database_bytes = repository.path.read_bytes()
    assert b"sk-private-value" not in database_bytes
    assert "api_key" not in repository.list_settings()
