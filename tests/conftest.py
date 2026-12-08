"""Shared fixtures.

The sample project is written to a temporary directory rather than checked in,
so tests exercise the real filesystem walk, ignore rules and encoding handling
instead of a mocked stand-in.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from vectorlens import HashingEmbedder, SearchEngine

SAMPLE_AUTH = '''
"""Authentication helpers for the example service."""

import hashlib
import secrets

TOKEN_BYTES = 32


def generate_token(length: int = TOKEN_BYTES) -> str:
    """Create a cryptographically random session token."""
    return secrets.token_hex(length)


def hash_password(password: str, salt: bytes) -> str:
    """Derive a storage-safe hash from a plaintext password."""
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 200_000).hex()


class SessionStore:
    """Keeps active sessions in memory."""

    def __init__(self, ttl_seconds: int = 3600) -> None:
        self.ttl_seconds = ttl_seconds
        self._sessions: dict[str, float] = {}

    def create_session(self, user_id: str, now: float) -> str:
        """Register a new session and return its token."""
        token = generate_token()
        self._sessions[token] = now + self.ttl_seconds
        return token

    def is_valid(self, token: str, now: float) -> bool:
        """Whether a token exists and has not expired."""
        expiry = self._sessions.get(token)
        return expiry is not None and expiry > now

    def purge_expired(self, now: float) -> int:
        """Drop expired sessions, returning how many were removed."""
        stale = [token for token, expiry in self._sessions.items() if expiry <= now]
        for token in stale:
            del self._sessions[token]
        return len(stale)
'''

SAMPLE_BILLING = '''
"""Invoice totals and tax handling."""

from decimal import Decimal

STANDARD_RATE = Decimal("0.20")


def calculateInvoiceTotal(lineItems, taxRate=STANDARD_RATE):
    """Sum line items and apply tax. Named in camelCase on purpose."""
    subtotal = sum(Decimal(str(item)) for item in lineItems)
    return subtotal * (1 + taxRate)


class RetryPolicy:
    """Exponential backoff configuration for payment retries."""

    def __init__(self, max_attempts: int = 3, base_delay: float = 0.5) -> None:
        self.max_attempts = max_attempts
        self.base_delay = base_delay

    def delay_for(self, attempt: int) -> float:
        """Delay before the given attempt number."""
        return self.base_delay * (2 ** max(attempt - 1, 0))
'''

SAMPLE_README = """
# Example service

Handles authentication and billing for the demo application.
Payment retries use exponential backoff.
"""

SAMPLE_GO = """
package main

func ParseHeader(raw []byte) (Header, error) {
	// Parses a wire-format header.
	return Header{}, nil
}
"""


@pytest.fixture
def sample_project(tmp_path: Path) -> Path:
    """A small multi-language project, including files that must be ignored."""
    root = tmp_path / "project"
    (root / "app").mkdir(parents=True)
    (root / "node_modules" / "left-pad").mkdir(parents=True)
    (root / "__pycache__").mkdir(parents=True)

    (root / "app" / "auth.py").write_text(SAMPLE_AUTH, encoding="utf-8")
    (root / "app" / "billing.py").write_text(SAMPLE_BILLING, encoding="utf-8")
    (root / "README.md").write_text(SAMPLE_README, encoding="utf-8")
    (root / "parser.go").write_text(SAMPLE_GO, encoding="utf-8")

    # Must be skipped by the walker.
    (root / "node_modules" / "left-pad" / "index.js").write_text("module.exports=1", "utf-8")
    (root / "__pycache__" / "auth.pyc").write_text("binary-ish", "utf-8")
    (root / "package-lock.json").write_text("{}", "utf-8")
    (root / ".hidden.py").write_text("secret = 1", "utf-8")
    return root


@pytest.fixture
def engine(sample_project: Path) -> SearchEngine:
    """A search engine with the sample project already indexed."""
    search = SearchEngine(HashingEmbedder(128), seed=7)
    search.index_paths(sample_project)
    return search


@pytest.fixture
def random_vectors() -> np.ndarray:
    """Deterministic vectors for index-level tests."""
    return np.random.default_rng(1234).normal(size=(300, 32)).astype(np.float32)
