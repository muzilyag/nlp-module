from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

_WEAK_SECRETS = frozenset({
    "",
    "change_me_jwt_secret",
    "change_me_to_random_secret_at_least_16_chars",
    "directaudit-super-secret-key-change-me",
})


@dataclass(frozen=True)
class Settings:
    database_url: str
    jwt_secret: str
    jwt_ttl_seconds: int
    seed_demo_users: bool
    max_upload_bytes: int
    cors_origins: tuple[str, ...]
    cluster_threshold: float
    artifacts_dir: str
    embedding_model_path: str
    generator_model_path: str
    nli_model_path: str
    spellcheck_model_path: str


def _parse_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _parse_cors_origins() -> tuple[str, ...]:
    raw = os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").strip()
    if not raw:
        return ("http://localhost:5173",)
    return tuple(origin.strip() for origin in raw.split(",") if origin.strip())


def _resolve_jwt_secret() -> str:
    secret = os.getenv("JWT_SECRET", "").strip()
    if secret in _WEAK_SECRETS or len(secret) < 16:
        raise RuntimeError("JWT_SECRET must be set in .env to a random string (>= 16 chars)")
    return secret


def _resolve_embedding_model() -> str:
    explicit = os.getenv("EMBEDDING_MODEL_PATH", "").strip()
    if explicit:
        return explicit
    finetuned_dir = Path(os.getenv("FINETUNED_MODEL_DIR", "/app/models_artifacts/rubert-tiny2-finetuned"))
    if finetuned_dir.is_dir() and (finetuned_dir / "config.json").is_file():
        return str(finetuned_dir)
    return "cointegrated/rubert-tiny2"


def _resolve_generator_model() -> str:
    explicit = os.getenv("GENERATOR_MODEL_PATH", "").strip()
    if explicit:
        return explicit
    finetuned_dir = Path(os.getenv("FINETUNED_GEN_DIR", "/app/models_artifacts/rugpt3-ads-finetuned"))
    if finetuned_dir.is_dir() and (finetuned_dir / "config.json").is_file():
        return str(finetuned_dir)
    return "ai-forever/rugpt3small_based_on_gpt2"


def load_settings() -> Settings:
    max_mb = max(1, int(os.getenv("MAX_UPLOAD_MB", "20")))
    return Settings(
        database_url=os.getenv(
            "DATABASE_URL",
            "postgresql+psycopg://directaudit:directaudit_pass@localhost:5432/directaudit",
        ),
        jwt_secret=_resolve_jwt_secret(),
        jwt_ttl_seconds=int(os.getenv("JWT_TTL_SECONDS", "86400")),
        seed_demo_users=_parse_bool("SEED_DEMO_USERS", default=False),
        max_upload_bytes=max_mb * 1024 * 1024,
        cors_origins=_parse_cors_origins(),
        cluster_threshold=float(os.getenv("CLUSTER_THRESHOLD", "0.75")),
        artifacts_dir=os.getenv("ARTIFACTS_DIR", "/app/models_artifacts"),
        embedding_model_path=_resolve_embedding_model(),
        generator_model_path=_resolve_generator_model(),
        nli_model_path=os.getenv("NLI_MODEL_PATH", "cointegrated/rubert-base-cased-nli-threeway"),
        spellcheck_model_path=os.getenv("SPELLCHECK_MODEL_PATH", "ai-forever/sage-fredt5-distilled-95m"),
    )


settings = load_settings()