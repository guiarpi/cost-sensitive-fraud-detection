"""PostgreSQL connection from environment variables (.env)."""

from __future__ import annotations

import os

from dotenv import load_dotenv


def skip_db() -> bool:
    """True when SKIP_DB=1 — notebooks 04, 05 and 07 then run without PostgreSQL."""
    return os.getenv("SKIP_DB", "0") == "1"


def get_engine():
    """SQLAlchemy engine built from DB_HOST/DB_PORT/DB_NAME/DB_USER/DB_PASS.

    Copy ``.env.example`` to ``.env`` and fill it in. Credentials never live in code.
    """
    from sqlalchemy import URL, create_engine

    load_dotenv(override=True)
    url = URL.create(
        "postgresql+psycopg2",
        username=os.getenv("DB_USER", "postgres"),
        password=os.getenv("DB_PASS"),
        host=os.getenv("DB_HOST", "localhost"),
        port=int(os.getenv("DB_PORT", "5432")),
        database=os.getenv("DB_NAME", "fraud_detection"),
    )
    return create_engine(url)


def persist(frames: dict, if_exists: str = "replace") -> None:
    """Write {table_name: DataFrame} to PostgreSQL, or skip cleanly when SKIP_DB=1."""
    if skip_db():
        print(f"SKIP_DB=1 — not writing: {', '.join(frames)}")
        return
    engine = get_engine()
    for name, frame in frames.items():
        frame.to_sql(name, engine, if_exists=if_exists, index=False)
    print(f"Written to PostgreSQL: {', '.join(frames)}")
