"""Akses PostgreSQL Paket 1 dan pembatasan data untuk simulasi CRM."""

import os
from functools import lru_cache

import pandas as pd
import sqlalchemy as sa

from .config import OUT
from .customers import FEATURES


def database_url():
    """Terima satu URL atau konfigurasi DB_* dari lingkungan PostgreSQL."""
    if os.getenv("DATABASE_URL"):
        return sa.engine.make_url(os.environ["DATABASE_URL"])
    keys = ("DB_HOST", "DB_NAME", "DB_USER", "DB_PASSWORD")
    if any(os.getenv(key) for key in keys):
        missing = [key for key in keys if not os.getenv(key)]
        if missing:
            raise ValueError("Konfigurasi database kurang " + ", ".join(missing))
        return sa.URL.create(
            "postgresql+psycopg2",
            host=os.environ["DB_HOST"],
            port=int(os.getenv("DB_PORT") or "5432"),
            database=os.environ["DB_NAME"],
            username=os.environ["DB_USER"],
            password=os.environ["DB_PASSWORD"],
        )
    return sa.URL.create("sqlite", database=str(OUT / "customers.db"))


@lru_cache(maxsize=1)
def engine():
    return sa.create_engine(database_url(), pool_pre_ping=True)


def store(frame, ids):
    # Tabel kedua membatasi tampilan ke data uji tanpa membawa kolom Churn ke dashboard.
    with engine().begin() as db:
        frame.to_sql("customers", db, if_exists="replace", index=False, chunksize=500)
        pd.DataFrame({"customerID": list(ids)}).to_sql(
            "demo_ids", db, if_exists="replace", index=False
        )
        db.execute(
            sa.text('CREATE UNIQUE INDEX customers_id ON customers ("customerID")')
        )


def cohort(customer_id=None):
    columns = ", ".join(f'c."{k}"' for k in ["customerID"] + FEATURES)
    query = f'SELECT {columns} FROM customers c JOIN demo_ids d ON c."customerID" = d."customerID"'
    if customer_id is not None:
        query += ' WHERE c."customerID" = :cid'
    with engine().connect() as conn:
        return pd.read_sql(
            sa.text(query),
            conn,
            params={"cid": customer_id} if customer_id is not None else {},
        )


def profil_pelanggan(customer_id):
    row = cohort(customer_id)
    if row.empty:
        raise KeyError("Pelanggan tidak ada dalam kelompok simulasi")
    return row.to_dict("records")[0]
