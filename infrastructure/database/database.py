import logging
import os

from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker, declarative_base

from infrastructure.config import settings

DB_SCHEMA_DEFAULT = os.getenv("DB_SCHEMA_DEFAULT", "group3_schema").strip()

# Crear el motor de la base de datos
engine = create_engine(settings.DATABASE_URL, pool_pre_ping=True)


@event.listens_for(engine, "connect")
def _configure_search_path(dbapi_connection, connection_record):
    """Ensure connections search the desired schema first."""
    if not DB_SCHEMA_DEFAULT:
        return
    safe_schema = DB_SCHEMA_DEFAULT.replace('"', '""')
    statement = f'SET search_path TO "{safe_schema}", public'
    try:
        cursor = dbapi_connection.cursor()
        cursor.execute(statement)
        cursor.close()
    except Exception as exc:  # pragma: no cover
        logging.getLogger(__name__).warning(
            "No se pudo establecer search_path a %s: %s", DB_SCHEMA_DEFAULT, exc
        )

# Crear una clase Session
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Declarar una base para los modelos ORM
Base = declarative_base()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def create_all_tables():
    Base.metadata.create_all(bind=engine)