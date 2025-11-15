from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base

from infrastructure.config import settings

# Declarar una base para los modelos ORM
Base = declarative_base()

_engine = None
_SessionLocal = None


def _ensure_engine():
    global _engine, _SessionLocal
    if _engine is not None and _SessionLocal is not None:
        return _engine

    database_url = settings.DATABASE_URL
    if not database_url:
        raise RuntimeError("DATABASE_URL no está configurada")

    _engine = create_engine(database_url, pool_pre_ping=True)
    _SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=_engine)
    return _engine


def _get_session_factory():
    global _SessionLocal
    if _SessionLocal is None:
        _ensure_engine()
    return _SessionLocal


def get_db():
    SessionFactory = _get_session_factory()
    db = SessionFactory()
    try:
        yield db
    finally:
        db.close()


def create_all_tables():
    engine = _ensure_engine()
    Base.metadata.create_all(bind=engine)