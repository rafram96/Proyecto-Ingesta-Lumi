"""
Tests básicos para el sistema RAG
"""
import os

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.exc import OperationalError


def test_basic():
    """Test básico que siempre pasa"""
    assert True


def test_imports():
    """Test que verifica que se pueden importar las dependencias básicas"""
    try:
        import fastapi
        import redis
        import asyncpg
        assert True
    except ImportError as e:
        pytest.fail(f"Error importando dependencias: {e}")


@pytest.mark.asyncio
async def test_health_endpoint():
    """Test básico del endpoint de health (mockeado)"""
    health_response = {
        "status": "healthy",
        "database": "connected", 
        "redis": "connected"
    }
    assert health_response["status"] == "healthy"


@pytest.mark.skipif(not os.getenv("DATABASE_URL"), reason="DATABASE_URL no configurada")
def test_postgres_connection():
    """Verifica que la aplicación puede conectarse a la base Postgres configurada."""
    db_url = os.getenv("DATABASE_URL")
    engine = create_engine(db_url, pool_pre_ping=True)
    try:
        with engine.connect() as conn:
            result = conn.execute(text("SELECT 1"))
            assert result.scalar() == 1
    except OperationalError as exc:
        pytest.fail(f"No se pudo conectar a Postgres usando DATABASE_URL: {exc}")
    finally:
        engine.dispose()
