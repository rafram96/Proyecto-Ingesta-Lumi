import logging

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base

from infrastructure.config import settings

# Crear el motor de la base de datos
engine = create_engine(settings.DATABASE_URL, pool_pre_ping=True)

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