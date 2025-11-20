import os
import logging
import asyncio
import time
from typing import Optional, List, Dict, Any

from fastapi import FastAPI, APIRouter, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sqlalchemy import text, inspect
from sqlalchemy.engine.url import make_url

try:
    import google.generativeai as genai
except Exception:
    genai = None

from infrastructure.config import settings
from infrastructure.database.database import engine

API_ROOT = os.getenv("API_ROOT_PATH", "")

app = FastAPI(title="RAG System API", version="1.0.0", root_path=API_ROOT)
DEFAULT_DB_SCHEMA = os.getenv("DB_SCHEMA_DEFAULT")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

router = APIRouter(prefix="/grupo3-rag")


class PromptRequest(BaseModel):
    prompt: str
    max_tokens: Optional[int] = 500


class LLMResponse(BaseModel):
    response: str
    model: str


class DBHealthResponse(BaseModel):
    status: str
    latency_ms: float
    database: dict


class DBInfoResponse(BaseModel):
    status: str
    database: dict


class DBTableInfo(BaseModel):
    schema: str
    table: str
    columns: List[str]
    rows: int


class DBTablePreview(BaseModel):
    schema: str
    table: str
    rows_returned: int
    total_rows: int
    data: List[dict]


class SchemaComplianceResponse(BaseModel):
    status: str
    schema: str
    table: str
    column_profesor_id_present: bool
    compliance: bool
    detail: Optional[str] = None


class EmbeddingFixResponse(BaseModel):
    status: str
    schema: str
    table: str
    column: str
    detail: str


class UserStudentLink(BaseModel):
    schema: str
    usuario: Dict[str, Any]
    estudiante: Optional[Dict[str, Any]]


class ProfessorAssignment(BaseModel):
    schema: str
    profesor: Dict[str, Any]
    aulas: List[Dict[str, Any]]


def _get_gemini_client():
    if genai is None:
        raise RuntimeError("google.generativeai SDK not installed")

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not set")

    # genai.Client exists in newer SDKs
    try:
        client = genai.Client()
    except Exception:
        # Fallback: configure global
        genai.configure(api_key=api_key)
        client = genai

    return client


@router.get("/health")
async def health():
    return {"status": "ok"}


def _database_metadata() -> dict:
    try:
        url = make_url(settings.DATABASE_URL)
        return {
            "driver": url.get_driver_name(),
            "database": url.database,
            "host": url.host,
            "port": url.port,
        }
    except Exception:
        return {"database": "unknown"}


async def _ping_database() -> float:
    start = time.perf_counter()

    def _run_ping():
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))

    await asyncio.to_thread(_run_ping)
    elapsed = (time.perf_counter() - start) * 1000
    return round(elapsed, 2)


@router.get("/health/db", response_model=DBHealthResponse)
async def db_health():
    try:
        latency = await _ping_database()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Database unreachable: {exc}")

    return DBHealthResponse(status="ok", latency_ms=latency, database=_database_metadata())


@router.get("/health/db/info", response_model=DBInfoResponse)
async def db_health_info():
    def _fetch_info():
        with engine.connect() as connection:
            current_db = connection.execute(text("SELECT current_database()"))
            db_name = current_db.scalar() or "unknown"
            server_version = connection.execute(text("SHOW server_version")).scalar()
            search_path = connection.execute(text("SHOW search_path")).scalar()
        return {
            "name": db_name,
            "server_version": server_version,
            "search_path": search_path,
        }

    try:
        info = await asyncio.to_thread(_fetch_info)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Database info unavailable: {exc}")

    payload = _database_metadata()
    payload.update(info)
    return DBInfoResponse(status="ok", database=payload)


def _non_system_schemas(insp) -> List[str]:
    excluded = {"information_schema", "pg_catalog"}
    return [schema for schema in insp.get_schema_names() if schema not in excluded]


def _resolve_schema_with_tables(tables: List[str], preferred: Optional[str] = None) -> str:
    insp = inspect(engine)
    candidates = []
    if preferred:
        candidates.append(preferred)
    candidates.extend([sch for sch in _non_system_schemas(insp) if sch not in candidates])

    for sch in candidates:
        table_names = set(insp.get_table_names(schema=sch))
        if all(tbl in table_names for tbl in tables):
            return sch

    raise ValueError(
        f"No se encontró un esquema con las tablas requeridas: {', '.join(tables)}"
    )


@router.get("/health/db/tables", response_model=List[DBTableInfo])
async def db_tables(
    schema: Optional[str] = Query(default=None, description="Schema específico a inspeccionar"),
):
    def _collect_tables():
        insp = inspect(engine)
        target_schemas = [schema] if schema else _non_system_schemas(insp)
        info: List[DBTableInfo] = []
        with engine.connect() as connection:
            for sch in target_schemas:
                tables = insp.get_table_names(schema=sch)
                for table in tables:
                    columns = [col["name"] for col in insp.get_columns(table, schema=sch)]
                    stmt = text(f'SELECT COUNT(*) FROM "{sch}"."{table}"')
                    row_count = connection.execute(stmt).scalar() or 0
                    info.append(DBTableInfo(schema=sch, table=table, columns=columns, rows=row_count))
        return info

    try:
        return await asyncio.to_thread(_collect_tables)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Could not list tables: {exc}")


@router.get("/health/db/table/{table_name}", response_model=DBTablePreview)
async def db_table_preview(
    table_name: str,
    schema: Optional[str] = Query(default=None, description="Schema al que pertenece la tabla"),
    limit: int = Query(default=10, ge=1, le=100, description="Número máximo de filas a devolver"),
    email: Optional[str] = Query(
        default=None,
        description="Filtro exacto por correo (solo aplica para la tabla 'usuario')",
    ),
):
    def _preview():
        insp = inspect(engine)
        target_schema = schema
        if target_schema is None:
            for sch in _non_system_schemas(insp):
                if table_name in insp.get_table_names(schema=sch):
                    target_schema = sch
                    break

        if target_schema is None or table_name not in insp.get_table_names(schema=target_schema):
            raise ValueError("Tabla no encontrada en los esquemas disponibles")

        filters = []
        params = {"limit": limit}
        if email and table_name.lower() == "usuario":
            filters.append("email = :email")
            params["email"] = email

        where_clause = f" WHERE {' AND '.join(filters)}" if filters else ""

        with engine.connect() as connection:
            data_stmt = text(
                f'SELECT * FROM "{target_schema}"."{table_name}"{where_clause} LIMIT :limit'
            ).bindparams(**params)
            rows = connection.execute(data_stmt).mappings().all()
            preview_rows = [dict(row) for row in rows]

            count_stmt = text(
                f'SELECT COUNT(*) FROM "{target_schema}"."{table_name}"{where_clause}'
            ).bindparams(**{k: v for k, v in params.items() if k != "limit"})
            total_rows = connection.execute(count_stmt).scalar() or 0

        return DBTablePreview(
            schema=target_schema,
            table=table_name,
            rows_returned=len(preview_rows),
            total_rows=total_rows,
            data=preview_rows,
        )

    try:
        preview = await asyncio.to_thread(_preview)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"No se pudo consultar la tabla: {exc}")

    return preview


@router.get("/health/db/document-schema", response_model=SchemaComplianceResponse)
async def db_document_schema_check():
    def _check_schema():
        target_schema = _resolve_schema_with_tables([
            "documentotexto"
        ], preferred=DEFAULT_DB_SCHEMA)
        insp = inspect(engine)
        columns = [col["name"] for col in insp.get_columns("documentotexto", schema=target_schema)]
        column_present = "profesor_id" in columns
        return SchemaComplianceResponse(
            status="ok",
            schema=target_schema,
            table="documentotexto",
            column_profesor_id_present=column_present,
            compliance=not column_present,
            detail=(
                "La columna 'profesor_id' aún existe en documentotexto"
                if column_present
                else "El esquema está actualizado y no depende de profesor_id"
            ),
        )

    try:
        return await asyncio.to_thread(_check_schema)
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Verificación de esquema falló: {exc}")


@router.post("/health/db/document-schema/fix", response_model=SchemaComplianceResponse)
async def fix_document_schema():
    def _repair():
        target_schema = _resolve_schema_with_tables(
            ["documentotexto"],
            preferred=DEFAULT_DB_SCHEMA,
        )
        with engine.begin() as connection:
            connection.execute(
                text(
                    f'ALTER TABLE "{target_schema}"."documentotexto" DROP COLUMN IF EXISTS profesor_id'
                )
            )
        return {
            "schema": target_schema,
            "table": "documentotexto",
        }

    try:
        metadata = await asyncio.to_thread(_repair)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"No se pudo actualizar el esquema: {exc}")

    response = SchemaComplianceResponse(
        status="ok",
        schema=metadata["schema"],
        table=metadata["table"],
        column_profesor_id_present=False,
        compliance=True,
        detail="Profesor_id eliminado exitosamente",
    )
    return response


@router.post("/health/db/chunk-embedding/fix", response_model=EmbeddingFixResponse)
async def fix_chunk_embedding():
    def _repair_embedding():
        target_schema = _resolve_schema_with_tables(
            ["chunktexto"],
            preferred=DEFAULT_DB_SCHEMA,
        )
        column = "embedding"
        temp_column = "embedding_temp"
        with engine.begin() as connection:
            connection.execute(
                text(
                    f'ALTER TABLE "{target_schema}"."chunktexto" '
                    f'ADD COLUMN IF NOT EXISTS "{temp_column}" vector(768)'
                )
            )
            connection.execute(
                text(
                    f'UPDATE "{target_schema}"."chunktexto" '
                    f'SET "{temp_column}" = "{column}"::vector'
                )
            )
            connection.execute(
                text(
                    f'ALTER TABLE "{target_schema}"."chunktexto" '
                    f'DROP COLUMN "{column}"'
                )
            )
            connection.execute(
                text(
                    f'ALTER TABLE "{target_schema}"."chunktexto" '
                    f'RENAME COLUMN "{temp_column}" TO "{column}"'
                )
            )
        return {
            "schema": target_schema,
            "table": "chunktexto",
            "column": column,
        }

    try:
        metadata = await asyncio.to_thread(_repair_embedding)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"No se pudo corregir la columna embedding: {exc}")

    return EmbeddingFixResponse(
        status="ok",
        schema=metadata["schema"],
        table=metadata["table"],
        column=metadata["column"],
        detail="La columna embedding ahora usa vector(768)",
    )

@router.get("/health/db/student-lookup", response_model=UserStudentLink)
async def db_student_lookup(
    usuario_id: Optional[int] = Query(
        default=None,
        description="ID numérico de la tabla usuario (al menos uno de usuario_id o email es requerido)",
    ),
    email: Optional[str] = Query(
        default=None,
        description="Correo electrónico exacto registrado en la tabla usuario",
    ),
    schema: Optional[str] = Query(
        default=None,
        description="Schema donde viven las tablas usuario/estudiante (por defecto se intenta detectar)",
    ),
):
    if not usuario_id and not email:
        raise HTTPException(status_code=400, detail="Debe proporcionar usuario_id o email")

    def _lookup():
        target_schema = _resolve_schema_with_tables(
            ["usuario", "estudiante"],
            preferred=schema or DEFAULT_DB_SCHEMA,
        )

        filters = []
        params: Dict[str, Any] = {}
        if usuario_id is not None:
            filters.append("u.usuario_id = :usuario_id")
            params["usuario_id"] = usuario_id
        if email is not None:
            filters.append("LOWER(u.email) = LOWER(:email)")
            params["email"] = email

        where_clause = " AND ".join(filters)

        query = text(
            f'''
            SELECT
                u.usuario_id,
                u.google_id,
                u.email,
                u.nombre_completo,
                u.fecha_creacion,
                u.rol,
                u.rol_determinado,
                s.estudiante_id,
                s.usuario_id AS estudiante_usuario_id,
                s.aula_id,
                s.racha_actual,
                s.lumicoins,
                s.nivel_lector,
                s.ultima_actividad_gamificada,
                s.avatar_equipado_id
            FROM "{target_schema}"."usuario" u
            LEFT JOIN "{target_schema}"."estudiante" s ON s.usuario_id = u.usuario_id
            WHERE {where_clause}
            LIMIT 1
            '''
        )

        with engine.connect() as connection:
            row = connection.execute(query, params).mappings().first()

        if not row:
            raise ValueError("No se encontró un usuario que coincida con los filtros proporcionados")

        user_payload = {
            "usuario_id": row.get("usuario_id"),
            "google_id": row.get("google_id"),
            "email": row.get("email"),
            "nombre_completo": row.get("nombre_completo"),
            "fecha_creacion": row.get("fecha_creacion"),
            "rol": row.get("rol"),
            "rol_determinado": row.get("rol_determinado"),
        }

        estudiante_payload = None
        if row.get("estudiante_id") is not None:
            estudiante_payload = {
                "estudiante_id": row.get("estudiante_id"),
                "usuario_id": row.get("estudiante_usuario_id"),
                "aula_id": row.get("aula_id"),
                "racha_actual": row.get("racha_actual"),
                "lumicoins": row.get("lumicoins"),
                "nivel_lector": row.get("nivel_lector"),
                "ultima_actividad_gamificada": row.get("ultima_actividad_gamificada"),
                "avatar_equipado_id": row.get("avatar_equipado_id"),
            }

        return UserStudentLink(schema=target_schema, usuario=user_payload, estudiante=estudiante_payload)

    try:
        return await asyncio.to_thread(_lookup)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"No se pudo resolver el usuario/estudiante: {exc}")


@router.get("/health/db/professor-lookup", response_model=ProfessorAssignment)
async def db_professor_lookup(
    profesor_id: Optional[int] = Query(
        default=None,
        description="Identificador del profesor (requerido si no se especifica usuario_id)",
    ),
    usuario_id: Optional[int] = Query(
        default=None,
        description="ID del usuario asociado al profesor (opcional)",
    ),
    schema: Optional[str] = Query(
        default=None,
        description="Schema donde viven las tablas profesor y aula",
    ),
):
    if profesor_id is None and usuario_id is None:
        raise HTTPException(status_code=400, detail="Debe proporcionar profesor_id o usuario_id")

    def _lookup():
        target_schema = _resolve_schema_with_tables(
            ["profesor", "aula"],
            preferred=schema or DEFAULT_DB_SCHEMA,
        )

        filters = []
        params: Dict[str, Any] = {}
        if profesor_id is not None:
            filters.append("p.profesor_id = :profesor_id")
            params["profesor_id"] = profesor_id
        if usuario_id is not None:
            filters.append("p.usuario_id = :usuario_id")
            params["usuario_id"] = usuario_id

        where_clause = " AND ".join(filters)

        professor_stmt = text(
            f'''
            SELECT p.profesor_id, p.usuario_id, u.email, u.nombre_completo
            FROM "{target_schema}"."profesor" p
            LEFT JOIN "{target_schema}"."usuario" u ON u.usuario_id = p.usuario_id
            WHERE {where_clause}
            LIMIT 1
            '''
        )

        with engine.connect() as connection:
            professor = connection.execute(professor_stmt, params).mappings().first()

        if not professor:
            raise ValueError("No se encontró un profesor con los parámetros indicados")

        aulas_stmt = text(
            f'''
            SELECT aula_id, nombre_aula, grado_seccion
            FROM "{target_schema}"."aula"
            WHERE profesor_id = :profesor_id
            ORDER BY aula_id
            '''
        )

        with engine.connect() as connection:
            aulas = connection.execute(
                aulas_stmt, {"profesor_id": professor["profesor_id"]}
            ).mappings().all()

        return ProfessorAssignment(
            schema=target_schema,
            profesor=dict(professor),
            aulas=[dict(row) for row in aulas],
        )

    try:
        return await asyncio.to_thread(_lookup)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"No se pudo obtener la asignación del profesor: {exc}")


@router.post("/llm/generate", response_model=LLMResponse)
async def generate(request: PromptRequest):
    try:
        from google import genai
    except Exception:
        raise HTTPException(status_code=503, detail="google.genai SDK is not installed")

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(status_code=503, detail="GEMINI_API_KEY not set")

    def call_genai():
        try:
            try:
                client = genai.Client()
            except Exception:
                try:
                    genai.configure(api_key=api_key)
                except Exception:
                    pass
                client = genai.Client() if hasattr(genai, "Client") else genai

            if hasattr(client, "models"):
                resp = client.models.generate_content(
                    model=os.getenv("RAG_LLM_MODEL", "gemini-2.5-flash"),
                    contents=request.prompt,
                )
            else:
                resp = client.generate_content(
                    model=os.getenv("RAG_LLM_MODEL", "gemini-2.5-flash"),
                    contents=request.prompt,
                )
        except Exception as e:
            raise RuntimeError(f"genai call failed: {e}")

        try:
            text = getattr(resp, "text", None)
            if text:
                return str(text)

            if isinstance(resp, dict):
                candidates = resp.get("candidates") or []
                if candidates and isinstance(candidates[0], dict):
                    return candidates[0].get("content") or candidates[0].get("text") or ""
                return resp.get("text") or str(resp)

            return str(resp)
        except Exception as e:
            raise RuntimeError(f"failed to extract text from genai response: {e}")

    try:
        text = await asyncio.to_thread(call_genai)
    except RuntimeError as e:
        raise HTTPException(status_code=502, detail=f"Error calling Gemini: {e}")
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Unexpected error calling Gemini: {e}")

    return LLMResponse(response=text, model=os.getenv("RAG_LLM_MODEL", "gemini-2.5-flash"))


app.include_router(router)

try:
    from infrastructure.api.documents import router as documents_router
    app.include_router(documents_router)
except Exception:
    logger = logging.getLogger(__name__)
    logger.warning("Could not include documents router: documents module missing or has errors")

try:
    from infrastructure.api.chats import router as chats_router
    app.include_router(chats_router)
except Exception:
    logger = logging.getLogger(__name__)
    logger.warning("Could not include chats router: chats module missing or has errors")

try:
    from infrastructure.api.evaluations import router as evaluations_router
    app.include_router(evaluations_router)
except Exception:
    logger = logging.getLogger(__name__)
    logger.warning("Could not include evaluations router: module missing or has errors")


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("API_PORT", 7001))
    host = os.getenv("API_HOST", "0.0.0.0")
    uvicorn.run("infrastructure.api.fastapi_app:app", host=host, port=port, reload=False)
