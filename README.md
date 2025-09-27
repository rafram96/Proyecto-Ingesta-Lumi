# Sistema de IA de Lumi (OCR + RAG + Chatbot)

Un sistema de backend modular de **Generación Aumentada por Recuperación (RAG)** diseñado para ser el cerebro de la plataforma "Lumi". Este sistema combina el preprocesamiento de documentos (incluyendo OCR), la recuperación semántica de información y la potencia de Modelos de Lenguaje Grandes (LLMs) como Google Gemini para proporcionar quizzes, retroalimentación y respuestas de chatbot precisas y contextualizadas.

## Project Structure

```
rag-system/
├── src/                    # Main source code directory
│   ├── __init__.py
│   ├── api/               # API endpoints and interfaces
│   ├── embedding/         # Text embedding functionality
│   ├── generation/        # Text generation components
│   ├── preprocessing/     # Document preprocessing pipeline
│   ├── retrieval/         # Document retrieval components
│   ├── utils/            # Utility functions and helpers
│   └── vector_store/     # Vector database management
├── data/                  # Data storage directory
│   ├── documents/        # Raw documents storage
│   └── embeddings/       # Processed embeddings storage
├── config/               # Configuration files
│   ├── config.yaml       # Main configuration
│   └── .env.template     # Environment variables template
├── tests/                # Test files
├── docs/                 # Documentation
├── scripts/              # Setup and utility scripts
└── requirements.txt      # Python dependencies
```




## Características Principales

-   **Procesamiento de Documentos Asíncrono**: Limpia, estructura (por capítulos) y divide documentos PDF, utilizando **Tesseract OCR** para textos escaneados, todo en segundo plano con **Celery y Redis**.
-   **Embeddings Semánticos**: Genera embeddings de alta calidad usando modelos de vanguardia (ej. de Google o Hugging Face).
-   **Vector Store con `pgvector`**: Almacenamiento y recuperación eficiente de embeddings en una base de datos PostgreSQL.
-   **Recuperación de Información (Retrieval)**: Búsqueda inteligente de fragmentos de texto (`chunks`) basada en similitud semántica, con capacidad de filtrado por metadatos (ej. por capítulo).
-   **Generación de Contenido Contextual**: Integración con **Google Gemini** para generar quizzes, retroalimentación y respuestas de chatbot basadas en el contexto recuperado.
-   **API RESTful**: Interfaz API robusta con FastAPI y Pydantic para una fácil integración con el frontend de Lumi.

## Primeros Pasos

1.  **Clonar el repositorio**
    ```bash
    git clone https://github.com/Software-TutorAI-Comu/rag-system.git
    cd rag-system
    ```

2.  **Instalar dependencias**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Configurar el entorno**
    *   Copia el archivo de plantilla de variables de entorno:
        ```bash
        cp config/.env.template .env
        ```
    *   Edita el archivo `.env` con tus claves de API (Google Gemini, etc.) y la configuración de la base de datos.

4.  **Iniciar el sistema con Docker Compose**
    *   Este comando levantará todos los servicios necesarios: la API de Lumi, el worker de Celery, PostgreSQL y Redis.
    ```bash
    docker-compose up --build -d
    ```

## Configuración

El sistema se configura a través de:
-   `config/config.yaml`: Archivo de configuración principal (parámetros de modelos, etc.).
-   `.env`: Variables de entorno (claves de API, secretos, configuración de conexión a la base de datos).

## Módulos y Arquitectura

### `src/core/` (Lógica de Negocio)
El corazón de la aplicación. Contiene los casos de uso (`use_cases`) que orquestan la lógica de negocio, como `IngestarDocumento` o `ResponderConsultaChat`. Es independiente de frameworks y herramientas externas.

### `src/infrastructure/` (Infraestructura)
Contiene las implementaciones concretas de las herramientas externas. Por ejemplo, `gemini_provider.py` sabe cómo hablar con la API de Google Gemini, y `pgvector_store.py` sabe cómo interactuar con PostgreSQL + pgvector.

### `src/workers/` (Tareas Asíncronas)
Maneja las tareas de larga duración que no deben bloquear la API, como el procesamiento de PDFs (OCR, chunking, embedding). Utiliza **Celery** como gestor de tareas.

### `src/api/` (API)
Proporciona los endpoints RESTful con **FastAPI** para la interacción con el sistema. Se encarga de la validación de datos de entrada/salida a través de esquemas Pydantic.

## Contribuciones

1.  Haz un "Fork" del repositorio.
2.  Crea una rama para tu nueva característica (`git checkout -b feature/AmazingFeature`).
3.  Realiza tus cambios.
4.  Añade pruebas para tus cambios.
5.  Envía un "Pull Request".

## Licencia

Este proyecto es de código abierto y está disponible bajo la Licencia MIT.