"""
Procesar documento use case removed.

Business logic was simplified out of the core. Reimplement in
infrastructure if document processing is required.
"""

def _removed(*args, **kwargs):
    raise RuntimeError("ProcesarDocumento use case removed — implement in infrastructure if needed")

execute = _removed