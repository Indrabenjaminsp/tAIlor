"""Pone `src/` en sys.path para que los tests importen los modulos del sistema.

Ninguno de estos tests llama al LLM ni genera patrones: todo lo que se prueba
aqui es codigo determinista.
"""

import sys
from pathlib import Path

RAIZ_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ_REPO / "src"))
