"""hkv_gguf: hybrid KV-cache and GGUF tooling for Windows 11.

Public symbols are resolved lazily via :pep:`562` module ``__getattr__`` so that
importing :mod:`hkv_gguf` never fails when an optional submodule (or one of its
third-party dependencies) is unavailable.  Accessing a symbol triggers the
import of its owning submodule on first use and caches the result in the
package namespace.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "TokenEstimator",
    "L4BlockStore",
    "BlockRecord",
    "QBoxHybridIndex",
    "TieredContextManager",
    "SlotKVPager",
    "run_proxy_server",
]

#: Mapping of exported symbol name -> (submodule name, attribute name).
_EXPORTS: dict[str, tuple[str, str]] = {
    "TokenEstimator": ("tokenizer", "TokenEstimator"),
    "L4BlockStore": ("l4_store", "L4BlockStore"),
    "BlockRecord": ("l4_store", "BlockRecord"),
    "QBoxHybridIndex": ("qbox_index", "QBoxHybridIndex"),
    "TieredContextManager": ("context_manager", "TieredContextManager"),
    "SlotKVPager": ("slot_pager", "SlotKVPager"),
    "run_proxy_server": ("proxy", "run_proxy_server"),
}

if TYPE_CHECKING:  # pragma: no cover - static analysis only
    from .context_manager import TieredContextManager
    from .l4_store import BlockRecord, L4BlockStore
    from .proxy import run_proxy_server
    from .qbox_index import QBoxHybridIndex
    from .slot_pager import SlotKVPager
    from .tokenizer import TokenEstimator


def __getattr__(name: str) -> Any:
    """Resolve a public symbol by lazily importing its owning submodule.

    Args:
        name: Name of the attribute being accessed on the package.

    Returns:
        The resolved attribute value.

    Raises:
        AttributeError: If ``name`` is not a known public export, or if the
            owning submodule does not define the expected attribute.
    """
    try:
        module_name, attr_name = _EXPORTS[name]
    except KeyError:
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}"
        ) from None

    module = import_module(f".{module_name}", __name__)
    try:
        value = getattr(module, attr_name)
    except AttributeError as exc:
        raise AttributeError(
            f"module {module.__name__!r} has no attribute {attr_name!r}"
        ) from exc

    # Cache in the package namespace so subsequent lookups bypass __getattr__.
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Return the sorted list of public names for introspection."""
    return sorted(set(globals()) | set(__all__))
