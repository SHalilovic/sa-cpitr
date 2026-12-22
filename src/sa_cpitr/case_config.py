"""Read each PINN case script's own CLI configuration.

The case scripts (src/caseN_*.py) are the single source of their
configuration.  Each one configures itself inside its
`if __name__ == "__main__":` block: extra `add_argument` calls (--nu,
--wave_c, ...), a `set_defaults` call that sets the case-specific width /
n_cert / alpha / delta0, and the constructor argument (e.g.
`SemilinearCase(a.p)`).  The drivers (src/run_campaign.py, src/run_ood.py,
analysis/field_tools.py) use this module to configure a case exactly as its
script does, so a case run through a driver uses the same network width,
certification grid and problem constants as the standalone script, and the
settings are never duplicated.

The settings are extracted from the source with `ast`.  Nothing is executed:
only literal arguments are evaluated, and `type=float`-style names are
resolved against a small whitelist.
"""
from __future__ import annotations

import ast
import os
from typing import List, Optional, Tuple

_TYPES = {"float": float, "int": int, "str": str, "bool": bool}


def _lit(node):
    """Evaluate a literal argument node; resolve bare names like `float`."""
    if isinstance(node, ast.Name) and node.id in _TYPES:
        return _TYPES[node.id]
    return ast.literal_eval(node)


def _is_main_guard(node) -> bool:
    if not isinstance(node, ast.If):
        return False
    t = node.test
    return (isinstance(t, ast.Compare)
            and isinstance(t.left, ast.Name) and t.left.id == "__name__"
            and len(t.comparators) == 1
            and getattr(t.comparators[0], "value", None) == "__main__")


class CaseConfig:
    """add_argument calls, set_defaults, and the constructor argument."""

    def __init__(self, add_args=None, defaults=None, ctor_attr=None,
                 source=""):
        self.add_args: List[Tuple[tuple, dict]] = add_args or []
        self.defaults: dict = defaults or {}
        self.ctor_attr: Optional[str] = ctor_attr
        self.source = source

    def apply(self, parser) -> None:
        """Add this case's own options and defaults to a parser."""
        for args, kwargs in self.add_args:
            try:
                parser.add_argument(*args, **kwargs)
            except Exception:                         # already defined: keep
                pass
        if self.defaults:
            parser.set_defaults(**self.defaults)

    def build(self, cls, args):
        """Instantiate the case exactly as its own __main__ block does."""
        if self.ctor_attr and hasattr(args, self.ctor_attr):
            return cls(getattr(args, self.ctor_attr))
        return cls()

    def describe(self) -> str:
        """One-line summary of the extracted configuration (for logs)."""
        flags = ",".join(a[0][0] for a in self.add_args) or "-"
        dfl = ",".join(f"{k}={v}" for k, v in sorted(self.defaults.items())) or "-"
        ctor = f"({self.ctor_attr})" if self.ctor_attr else "()"
        return f"flags[{flags}]  set_defaults[{dfl}]  ctor{ctor}"


def read_case_config(module_name: str, src_dir: str) -> CaseConfig:
    """Read `<src_dir>/<module_name>.py` and extract its __main__ configuration."""
    path = os.path.join(src_dir, module_name + ".py")
    with open(path, "r", encoding="utf-8") as fh:
        src = fh.read()
    tree = ast.parse(src, filename=path)
    block = None
    for node in tree.body:
        if _is_main_guard(node):
            block = node.body
            break
    if block is None:
        return CaseConfig(source=path)

    add_args, defaults, ctor_attr = [], {}, None
    for stmt in block:
        for node in ast.walk(stmt):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            name = getattr(fn, "attr", None) or getattr(fn, "id", None)
            if name == "add_argument":
                try:
                    a = tuple(_lit(x) for x in node.args)
                    kw = {k.arg: _lit(k.value) for k in node.keywords}
                    add_args.append((a, kw))
                except Exception:                     # noqa: BLE001
                    pass
            elif name == "set_defaults":
                for k in node.keywords:
                    try:
                        defaults[k.arg] = _lit(k.value)
                    except Exception:                 # noqa: BLE001
                        pass
            elif name == "run_cpitr" and node.args:
                first = node.args[0]
                if isinstance(first, ast.Call) and first.args:
                    arg0 = first.args[0]
                    if isinstance(arg0, ast.Attribute):
                        ctor_attr = arg0.attr
    return CaseConfig(add_args, defaults, ctor_attr, source=path)
