"""Load selected definitions from a Python source file without running the module.

The agent definitions of the RQ1 harness are executed in a fresh namespace whose dependencies are supplied
explicitly; nothing else in the file (imports, client set-up, module start-up code) is run. Line numbers are kept,
so tracebacks point into the source file.
"""

from __future__ import annotations
import ast, hashlib, itertools, json, os, sys, tempfile, types
from pathlib import Path

COUNTER = itertools.count()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()


def dump(path, value):
    """Write JSON atomically (temporary file in the same folder, then rename)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.' + path.name + '.', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as f:
            f.write(json.dumps(value, ensure_ascii=False, indent=2, default=str) + '\n')
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def definitions(path, names, ns=None):
    """Execute the top-level functions, classes and assignments called `names` of `path` in namespace `ns`."""
    path = Path(path)
    data = path.read_bytes()
    tree = ast.parse(data)
    wanted = set(names)
    nodes = []
    found = set()
    name = 'rq2_source_' + str(next(COUNTER))
    mod = types.ModuleType(name)
    mod.__dict__.update(ns or {})
    sys.modules[name] = mod
    for n in tree.body:
        ids = {n.name} if isinstance(n, (ast.FunctionDef, ast.ClassDef)) else set()
        if isinstance(n, ast.Assign):
            ids = {x.id for x in n.targets if isinstance(x, ast.Name)}
        if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
            ids = {n.target.id}
        if ids & wanted:
            nodes.append(n)
            found |= ids & wanted
    if found != wanted:
        raise ValueError(f'missing source definitions {path}: {wanted - found}')
    future = ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)
    exec(
        compile(ast.fix_missing_locations(ast.Module(body=[future] + nodes, type_ignores=[])), str(path), 'exec'),
        mod.__dict__,
    )
    return mod.__dict__


def methods(path, class_name, names, ns=None):
    """Execute the methods `names` of class `class_name` in `path` and return them as plain functions."""
    path = Path(path)
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    nodes = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    if {n.name for n in nodes} != set(names):
        raise ValueError('missing source methods')
    env = dict(ns or {})
    future = ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future] + nodes, type_ignores=[])), str(path), 'exec'), env)
    return {n.name: env[n.name] for n in nodes}
