"""Portable, root-confined paths and deterministic JSON for experiment assets."""


def _safe_path(root, relative):
    """Reject credential files and escaping paths before any filesystem access."""
    if (
        not isinstance(relative, str)
        or not relative
        or '\\' in relative
        or ':' in relative
        or any(part in ('..', '') or part.casefold() == '.env' for part in relative.split('/'))
    ):
        raise ValueError('Unsafe audit asset path')
    path = root / relative
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError('Audit asset escapes its root')
    for parent in (path, *path.parents):
        if parent == root.parent:
            break
        if parent.is_symlink() or parent.is_junction():
            raise ValueError('Audit assets cannot use filesystem links')
    return path
