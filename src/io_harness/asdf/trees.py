"""Trees of ASDF files in a form that can be compared."""

import datetime


def plain(tree, is_array):
    """The tree without its arrays, of dictionaries, lists, texts and numbers and nothing that is derived from them."""
    if is_array(tree):
        return None
    if isinstance(tree, dict):
        return {str(key): plain(value, is_array) for key, value in tree.items()}
    if isinstance(tree, list | tuple):
        return [plain(value, is_array) for value in tree]
    if isinstance(tree, datetime.date):  # a datetime is one too
        return tree.isoformat()
    return str(tree) if isinstance(tree, str) else tree


def everything(tree, path=""):
    """(path, object) of all that is in a tree, but not of the tree itself."""
    items = tree.items() if isinstance(tree, dict) else enumerate(tree) if isinstance(tree, list | tuple) else ()
    for key, value in items:
        yield f"{path}{key}", value
        yield from everything(value, f"{path}{key}/")


def at(tree, path):
    """What a tree has at a path."""
    for key in path.split("/"):
        if isinstance(tree, list | tuple):
            tree = tree[int(key)]
        elif key in tree:
            tree = tree[key]
        else:  # it can be a number
            tree = next((value for name, value in tree.items() if str(name) == key), None)
    return tree
