"""Where damage hurts a file of ASDF: in its tree, in the headers of its blocks, and in the index at the end."""

import re

BLOCK, INDEX = b"\xd3BLK", b"#ASDF BLOCK INDEX"


def places(content):
    first = content.find(BLOCK)
    tree = (0, first if first >= 0 else len(content))
    blocks = [(one.start(), one.start() + 128) for one in re.finditer(re.escape(BLOCK), content)][:1000]
    index = content.rfind(INDEX)
    return [tree] * max(1, len(blocks) // 2) + blocks + ([(index, len(content))] if index >= 0 else [])


def edit(path, chance):
    """Change an array where it lies, or write the file anew with one more, which moves the rest. Tells what is new, or
    None if there is nothing to change.
    """
    import warnings

    import asdf
    import numpy as np
    from asdf.tags.core.ndarray import NDArrayType

    from io_harness.asdf import trees

    warnings.simplefilter("ignore")
    some = np.random.default_rng(chance.getrandbits(64))
    known = {"ignore_unrecognized_tag": True, "ignore_missing_extensions": True}
    with asdf.open(path, mode="rw", **known) as file:
        if chance.random() < 0.3:
            file["new"] = some.normal(size=chance.choice((10, 100_000)))
            file.update()
            return "one more array"
        arrays = [(name, node) for name, node in trees.everything(file.tree) if isinstance(node, NDArrayType)]
        found = [name for name, node in arrays if _is_plain(file, node)]
        if not found:
            return None
        name = chance.choice(found)
        values = trees.at(file.tree, name)
        first = chance.randrange(len(values))
        part = np.array(values[first:])
        values[first:] = some.permutation(part.ravel()).reshape(part.shape)
        file.update()
    return f"{name} from {first} on written anew"


def _is_plain(file, node):
    return node.ndim and node.size and node.dtype.kind in "iuf" and not file.get_array_compression(node)
