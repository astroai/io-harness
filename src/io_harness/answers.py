"""Bring the answers of all libraries into one form, keep them in a file, and compare them.

A tensor of PyTorch, an array of NumPy or JAX, an Arrow table and a list of strings can say the same thing. `plain`
turns each of them into a flat dictionary from a path such as "NAME/text" to a NumPy array or a Python value. It does
not hide a difference: another type of number, another order of columns and a missing value stay visible.

The rules:

exact   the same structure, types and shapes, and the same bits. All NaN count as equal
named   the same, but the names of a dictionary may come in another order
values  the types may differ as long as every value is exactly the same
close   floating-point numbers may differ by two units in the last place of the less precise type
near    floating-point numbers may differ by 0.00001, or by that share of the number if it is larger than 1. This is for
        statistics, which depend on the order in which numbers are added
0.25    a number: floating-point numbers may differ by so much, for codecs that lose digits
"""

import json
import math
import sys

import numpy as np

NEAR = 1e-5


class Parts(dict):
    """Arrays that are one thing together, such as the lengths and the letters of a column with text."""


def plain(answer):
    """{path: array or value} for any answer."""
    leaves = {}
    _flatten("", answer, leaves)
    return leaves


def _flatten(path, answer, leaves):
    below = f"{path}/" if path else ""
    answer = _to_numpy(answer)
    if isinstance(answer, dict):
        if not isinstance(answer, Parts):
            leaves[f"{below}keys"] = [str(key) for key in answer]
        for key, value in answer.items():
            _flatten(f"{below}{key}", value, leaves)
    elif isinstance(answer, np.ndarray):
        if answer.dtype.names:
            _flatten(path, {name: answer[name] for name in answer.dtype.names}, leaves)
        elif answer.dtype.kind in "SUT":
            _text(path, answer, leaves)
        elif answer.dtype.kind == "O":
            _flatten(path, answer.tolist(), leaves)
        else:
            native = answer.dtype.newbyteorder("=")
            leaves[path or "answer"] = np.ascontiguousarray(answer.astype(native, copy=False)).reshape(answer.shape)
    elif isinstance(answer, list | tuple):
        _sequence(path, [_to_numpy(item) for item in answer], leaves)
    elif _is_plain(answer):
        leaves[path or "answer"] = answer
    elif isinstance(answer, complex):
        leaves[path or "answer"] = [answer.real, answer.imag]
    else:
        raise TypeError(f"{path or 'the answer'} is a {type(answer).__name__}, which has no plain form")


def _sequence(path, items, leaves):
    below = f"{path}/" if path else ""
    if items and all(isinstance(item, str) for item in items):
        _text(path, items, leaves)
    elif items and all(isinstance(item, np.ndarray) and item.ndim == 1 for item in items) and _one_type(items):
        # rows of different lengths, as a column with variable-length arrays has them
        leaves[f"{below}lengths"] = np.array([len(item) for item in items], "i8")
        _flatten(f"{below}values", np.concatenate(items), leaves)
    elif _is_plain(items):
        leaves[path or "answer"] = items
    else:
        leaves[f"{below}length"] = len(items)
        for i, item in enumerate(items):
            _flatten(f"{below}{i}", item, leaves)


def _is_plain(answer):
    """Whether it is one value of Python, or lists of such values, as headers are."""
    if isinstance(answer, list | tuple):
        return all(_is_plain(item) for item in answer)
    return answer is None or isinstance(answer, bool | int | float | str)


def _one_type(items):
    return len({item.dtype.newbyteorder("=") for item in items}) == 1 and items[0].dtype.kind not in "SUTO"


def _text(path, items, leaves):
    """Strings as the bytes of all of them, one after the other, and their lengths."""
    below = f"{path}/" if path else ""
    if isinstance(items, np.ndarray):
        if items.ndim != 1:
            leaves[f"{below}shape"] = list(items.shape)
            items = items.reshape(-1)
        if items.dtype.kind == "S" and items.size:
            letters = np.ascontiguousarray(items).view("u1").reshape(len(items), -1)
            lengths = np.char.str_len(items)
            leaves[f"{below}lengths"] = lengths.astype("i8")
            leaves[f"{below}text"] = letters[np.arange(letters.shape[1]) < lengths[:, None]]
            return
        items = items.tolist()
    parts = [item if isinstance(item, bytes) else item.encode() for item in items]
    leaves[f"{below}lengths"] = np.array([len(part) for part in parts], "i8")
    leaves[f"{below}text"] = np.frombuffer(b"".join(parts), "u1")


def _to_numpy(answer):
    """Arrays of other libraries as arrays of NumPy, and what holds several of them as dictionaries."""
    module = type(answer).__module__.partition(".")[0]
    if isinstance(answer, np.ma.MaskedArray):
        valid = ~np.ma.getmaskarray(answer)
        return np.asarray(answer) if valid.all() else Parts(valid=valid, values=answer.data[valid])
    if isinstance(answer, np.generic):
        return answer.item()
    if isinstance(answer, bytes | bytearray | memoryview):
        return np.frombuffer(answer, "u1")
    if module == "torch":
        if str(answer.dtype) == "torch.bfloat16":  # which NumPy does not have
            return Parts(bfloat16=answer.detach().cpu().view(sys.modules["torch"].int16).numpy())
        return answer.detach().cpu().resolve_conj().resolve_neg().numpy()
    if module == "pyarrow":
        return _from_arrow(answer)
    if module in ("jax", "jaxlib"):
        return np.asarray(answer)
    return answer


def _from_arrow(answer):
    import pyarrow as pa

    if isinstance(answer, pa.Table | pa.RecordBatch):
        return dict(zip(answer.schema.names, answer.columns, strict=True))
    if isinstance(answer, pa.Scalar):
        return answer.as_py()
    if isinstance(answer, pa.ChunkedArray):
        answer = answer.combine_chunks()
        if isinstance(answer, pa.ChunkedArray):  # of older versions
            answer = pa.concat_arrays(answer.chunks)
    if answer.null_count:
        valid = answer.is_valid().to_numpy(zero_copy_only=False)
        return Parts(valid=valid, values=_from_arrow(answer.drop_null()))
    kind = answer.type
    if pa.types.is_fixed_size_list(kind):
        return np.asarray(_to_numpy(answer.flatten())).reshape(len(answer), kind.list_size)
    if pa.types.is_list(kind) or pa.types.is_large_list(kind):
        lengths = answer.value_lengths().to_numpy(zero_copy_only=False).astype("i8")
        return Parts(lengths=lengths, values=_to_numpy(answer.flatten()))
    if pa.types.is_dictionary(kind):
        return _from_arrow(answer.dictionary_decode())
    if pa.types.is_string(kind) or pa.types.is_large_string(kind) or pa.types.is_binary(kind):
        return _arrow_text(answer.cast(pa.large_binary()))
    return answer.to_numpy(zero_copy_only=False)


def _arrow_text(answer):
    _, ends, letters = answer.buffers()
    ends = np.frombuffer(ends, "i8", len(answer) + 1, 8 * answer.offset)
    letters = np.frombuffer(letters, "u1") if letters else np.empty(0, "u1")
    return Parts(lengths=np.diff(ends), text=letters[ends[0] : ends[-1]])


# ---- files -----------------------------------------------------------------------------------------------------------


def save(path, answer):
    leaves = plain(answer)
    arrays = {f"a:{name}": leaf for name, leaf in leaves.items() if isinstance(leaf, np.ndarray)}
    rest = {name: leaf for name, leaf in leaves.items() if not isinstance(leaf, np.ndarray)}
    with open(path, "wb") as file:
        np.savez(file, **arrays, j=np.frombuffer(json.dumps(rest).encode(), "u1"))


def load(path):
    with np.load(path, allow_pickle=False) as kept:
        leaves = json.loads(kept["j"].tobytes())
        return leaves | {name[2:]: kept[name] for name in kept.files if name != "j"}


# ---- comparison ------------------------------------------------------------------------------------------------------


def difference(truth, answer, rule="exact"):
    """None when `answer` agrees with `truth`, or a sentence about the first thing that does not. Both are plain."""
    if rule == "named":
        return difference(_in_order(truth), _in_order(answer))
    if (kinds := _keys(truth)) != (others := _keys(answer)):
        missing, extra = kinds - others, others - kinds
        return "; ".join(
            f"{what}: {', '.join(sorted(names)[:5])}{' ...' if len(names) > 5 else ''}"
            for what, names in (("missing", missing), ("not in the truth", extra))
            if names
        )
    for name, expected in truth.items():
        got = answer[name]
        if isinstance(expected, np.ndarray) and isinstance(got, np.ndarray):
            wrong = _arrays_differ(expected, got, rule)
        elif isinstance(expected, np.ndarray) or isinstance(got, np.ndarray):
            wrong = f"{_kind(got)} instead of {_kind(expected)}"
        else:
            wrong = _values_differ(expected, got, rule)
        if wrong:
            return f"{name}: {wrong}"
    return None


def are_alike(one, other):
    """Whether two answers have the same names, types and shapes, so that they can only differ in their numbers."""
    return {name: _kind(what) for name, what in one.items()} == {name: _kind(what) for name, what in other.items()}


def _in_order(leaves):
    return {name: sorted(what) if name.split("/")[-1] == "keys" else what for name, what in leaves.items()}


def _keys(leaves):
    return set(leaves)


def _kind(leaf):
    return f"{leaf.dtype} {leaf.shape}" if isinstance(leaf, np.ndarray) else f"the {type(leaf).__name__} {leaf!r}"[:60]


def _values_differ(expected, got, rule):
    if isinstance(expected, list) and isinstance(got, list):
        for i, (a, b) in enumerate(zip(expected, got, strict=False)):
            if wrong := _values_differ(a, b, rule):
                return f"[{i}]{'' if wrong.startswith('[') else ' is '}{wrong}"
        return f"{len(got)} items instead of {len(expected)}" if len(expected) != len(got) else None
    numbers = all(isinstance(value, int | float) for value in (expected, got))
    same_type = type(expected) is type(got) or (rule != "exact" and numbers)
    if same_type and (expected == got or (numbers and math.isnan(expected) and math.isnan(got))):
        return None
    if same_type and rule == "close" and numbers and math.isclose(expected, got, rel_tol=2**-51):
        return None
    is_whole = isinstance(expected, int) and isinstance(got, int)
    if (
        same_type
        and rule == "near"
        and numbers
        and abs(expected - got) <= NEAR * max(1, abs(expected)) * (not is_whole)
    ):
        return None
    return f"{got!r} instead of {expected!r}"[:200]


def _arrays_differ(expected, got, rule):
    if expected.shape != got.shape:
        return f"shape {got.shape} instead of {expected.shape}"
    a, b = expected.reshape(-1), got.reshape(-1)
    if expected.dtype != got.dtype and rule not in ("values", "close"):
        same = {a.dtype.kind, b.dtype.kind} <= {*"biufc"} and not _unequal(a, b, "close").any()
        return f"{got.dtype} instead of {expected.dtype}" + ", but the same numbers" * bool(same)
    wrong, first, step = 0, None, 1 << 24
    for start in range(0, a.size, step):  # in pieces, because a mask of everything would need much memory
        bad = _unequal(a[start : start + step], b[start : start + step], rule)
        if n := int(np.count_nonzero(bad)):
            first = start + int(bad.argmax()) if first is None else first
            wrong += n
    if not wrong:
        return None
    place = tuple(int(i) for i in np.unravel_index(first, expected.shape))
    return f"{wrong:,} of {a.size:,} differ, the first at {place}: {b[first]} instead of {a[first]}"


def _unequal(a, b, rule):
    with np.errstate(all="ignore"):
        if rule == "exact":
            if a.dtype.kind in "fc":
                numbers = a.view(f"f{a.dtype.itemsize // (2 if a.dtype.kind == 'c' else 1)}")
                others = b.view(numbers.dtype)
                bits = f"u{numbers.dtype.itemsize}"
                bad = (numbers.view(bits) != others.view(bits)) & ~(np.isnan(numbers) & np.isnan(others))
                return bad.reshape(a.size, -1).any(1)
            return a != b
        both_nan = np.isnan(a) & np.isnan(b) if {a.dtype.kind, b.dtype.kind} & {*"fc"} else False
        wide = "c16" if "c" in (a.dtype.kind, b.dtype.kind) else "f8"
        if isinstance(rule, float):
            return ~((np.abs(a.astype(wide) - b.astype(wide)) <= rule) | both_nan)
        if rule == "near" and {a.dtype.kind, b.dtype.kind} & {*"fc"}:
            x, y = a.astype(wide), b.astype(wide)
            return ~((np.abs(x - y) <= NEAR * np.maximum(1, np.abs(x))) | (x == y) | both_nan)
        if rule == "values":  # equal after a conversion in either direction, so nothing was lost
            return ~((a.astype(b.dtype) == b) & (b.astype(a.dtype) == a) | both_nan)
        coarse = min((x.dtype for x in (a, b) if x.dtype.kind in "fc"), key=lambda t: t.itemsize, default=None)
        if coarse is None:
            return a != b
        x, y = a.astype(coarse), b.astype(coarse)
        near = np.abs(x - y) <= 2 * np.spacing(np.maximum(np.abs(x), np.abs(y)))
        return ~(near | (x == y) | both_nan)
