"""Whether the public names of a package, and the arguments they take, are still there in another version.

    io-harness names PACKAGE OLD_PYTHON NEW_PYTHON [--gone FILE]

The interpreters belong to environments with the two versions. What was added does not matter. FILE lists the names,
one in each line, that are gone on purpose.
"""

import importlib
import inspect
import json
import pkgutil
import re
import subprocess
import sys

PROTOCOLS = ("call", "contains", "delitem", "enter", "exit", "getitem", "iter", "len", "next", "setitem")
SPECIAL = {f"__{name}__" for name in PROTOCOLS}


def compare(old, new):
    """[(name, what is wrong), ...]"""
    wrong = []
    for name, was in old.items():
        if (now := new.get(name)) is None:
            wrong.append((name, "is gone"))
        elif was["kind"] != now["kind"]:
            wrong.append((name, f"was a {was['kind']}, and is a {now['kind']}"))
        elif was["takes"] is not None and now["takes"] is not None:
            wrong += [(name, what) for what in _arguments(was["takes"], now["takes"])]
    return wrong


def _arguments(old, new):
    """What breaks a call that was right."""
    by_name = {name: (kind, default) for name, kind, default in new}
    kinds = {kind for _, kind, _ in new}
    for name, kind, default in old:
        if kind in ("VAR_POSITIONAL", "VAR_KEYWORD"):
            if kind not in kinds:
                yield f"no longer takes {'*' if kind == 'VAR_POSITIONAL' else '**'}{name}"
        elif name not in by_name:
            if not (kind == "KEYWORD_ONLY" and "VAR_KEYWORD" in kinds):
                yield f"no longer takes {name}"
        elif by_name[name][0] != kind and by_name[name][0] != "POSITIONAL_OR_KEYWORD":
            yield f"takes {name} as {by_name[name][0].lower()}, and not as {kind.lower()}"
        elif default is not None and by_name[name][1] != default:
            yield f"{name} is {by_name[name][1] or 'required'} by default, and not {default}"
    places = [[name for name, kind, _ in some if kind.startswith("POSITIONAL")] for some in (old, new)]
    if places[1][: len(places[0])] != places[0] and set(places[0]) <= set(places[1]):
        yield f"takes its arguments in another order: {', '.join(places[1])}"
    known = {name for name, _, _ in old}
    for name, kind, default in new:
        if name not in known and default is None and not kind.startswith("VAR_"):
            yield f"needs {name}, which is new"


def describe(package):
    """{name: {kind, takes: [(name, kind, default), ...] or None}} of everything public in a package"""
    top, found = importlib.import_module(package), {}
    modules = [package]
    for module in pkgutil.walk_packages(getattr(top, "__path__", ()), f"{package}."):
        # The tests of a package are not for its users, and those of NumPy end whatever imports them without meson.
        if not any(part.startswith("_") or part == "tests" for part in module.name.split(".")):
            modules.append(module.name)
    for name in modules:
        try:
            module = importlib.import_module(name)
        except Exception:  # an optional dependency, or a name that is gone. The comparison will tell
            continue
        found[name] = {"kind": "module", "takes": None}
        listed = getattr(module, "__all__", None)
        if listed is None:
            own = [(key, getattr(value, "__module__", None)) for key, value in vars(module).items()]
            listed = [key for key, home in own if not key.startswith("_") and str(home).startswith(package)]
        for key in listed:
            if hasattr(module, key):
                _add(found, f"{name}:{key}", getattr(module, key), package)
    return found


def _add(found, name, thing, package):
    if inspect.ismodule(thing):
        found[name] = {"kind": "module", "takes": None}
    elif inspect.isclass(thing):
        found[name] = {"kind": "class", "takes": _takes(thing), "origin": _origin(thing)}
        for key in dir(thing):
            if key.startswith("_") and key not in SPECIAL:
                continue
            home = next((one for one in thing.__mro__ if key in vars(one)), thing)
            if not home.__module__.startswith(package):  # inherited from somewhere else
                continue
            member = getattr(thing, key, None)
            kind = "method" if callable(member) else "attribute"
            found[f"{name}.{key}"] = {"kind": kind, "takes": None}
            if callable(member):
                found[f"{name}.{key}"] = {"kind": kind, "takes": _takes(member), "origin": _origin(member)}
    elif callable(thing):
        found[name] = {"kind": "function", "takes": _takes(thing), "origin": _origin(thing)}
    else:
        found[name] = {"kind": "value", "takes": None}


def origin(thing):
    """What is the same for all names of something that can be called, and also when it belongs to an object."""
    thing = inspect.unwrap(getattr(thing, "__func__", thing))
    if code := getattr(thing, "__code__", None):
        return f"{code.co_filename}:{code.co_firstlineno}"
    if inspect.isclass(thing):
        return f"{thing.__module__}.{thing.__qualname__}"
    owner = getattr(thing, "__objclass__", None) or type(getattr(thing, "__self__", None))
    return f"{owner.__name__}.{thing.__name__}"


def _origin(thing):
    try:
        return origin(thing)
    except Exception:  # some objects answer only when they are called
        return None


def _takes(thing):
    try:
        parameters = inspect.signature(thing).parameters.values()
    except (TypeError, ValueError):  # written in another language, without a description
        return None
    return [(p.name, p.kind.name, None if p.default is p.empty else _shown(p.default)) for p in parameters]


def _shown(value):
    return re.sub(r" at 0x[0-9a-f]+", "", repr(value))  # where something lies is different in each process


def ask(python, package):
    command = [python, "-W", "ignore", __file__, package]
    done = subprocess.run(command, stdout=subprocess.PIPE, text=True)
    if done.returncode:
        raise ValueError(f"{python} cannot describe {package}")
    return json.loads(done.stdout.splitlines()[-1])


if __name__ == "__main__":  # in the environment of the package
    # The folder of this file comes first on the path, and its names must not hide those of others.
    sys.path.pop(0)
    print("\n" + json.dumps(describe(sys.argv[1])))
