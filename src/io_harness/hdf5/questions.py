"""What people ask of HDF5 files in several fields of science. The names of the files are those of data.toml."""

from pathlib import Path

from io_harness.hdf5 import fields, programs
from io_harness.question import THREADS, Question, in_three_ways

# Datasets with one kind of storage each, and boxes in them of the size that one uses at once.
WHOLE = {
    "LIGO": "strain/Strain",
    "GOES": "CMI",
    "NCEP": "pres",
    "Galaxy10": "images",
    "PBMC-10k": "matrix/indices",
    "Fashion-MNIST": "train",
    "Neuropixels": "units/spike_times",
}
GOES, NCEP = (10848, 10848), (1464, 73, 144)
TOPTAG = ("index", "values_block_1")  # and values_block_0, which is 99 % of the table


def questions():
    return [
        *files(),
        *arrays(),
        *parts(),
        *tables(),
        *writes(),
        *distant(),
        *training(),
        *models(),
        *replaced(),
        *fields.questions(),
        *programs.questions(),
        *large(),
    ]


def files():
    """Whole files with everything in them, among which are all kinds of numbers and of storage."""

    def about(name):
        return dict(given=lambda draw: {"path": draw.file(name)}, files=(name,))

    for name in ("GOES", "MobileNet", "PatchClamp", "Neuropixels", "Robomimic"):
        yield Question(f"{name}: list everything", "files", "about", **about(name))
        yield Question(f"{name}: all attributes", "files", "attributes", **about(name))
    for name, dataset in (
        ("Neuropixels", "general/extracellular_ephys/electrodes/group"),
        ("PatchClamp", "general/intracellular_ephys/sweep_table/series"),
    ):
        yield Question(
            f"{name}: what the references in a dataset point to",
            "files",
            "follow",
            lambda draw, name=name, dataset=dataset: {"path": draw.file(name), "name": dataset},
            files=(name,),
        )
    yield Question("Proteins: list everything", "files", "about", **about("Proteins"))
    for name in ("LIGO", "OISST", "NCEP", "PBMC-1k", "TopTag", "HERA", "EEG", "GWTC", "Galaxy10", "Fashion-MNIST"):
        yield Question(f"{name}: list everything", "files", "about", timed=False, **about(name))
        yield Question(f"{name}: all attributes", "files", "attributes", timed=False, **about(name))
    for name, group, is_timed in (
        ("MobileNet", "", True),
        ("Robomimic", "data/demo_0", True),
        ("PatchClamp", "", True),
        ("OISST", "", True),
        ("LIGO", "quality", False),
        ("PBMC-1k", "", False),
        ("Neuropixels", "", False),
        ("HERA", "", False),
        ("Robomimic", "", False),
    ):
        yield Question(
            f"{name}: all numbers in {group or 'the file'}",
            "files",
            "tree",
            lambda draw, n=name, g=group: {"path": draw.file(n), "group": g},
            files=(name,),
            timed=is_timed,
        )

    for name in ("Corners-old", "Corners-new"):
        for ask, what, more in (
            ("about", "list everything", {}),
            ("attributes", "all attributes", {}),
            ("tree", "all numbers in the file", {"group": ""}),
            ("texts", "words of any length", {"name": "text/any-length"}),
            ("texts", "words of the same length", {"name": "text/same-length"}),
            ("texts", "words in chunks", {"name": "text/in-chunks"}),
            ("fields", "2 fields of rows with gaps", {"name": "rows", "names": ["id", "grid"]}),
            ("fields", "2 fields of rows in chunks", {"name": "rows-in-chunks", "names": ["grid", "id"]}),
        ):
            yield Question(
                f"{name}: {what}",
                "files",
                ask,
                lambda draw, n=name, m=more: {"path": draw.file(n), **m},
                files=(name,),
                timed=False,
            )


def arrays():
    for name, dataset in WHOLE.items():
        given = dict(
            ask="array", given=lambda draw, n=name, d=dataset: {"path": draw.file(n), "name": d}, files=(name,)
        )
        yield from in_three_ways(f"{name}: whole dataset", "arrays", **given)
    for name, dataset, what in (
        ("PBMC-1k", "matrix/features/name", "33,538 names of genes"),
        ("PatchClamp", "general/labnotebook/ITC18USB_Dev_0/textualValues", "55,296 texts of any length"),
        ("Neuropixels", "general/extracellular_ephys/electrodes/filtering", "748 texts of any length"),
        ("HERA", "Header/antenna_names", "names"),
        ("LIGO", "quality/simple/DQDescriptions", "names"),
    ):
        yield Question(
            f"{name}: {what}",
            "arrays",
            "texts",
            lambda draw, n=name, d=dataset: {"path": draw.file(n), "name": d},
            files=(name,),
            timed=what != "names",
        )


def parts():
    def opened(name, dataset):
        return dict(
            opened=("open", lambda draw: {"path": draw.file(name), "name": dataset}), files=(name,), group="parts"
        )

    def ranges(length, size, n):
        def draw_some(draw):
            starts = [draw.random.randrange(length - size + 1) for _ in range(n)]
            return {"ranges": [(start, start + size) for start in starts]}

        return draw_some

    def places(shape, size, n):
        def draw_some(draw):
            starts = [[draw.random.randrange(a - b + 1) for a, b in zip(shape, size, strict=True)] for _ in range(n)]
            return {"starts": starts, "size": list(size)}

        return draw_some

    def rows(length, n):
        return lambda draw: {"rows": [draw.random.randrange(length) for _ in range(n)]}

    def one_place(draw):
        y, x = draw.random.randrange(NCEP[1]), draw.random.randrange(NCEP[2])
        return {"start": [0, y, x], "stop": [NCEP[0], y + 1, x + 1]}

    def coarse(draw):
        y, x = draw.random.randrange(8), draw.random.randrange(8)
        return {"start": [y, x], "stop": list(GOES), "step": [8, 8]}

    yield Question(
        "LIGO: 100 pieces of 1 s", ask="pieces", given=ranges(1 << 24, 4096, 100), **opened("LIGO", "strain/Strain")
    )
    yield Question(
        "PBMC-10k: 100 cells", ask="pieces", given=ranges(32_136_028, 3000, 100), **opened("PBMC-10k", "matrix/indices")
    )
    yield Question(
        "Neuropixels: the spikes of 100 neurons",
        ask="pieces",
        given=ranges(4_703_292, 6000, 100),
        **opened("Neuropixels", "units/spike_times"),
    )
    yield Question("GOES: 1 box", ask="boxes", given=places(GOES, (256, 256), 1), **opened("GOES", "CMI"))
    yield Question("GOES: 100 boxes", ask="boxes", given=places(GOES, (256, 256), 100), **opened("GOES", "CMI"))
    yield Question("GOES: every 8th pixel", ask="box", given=coarse, **opened("GOES", "CMI"))
    yield Question("NCEP: 1 map", ask="boxes", given=places(NCEP, (1, 73, 144), 1), **opened("NCEP", "pres"))
    yield Question("NCEP: a year at 1 place", ask="box", given=one_place, **opened("NCEP", "pres"))
    yield Question("Galaxy10: 64 random images", ask="rows", given=rows(21_785, 64), **opened("Galaxy10", "images"))
    yield Question("Fashion-MNIST: 1 random row", ask="rows", given=rows(60_000, 1), **opened("Fashion-MNIST", "train"))
    yield Question(
        "Fashion-MNIST: 256 random rows", ask="rows", given=rows(60_000, 256), **opened("Fashion-MNIST", "train")
    )
    yield Question(
        "Fashion-MNIST: 256 random rows, cold",
        ask="rows",
        given=rows(60_000, 256),
        cold=True,
        **opened("Fashion-MNIST", "train"),
    )
    yield Question(
        "HERA: 50 random rows", ask="rows", given=rows(360, 50), draws=3, timed=False, **opened("HERA", "Data/visdata")
    )


def tables():
    def of(name, dataset, names):
        return dict(
            ask="fields", given=lambda draw: {"path": draw.file(name), "name": dataset, "names": names}, files=(name,)
        )

    posterior = ["m1_detector_frame_Msun", "m2_detector_frame_Msun"]
    yield Question("GWTC: 2 of 10 fields", "tables", **of("GWTC", "IMRPhenomPv2_posterior", posterior))
    yield Question("EEG: 4 of 39 fields", "tables", **of("EEG", "open/dblock_0", ["pygarv", "MiPf", "LLPf", "HEOG"]))
    yield Question("TopTag: 2 small fields of a table of 1.3 GB", "tables", **of("TopTag", "table/table", list(TOPTAG)))


def writes():
    for name, codec in (("Fashion-MNIST", None), ("NCEP", "gzip")):
        yield Question(
            f"write {name}, {codec or 'plain'}",
            "writes",
            "write",
            lambda draw, n=name, c=codec: {
                "path": draw.new("written.h5"),
                "arrays": {"data": draw.arrays(f"{n}-array")},
                "codec": c,
                "chunks": 16,
            },
            files=(f"{name}-array",),
            look=lambda truth, path: truth.array(path, "data"),
        )
    pieces = 200
    yield Question(
        f"write Fashion-MNIST in {pieces} pieces, one after the other",
        "writes",
        "grow",
        lambda draw: {
            "path": draw.new("grown.h5"),
            "name": "data",
            "pieces": _cut(draw.arrays("Fashion-MNIST-array"), pieces),
            "chunks": 128,
        },
        files=("Fashion-MNIST-array",),
        look=lambda truth, path: truth.array(path, "data"),
    )


def _cut(array, n):
    size = -(-len(array) // n)
    return [array[at : at + size] for at in range(0, len(array), size)]


def distant():
    """Files on servers: near and far ones for the time, and unreliable ones for the answer."""

    def rows(length, n):
        return lambda draw: {"rows": [draw.random.randrange(length) for _ in range(n)]}

    def box(draw):
        return {"starts": [[draw.random.randrange(length - 256) for length in GOES]], "size": (256, 256)}

    for name, dataset, what, ask, given in (
        ("GOES", "CMI", "1 box", "boxes", box),
        ("GOES", "CMI", "whole image", "array", _nothing),
        ("Galaxy10", "images", "1 random image", "rows", rows(21_785, 1)),
        ("Fashion-MNIST", "train", "32 random rows", "rows", rows(60_000, 32)),
        ("Proteins", "P0A7B8", "1 of 4,403 datasets", "array", _nothing),
    ):
        for way, where in (("near", "a server nearby"), ("far", "a server far away")):
            yield _distant(f"{name}: {what} from {where}", name, way, dataset, ask, given)
    yield _distant("GOES: 1 box from S3 far away", "GOES", "far", "CMI", "boxes", box, "s3")
    for way, what in (
        ("busy", "a server that says 503 once"),
        ("limited", "a server that says 429 once"),
        ("failing", "a server that says 500 once"),
        ("breaking", "a connection that breaks once"),
    ):
        for scheme in "http", "s3":
            title = f"Fashion-MNIST: test images from {'S3, ' if scheme == 's3' else ''}{what}"
            yield _distant(title, "Fashion-MNIST", way, "test", "array", _nothing, scheme, timed=False)


def _distant(title, name, way, dataset, ask, given, scheme="http", timed=True):
    def asked(draw):
        return {"url": draw.served(name, way, scheme), "ask": ask, "name": dataset, "given": given(draw)}

    return Question(title, "distant", "distant", asked, files=(name,), timed=timed)


def training():
    for name, datasets, many in (("Galaxy10", ["images", "ans"], 21_785), ("Fashion-MNIST", ["train"], 60_000)):
        for threads, how in ((1, ""), (THREADS, f", {THREADS} threads")):
            yield Question(
                f"{name}: an epoch in random order, batches of 64{how}",
                "training",
                "epoch",
                lambda draw, name=name, names=datasets: {
                    "path": draw.file(name),
                    "names": names,
                    "size": 64,
                    "seed": draw.random.randrange(1000),
                },
                files=(name,),
                threads=threads,
                share=many,
            )

    def some(n, many):
        return lambda draw: [draw.random.randrange(many) for _ in range(n)]

    def files(draw):
        return {"paths": sorted(map(str, Path(draw.file("Fashion-MNIST-parts")).iterdir())), "name": "image"}

    said = {"group": "training", "files": ("Fashion-MNIST-parts",), "ask": "joined"}
    said |= {"given": lambda draw: {"rows": some(256, 60_000)(draw)}, "opened": ("join", files)}
    yield Question("200 files as one dataset: 256 random rows", **said)
    yield Question(f"200 files as one dataset: 256 random rows, {THREADS} threads", threads=THREADS, **said)
    seen = ["actions", "obs/agentview_image", "obs/object"]
    for threads, how in ((1, ""), (THREADS, f", {THREADS} threads")):
        yield Question(
            f"Robomimic: 64 random windows of 16 steps{how}",
            "training",
            "windows",
            lambda draw: {"numbers": some(64, 381)(draw)},
            opened=(
                "open_windows",
                lambda draw: {
                    "path": draw.file("Robomimic"),
                    "groups": [f"data/demo_{i}" for i in range(10)],
                    "names": seen,
                    "length": 16,
                },
            ),
            files=("Robomimic",),
            threads=threads,
        )
    measured = ["actions", "obs/object", "obs/robot0_eef_pos", "obs/robot0_eef_quat", "obs/robot0_gripper_qpos"]
    for threads, how in ((1, ""), (THREADS, f", {THREADS} threads")):
        yield Question(
            f"Robomimic-can: an epoch over windows of 16 steps, batches of 256{how}",
            "training",
            "epoch_of_windows",
            lambda draw: {
                "path": draw.file("Robomimic-can"),
                "groups": [f"data/demo_{i}" for i in range(200)],
                "names": measured,
                "length": 16,
                "size": 256,
                "seed": draw.random.randrange(1000),
            },
            files=("Robomimic-can",),
            threads=threads,
            share=20_207,
        )
    for name, many, n in (("Proteins", 4403, 256), ("Residues", 17, 4)):
        yield Question(
            f"{name}: {n} random samples, each a dataset",
            "training",
            "each",
            lambda draw, n=n, many=many: {"numbers": some(n, many)(draw)},
            opened=("open_each", lambda draw, name=name: {"path": draw.file(name)}),
            files=(name,),
        )


def models():
    """Real models of PyTorch, written and read again, and weights that Keras and Transformers have stored."""
    for name in ("ResNet-18", "EfficientNet-B0", "SDXL-LoRA"):
        yield from _model(name, "models")
        yield Question(
            f"{name}: save a model with two names for one weight, and load it",
            "models",
            "there_and_back",
            lambda draw: {"path": draw.new("both")},
            opened=("state", lambda draw, name=name: {"path": draw.file(name)}),
            files=(name,),
            rule="named",
        )
    source = {"files": ("ResNet-18",)}
    yield Question(
        "ResNet-18: 1 of 122 tensors",
        "models",
        "one",
        lambda draw: {"name": "layer4.1.conv2.weight"},
        opened=("saved", _own("ResNet-18")),
        **source,
    )
    yield Question(
        "ResNet-18: save a checkpoint with the state of Adam",
        "models",
        "save_checkpoint",
        lambda draw: {"path": draw.new("checkpoint")},
        opened=("checkpoint", lambda draw: {"path": draw.file("ResNet-18")}),
        look=lambda truth, path: truth.tensors(path),
        **source,
    )
    yield Question(
        "ResNet-18: load a checkpoint with the state of Adam",
        "models",
        "load_checkpoint",
        lambda draw: {},
        opened=("saved_checkpoint", _own("ResNet-18", "checkpoint")),
        **source,
    )
    yield Question(
        "ResNet-18: two names for one tensor",
        "models",
        "tied",
        lambda draw: {"path": draw.new("tied")},
        opened=("state", lambda draw: {"path": draw.file("ResNet-18")}),
        timed=False,
        **source,
    )
    yield from map(_keras, ("MiniLM", "Whisper"))
    for name, is_timed in (("Keras-ResNet-18", True), ("Keras-BERT", True), ("MiniLM-h5", True), ("Whisper-h5", False)):
        of = {"files": (name,), "timed": is_timed}
        yield Question(f"{name}: list everything", "models", "about", lambda draw, n=name: {"path": draw.file(n)}, **of)
        yield Question(
            f"{name}: all attributes", "models", "attributes", lambda draw, n=name: {"path": draw.file(n)}, **of
        )
        yield Question(
            f"{name}: all weights", "models", "tree", lambda draw, n=name: {"path": draw.file(n), "group": ""}, **of
        )


def _keras(name):
    return Question(
        f"{name}: weights of Keras into a model of PyTorch",
        "models",
        "fill_from_keras",
        _nothing,
        opened=("empty_layers", lambda draw: {"keras": draw.file(f"{name}-h5"), "source": draw.file(name)}),
        files=(name, f"{name}-h5"),
        rule="named",
    )


def _model(name, group):
    """Save it, load it, and read it into a model that is there already."""
    said = {"group": group, "files": (name,), "rule": "named"}
    state = {"opened": ("state", lambda draw: {"path": draw.file(name)}), **said}
    new = {"given": lambda draw: {"path": draw.new("model")}, "look": lambda truth, path: truth.load(path)}
    yield Question(f"{name}: save", ask="save", **new, **state)
    saved = {"given": _nothing, "opened": ("saved", _own(name)), **said}
    yield Question(f"{name}: load", ask="load", timed=False, **saved)
    yield Question(f"{name}: load, and the largest number of each tensor", ask="largest", **saved)
    into = {"ask": "fill", "given": _nothing, "opened": ("empty", _own(name)), **said}
    yield Question(f"{name}: load into a model", **into)
    yield Question(f"{name}: load into a model, {THREADS} threads", threads=THREADS, **into)
    yield Question(f"{name}: load into a model, cold", cold=True, **into)


def _nothing(draw):
    return {}


def _own(name, kind="model"):
    """Where a reader finds the weights of a model, and where it writes them in its own format."""
    return lambda draw: {"source": draw.file(name), "place": draw.own(f"{name}-{kind}")}


def replaced():
    """Files that another program puts into the place of others, one right after the other."""
    names = ("Corners-old", "Corners-new", "PBMC-1k", "GWTC")
    for ask, more in (("about", {}), ("attributes", {}), ("tree", {"group": ""})):
        yield Question(
            f"one of {len(names)} files at the same path: {ask}",
            "replaced",
            ask,
            lambda draw, more=more: {"path": draw.one_of(*names), **more},
            files=names,
            draws=8,
            timed=False,
        )


def large():
    """A file of several GB, which is not there unless somebody fetched it."""
    name, files = "Galaxy10-DECaLS", ("Galaxy10-DECaLS",)
    whole = {"files": files, "given": lambda draw: {"path": draw.file(name), "name": "images"}}
    yield from in_three_ways(f"{name}: whole dataset of 3.5 GB", "large", "array", **whole)
    yield Question(
        f"{name}: 64 random images",
        "large",
        "rows",
        lambda draw: {"rows": [draw.random.randrange(17_736) for _ in range(64)]},
        opened=("open", whole["given"]),
        files=files,
    )
    yield from _model("Qwen2.5-0.5B", "large")
