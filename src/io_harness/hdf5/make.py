"""Files that are made from the downloaded ones, or from nothing."""

from pathlib import Path


def fashion(path, source):
    _save(path, source, "test")


def parts(path, source, n=200):
    """A folder with the images of Fashion-MNIST, and which one each of them is, in so many files."""
    import h5py
    import numpy as np

    folder = Path(path)
    folder.mkdir()
    with h5py.File(source) as file:
        for i, numbers in enumerate(np.array_split(np.arange(len(file["train"])), n)):
            with h5py.File(folder / f"{i:03}.h5", "w") as part:
                part["image"] = file["train"][numbers[0] : numbers[-1] + 1].reshape(-1, 28, 28).astype("u1")
                part["number"] = numbers


def ncep(path, source):
    _save(path, source, "pres")


def _save(path, source, name):
    import h5py
    import numpy as np

    with h5py.File(source) as file, open(path, "wb") as out:
        np.save(out, file[name][()])


def corners_old(path):
    _corners(path, "earliest")


def corners_new(path):
    _corners(path, "latest")


def _corners(path, version):
    """A small file with what a reader easily gets wrong. `version` decides how groups, headers and indexes are stored:
    as the first HDF5 did, or as today.
    """
    import h5py
    import numpy as np

    few, many = np.arange(-60, 60), np.arange(3000).reshape(50, 60)
    with h5py.File(path, "w", libver=version, userblock_size=512, track_order=version == "latest") as file:
        numbers = file.create_group("numbers")
        for kind in (">i2", "<u2", ">i4", ">u8", "i1", "u1", ">f4", "<f8", ">f8", "<f2", ">c8", "<c16"):
            name = f"{'big' if kind[0] == '>' else 'little'}-{np.dtype(kind).name}"
            numbers[name] = few.clip(0).astype(kind) if "u" in kind else few.astype(kind)
        numbers["bool"] = few % 3 == 0
        numbers["one"], numbers["none"], numbers["no-rows"] = 2.5, h5py.Empty("f4"), np.zeros((0, 7), ">i4")
        colours = h5py.enum_dtype({"RED": 1, "GREEN": 2, "BLUE": -3}, "i2")
        numbers.create_dataset("enum", data=[1, 2, -3, 2], dtype=colours)

        chunks = file.create_group("chunks")
        ways = {
            "plain": {},
            "gzip": {"compression": 6},
            "shuffle-gzip": {"compression": 1, "shuffle": True},
            "checked": {"fletcher32": True},
            "lzf": {"compression": "lzf", "shuffle": True, "fletcher32": True},
            "scaleoffset": {"scaleoffset": 0},
        }
        for name, how in ways.items():
            chunks.create_dataset(name, data=many.astype("i4"), chunks=(16, 25), **how)
        chunks.create_dataset("big-endian", data=many.astype(">f8"), chunks=(16, 25), shuffle=True, compression=4)
        chunks.create_dataset("decimals", data=many / 8, chunks=(16, 25), scaleoffset=3)
        holes = chunks.create_dataset("holes", (90, 70), ">i4", chunks=(16, 25), fillvalue=-7, compression=1)
        holes[20:30, 30:40] = 5
        chunks.create_dataset("nothing-written", (30, 30), "f4", chunks=(7, 7), fillvalue=0.5)
        chunks.create_dataset("no-chunk-at-all", (30, 30), "i2", fillvalue=12)
        mixed = chunks.create_dataset("some-not-packed", (32, 25), "<i4", chunks=(16, 25), compression=4)
        mixed[:16] = many[:16, :25]
        mixed.id.write_direct_chunk((16, 0), many[16:32, :25].astype("<i4").tobytes(), filter_mask=1)
        # Each of these has an index of its own in the new way: one chunk, a fixed array, an extensible one, a B-tree.
        chunks.create_dataset("single", data=many, chunks=many.shape, compression=1)
        chunks.create_dataset("two-thousand", data=np.arange(6000), chunks=(3,))
        chunks.create_dataset("grows-one-way", data=np.arange(6000), chunks=(7,), maxshape=(None,), compression=1)
        chunks.create_dataset("grows-both-ways", data=many, chunks=(3, 7), maxshape=(None, None))
        chunks["grows-both-ways"].resize((40, 80))

        # Numbers of 10 bits, of which those above and below are rubbish.
        kind = h5py.h5t.STD_I16LE.copy()
        kind.set_precision(10)
        kind.set_offset(3)
        layout = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        layout.set_chunk((50,))
        layout.set_filter(h5py.h5z.FILTER_NBIT, 0)
        space = h5py.h5s.create_simple((120,))
        bits = h5py.h5d.create(chunks.id, b"nbit", kind, space, layout)
        bits.write(h5py.h5s.ALL, h5py.h5s.ALL, few.astype("i2"), h5py.h5t.NATIVE_INT16)

        inner = np.dtype([("x", ">f4"), ("y", "<i2")])
        kind = np.dtype({"names": ["id", "at", "grid", "name"], "formats": ["<i8", inner, (">i2", (2, 3)), "S6"],
                         "offsets": [0, 9, 20, 40], "itemsize": 64})  # fmt: skip
        rows = np.zeros(200, kind)
        rows["id"], rows["at"]["x"], rows["at"]["y"] = np.arange(200), np.arange(200) / 4, -np.arange(200)
        rows["grid"], rows["name"] = np.arange(1200).reshape(200, 2, 3), [f"row{i}".encode() for i in range(200)]
        file["rows"] = rows
        file.create_dataset("rows-in-chunks", data=rows, chunks=(64,), compression=2, shuffle=True)

        words = ["", "a", "naïve", "日本語", "with blank ", "x" * 300]
        text = file.create_group("text")
        text.create_dataset("any-length", data=words, dtype=h5py.string_dtype())
        text.create_dataset("ascii", data=[b"one", b"three"], dtype=h5py.string_dtype("ascii"))
        text.create_dataset(
            "same-length", data=[word.encode() for word in words[:5]], dtype=h5py.string_dtype("utf-8", 12)
        )
        text.create_dataset("in-chunks", data=words * 50, dtype=h5py.string_dtype(), chunks=(100,), compression=3)
        for name, value in (("word", "naïve"), ("words", words[:3]), ("fixed", np.bytes_(b"abc  ")), ("one", 7)):
            text.attrs[name] = value
        text.attrs["grid"], text.attrs["none"] = many[:3, :4].astype(">f4"), h5py.Empty("i4")
        if version == "latest":
            text.attrs["large"] = np.arange(20_000)  # more than fits into the header

        crowd = file.create_group("crowd")  # enough names for a tree with several levels
        for i in range(400):
            crowd[f"{i * 7919 % 400:03}"] = np.int32(i)
        links = file.create_group(
            "z-links"
        )  # behind the others, so that all readers find the first name of a thing first
        links["same"] = file["numbers/little-float64"]
        links["soft"], links["dangling"] = h5py.SoftLink("/numbers/bool"), h5py.SoftLink("/not/there")
        links["outside"] = h5py.ExternalLink("not-there.h5", "/x")
        links["up"] = file["numbers"]  # a second way to a group
        file["kind"] = np.dtype(">i4")  # a type with a name, shared by the next
        file.create_dataset("shares-a-type", data=few, dtype=file["kind"])
        file["points-at"] = np.array([file["numbers"].ref, file["rows"].ref], h5py.ref_dtype)
        lengths = file.create_dataset("lengths-differ", (4,), h5py.vlen_dtype("f4"))
        for i in range(4):
            lengths[i] = np.arange(i * 3) / 2
        view = h5py.VirtualLayout((3, 60), "i4")
        source = h5py.VirtualSource(".", "chunks/plain", (50, 60))
        for i in range(2):
            view[i] = source[7 * i]
        file.create_virtual_dataset("virtual", view, fillvalue=-1)


def zfp(path, source):
    """A field of the atmosphere as models store it, with three of the ways that ZFP has."""
    import h5py
    import hdf5plugin

    ways = {"accuracy": {"accuracy": 0.01}, "rate": {"rate": 8}, "reversible": {"reversible": True}}
    with h5py.File(source) as old, h5py.File(path, "w") as new:
        field = old["pres"][()].astype("f4")
        for name, way in ways.items():
            new.create_dataset(name, data=field, chunks=(24, 73, 144), **hdf5plugin.Zfp(**way))


def jpegls(path, source):
    """The middle of a satellite image, packed as EUMETSAT does it with those of its satellites."""
    import h5py
    import hdf5plugin

    with h5py.File(source) as old, h5py.File(path, "w") as new:
        image = old["CMI"][3000:8000, 3000:8000].astype("u2")
        new.create_dataset("CMI", data=image, chunks=(500, 500), **hdf5plugin.FciDecomp())


def jpegs(path, source):
    """Images as a list of bytes each, because many people store them as they came from the camera."""
    import io

    import h5py
    import numpy as np
    from PIL import Image

    with h5py.File(source) as old, h5py.File(path, "w") as new:
        images = old["images"][()].astype("u1")
        packed = new.create_dataset("images", (len(images),), h5py.vlen_dtype("u1"))
        for i, image in enumerate(images):
            out = io.BytesIO()
            Image.fromarray(image).save(out, "JPEG", quality=95)
            packed[i] = np.frombuffer(out.getvalue(), "u1")
