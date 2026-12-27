"""Where damage hurts a FITS file: in its headers, and in the numbers that say where compressed tiles are."""

import re

BLOCK = 2880


def places(content):
    found = []
    for start in re.finditer(rb"(?:SIMPLE  =|XTENSION=)", content):
        end = content.find(b"END" + b" " * 77, start.start())
        if start.start() % BLOCK == 0 and end > 0:
            data = -(-(end + 80) // BLOCK) * BLOCK
            found += [(start.start(), end), (start.start(), end), (data, data + 4096)]
    return found


def edit(path, chance):
    """Change a file with fitsio: some numbers, all, or a header that needs another block and moves the rest.
    Tells what is new, or None if there is nothing to change.
    """
    import fitsio
    import numpy as np

    some = np.random.default_rng(chance.getrandbits(64))
    with fitsio.FITS(path, "rw") as file:
        tables = [(i, hdu) for i, hdu in enumerate(file) if _is_table(hdu) and hdu.get_nrows()]
        found = [i for i, hdu in tables if not hdu.read_header().get("ZTABLE")]  # CFITSIO cannot write into packed ones
        found += [i for i, hdu in enumerate(file) if not _is_table(hdu) and hdu.has_data()]
        if not found:
            return None
        number = chance.choice(found)
        hdu, how = file[number], chance.choice(("numbers", "numbers", "header"))
        if how == "header":
            first = chance.randrange(number + 1)
            for i in range(chance.choice((1, 40))):
                file[first].write_key(f"NEW{i}", i)
            return f"new cards in header {first}"
        if not _is_table(hdu):
            pixels = hdu.read()
            pixels = some.permutation(pixels, axis=0) if chance.random() < 0.5 else pixels[::-1].copy()
            hdu.write(pixels)
            return f"the image in HDU {number} written anew"
        rows = np.sort(some.choice(hdu.get_nrows(), max(1, hdu.get_nrows() // 10), replace=False))
        hdu.write(hdu.read(rows=rows)[::-1], firstrow=int(chance.randrange(hdu.get_nrows() - len(rows) + 1)))
    return f"{len(rows)} rows of the table in HDU {number} written anew"


def _is_table(hdu):
    return hasattr(hdu, "get_nrows")
