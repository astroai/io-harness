"""What people ask of catalogs in HATS. The names of the catalogs are those of data.toml."""

from io_harness.question import Question, in_three_ways

STARS = ["source_id", "ra", "dec", "parallax", "pmra", "pmdec", "phot_g_mean_mag", "bp_rp"]
FEW = STARS[:4]
CURVES = ["source_id", "lightcurve.g_obs_time", "lightcurve.g_flux"]
CEPHEIDS = ["source_id", "ra", "dec", "pf", "type_best_classification", "mode_best_classification"]
NAMES = ["OID", "Name", "Type", "MagMax", "Period", "SpectralType"]
MIDDLE, WIDTH = (13.5, -75.3), (2.0, 0.4)  # of the places in Gaia, and how far from there they can be, in degrees
FIELD, SPREAD = (261.914, -23.970), (0.15, 0.15)  # the same for Curves
WHOLE = [f"{sign}int{bits}" for sign in ("", "u") for bits in (8, 16, 32, 64)]


def questions():
    return [*files(), *whole(), *places(), *training(), *corners(), *distant()]


def _file(file, **more):
    return lambda draw: {"path": draw.file(file), **more}


def files():
    for name in ("Cepheids", "Gaia", "Curves", "VSX", "Corners"):
        yield Question(f"{name}: columns and pixels", "files", "about", _file(name), files=(name,))


def whole():
    for title, name, columns in (
        ("Gaia: 8 columns of 240,000 stars", "Gaia", STARS),
        ("Curves: 84,000 light curves", "Curves", CURVES),
        ("VSX: 6 columns, most of them texts", "VSX", NAMES),
        ("Cepheids: 6 columns", "Cepheids", CEPHEIDS),
    ):
        given = _file(name, columns=columns, fill=None)
        yield from in_three_ways(title, "whole", "rows", given=given, files=(name,))
    for title, name, more in (
        ("Gaia: stars brighter than 14", "Gaia", {"column": "phot_g_mean_mag", "limit": 14.0, "columns": STARS}),
        ("Cepheids: periods below 1 day", "Cepheids", {"column": "pf", "limit": 1.0, "columns": CEPHEIDS}),
    ):
        yield Question(title, "whole", "below", _file(name, **more), files=(name,))


def _place(draw, middle, width):
    return [center + draw.random.uniform(-side, side) for center, side in zip(middle, width, strict=True)]


def places():
    def cone(name, middle, width, radius, columns):
        def given(draw):
            ra, dec = _place(draw, middle, width)
            return {"path": draw.file(name), "ra": ra, "dec": dec, "radius": radius, "columns": columns}

        return given

    for title, name, given in (
        ("Gaia: stars within 0.1 degrees", "Gaia", cone("Gaia", MIDDLE, WIDTH, 0.1, STARS)),
        ("Gaia: stars within 1 degree", "Gaia", cone("Gaia", MIDDLE, WIDTH, 1.0, STARS)),
        ("Curves: light curves within 0.03 degrees", "Curves", cone("Curves", FIELD, SPREAD, 0.03, CURVES)),
        ("Cepheids: within 10 degrees", "Cepheids", cone("Cepheids", (80.0, -69.0), (30.0, 5.0), 10.0, CEPHEIDS)),
    ):
        yield Question(title, "places", "cone", given, files=(name,), draws=3)
        yield Question(f"{title}, cold", "places", "cone", given, files=(name,), cold=True)

    def box(draw):
        ra, dec = _place(draw, MIDDLE, WIDTH)
        return {"path": draw.file("Gaia"), "ra": [ra - 1, ra + 1], "dec": [dec - 0.3, dec + 0.3], "columns": STARS}

    def triangle(draw):
        ra, dec = _place(draw, MIDDLE, WIDTH)
        some = [(ra - 1, dec - 0.2), (ra + 1.5, dec - 0.1), (ra + 0.2, dec + 0.4)]
        return {"path": draw.file("Gaia"), "corners": some, "columns": STARS}

    yield Question("Gaia: stars in a box", "places", "box", box, files=("Gaia",), draws=3)
    yield Question("Gaia: stars in a triangle", "places", "polygon", triangle, files=("Gaia",), draws=3)
    ids = [153236088001040384, 2027823900633467648, 1, 4655268739567572864, 5523087153914450816]
    given = _file("Cepheids", column="source_id", ids=ids, columns=CEPHEIDS)
    yield Question("Cepheids: 5 stars by their ids", "places", "with_ids", given, files=("Cepheids",))

    def catalogs(draw):
        return {"path": draw.file("VSX"), "other": draw.file("Cepheids"), "radius": 1.0}

    title = "VSX: the nearest Cepheid within 1 arc second"
    yield Question(title, "places", "nearest", catalogs, files=("VSX", "Cepheids"), rule="near")


def training():
    for title, name, columns, size in (
        ("Gaia: an epoch of 240,000 stars in batches of 4096", "Gaia", STARS, 4096),
        ("Curves: an epoch of 84,000 light curves in batches of 512", "Curves", CURVES, 512),
        ("Cepheids: an epoch in batches of 256", "Cepheids", CEPHEIDS, 256),
    ):

        def given(draw, name=name, columns=columns, size=size):
            seed = draw.random.randrange(1 << 30)
            return {"path": draw.file(name), "columns": columns, "size": size, "seed": seed, "fill": None}

        yield from in_three_ways(title, "training", "epoch", given=given, files=(name,))


def corners():
    """Columns of all types. Only the answers are compared."""

    def ask(title, columns, fill=None, how="rows", **more):
        given = _file("Corners", columns=["id", *columns], fill=fill, **more)
        return Question(f"Corners: {title}", "corners", how, given, files=("Corners",), timed=False)

    for name in (*WHOLE, "float32", "float64", "bool", "words", "times", "days", "vectors"):
        yield ask(name, [name])
    for name in WHOLE:
        yield ask(f"{name} with missing numbers", [f"{name}-missing"], {f"{name}-missing": 7})
    yield ask("bool with missing values", ["bool-missing"], {"bool-missing": False})
    for name in ("float32", "float64", "words"):
        yield ask(f"{name} with missing values", [f"{name}-missing"])
    columns = ["int64", "float32-missing", "words", "vectors"]
    yield ask("an epoch in batches of 64", columns, how="epoch", size=64, seed=5)
    for ra, dec, radius, where in (
        (0.0, 0.0, 30.0, "around right ascension 0"),
        (77.0, 89.0, 20.0, "around the pole in the north"),
        (200.0, -88.0, 10.0, "near the pole in the south"),
        (45.0, 41.8, 25.0, "where 3 of the 12 pixels meet"),
        (10.0, 10.0, 170.0, "within 170 degrees"),
    ):
        given = _file("Corners", ra=ra, dec=dec, radius=radius, columns=["id", "ra", "dec"])
        yield Question(f"Corners: rows {where}", "corners", "cone", given, files=("Corners",), timed=False)
    given = _file("Gaia", ra=200.0, dec=40.0, radius=0.1, columns=FEW)
    yield Question("Gaia: stars where the catalog has nothing", "corners", "cone", given, files=("Gaia",), timed=False)


def distant():
    ra, dec = MIDDLE
    small = {"ra": ra, "dec": dec, "radius": 0.1, "columns": FEW}
    curves = {"ra": FIELD[0], "dec": FIELD[1], "radius": 0.02, "columns": CURVES}
    for way, where in (("near", "a server nearby"), ("far", "a server far away")):
        yield _distant(f"Gaia: stars within 0.1 degrees from {where}", "Gaia", way, "cone", small)
        yield _distant(f"Curves: light curves within 0.02 degrees from {where}", "Curves", way, "cone", curves)
        given = {"columns": CEPHEIDS, "fill": None}
        yield _distant(f"Cepheids: 6 columns from {where}", "Cepheids", way, "rows", given)
    yield _distant("Gaia: stars within 0.1 degrees from S3 far away", "Gaia", "far", "cone", small, "s3")
    for way, what in (
        ("whole", "a server that cannot send parts"),
        ("busy", "a server that says 503 once"),
        ("limited", "a server that says 429 once"),
        ("failing", "a server that says 500 once"),
        ("breaking", "connections that break once"),
    ):
        for scheme, how in (("http", ""), ("s3", "S3, ")):
            if (way, scheme) != ("whole", "s3"):
                title = f"Gaia: stars within 0.1 degrees from {how}{what}"
                yield _distant(title, "Gaia", way, "cone", small, scheme, timed=False)


def _distant(title, name, way, ask, given, scheme="http", timed=True):
    def asked(draw):
        return {"url": draw.served(name, way, scheme), "ask": ask, "given": given}

    return Question(title, "distant", "distant", asked, files=(name,), timed=timed)
