"""What the steps that prepare images for a model are, in float64 with NumPy, one image after the other. `options` can
change the numbers that have a name here.

arcsinh      arcsinh(a x) / arcsinh(a)
log          log10(1 + a x) / log10(1 + a), with 0 for negative pixels
sqrt         the square root, with 0 for negative pixels
minmax       from the least and the greatest pixel to 0 and 1
percentiles  the same from two percentiles, and what lies beyond them becomes 0 or 1
robust       (x - median) / noise. The noise is 1.4826 times the median distance from the median
sigma        x / noise
background   x - median
contrast     from median - noise / 0.25 and median + noise / 0.25, but not beyond the least and the greatest pixel, to 0
             and 1
zscale       the same from the limits that IRAF finds
quantiles    x / (one quantile of all images - another)
clip         pixels further than 3 standard deviations from the mean become the mean, again and again, 5 times at most
clip_once    pixels further than 3 times the noise from the median become the median
rebin        the sum of each 2 x 2 pixels
rgb          three images as one with colours, as Lupton et al. 2004 do it, [height, width, 3]
"""

import numpy as np


def transform(pixels, kind, options):
    pixels = pixels.astype("f8")
    if kind == "rgb":
        return _rgb(*pixels[:3, 0], **options).astype("f4")
    if kind == "quantiles":
        low, high = np.quantile(pixels, (0.05, 0.95))
        return (pixels / (high - low)).astype("f4")
    step = globals()[f"_{kind}"]
    return np.stack([step(image[0], **options)[None] for image in pixels]).astype("f4")


def unturned(images):
    """Each image in one of its eight positions, the same whatever position it comes in. So images can be compared that
    were turned at random.
    """
    found = []
    for image in images:
        views = [np.rot90(one, k) for one in (image[0], image[0].T) for k in range(4)]
        found.append(min(views, key=lambda view: view[0].tolist())[None])
    return np.stack(found)


def _noise(x):
    median = np.median(x)
    return median, 1.4826 * np.median(np.abs(x - median))


def _arcsinh(x, a=1.0):
    return np.arcsinh(a * x) / np.arcsinh(a)


def _log(x, a=1000.0):
    return np.log10(1 + a * np.maximum(x, 0)) / np.log10(1 + a)


def _sqrt(x):
    return np.sqrt(np.maximum(x, 0))


def _between(x, low, high):
    return (x - low) / (high - low)


def _minmax(x):
    return _between(x, x.min(), x.max())


def _percentiles(x):
    low, high = np.percentile(x, (1, 99))
    return _between(np.clip(x, low, high), low, high)


def _robust(x):
    median, noise = _noise(x)
    return (x - median) / noise


def _sigma(x):
    return x / _noise(x)[1]


def _background(x):
    return x - np.median(x)


def _contrast(x):
    median, noise = _noise(x)
    return _between(x, max(median - noise / 0.25, x.min()), min(median + noise / 0.25, x.max()))


def _zscale(x):
    from astropy.visualization import ZScaleInterval

    return _between(x, *ZScaleInterval().get_limits(x))


def _clip(x):
    kept = np.ones(x.shape, bool)
    for _ in range(5):
        mean, std = x[kept].mean(), x[kept].std()
        again = kept & (np.abs(x - mean) <= 3 * std)
        if (again == kept).all():
            break
        kept = again
    return np.where(kept, x, x[kept].mean())


def _clip_once(x):
    median, noise = _noise(x)
    return np.where(np.abs(x - median) <= 3 * noise, x, median)


def _rebin(x):
    height, width = x.shape
    return x.reshape(height // 2, 2, width // 2, 2).sum((1, 3))


def _rgb(r, g, b, softening=8.0, stretch=0.5):
    mean = (r + g + b) / 3
    slope = 0.1 / np.arcsinh(0.1 * softening)
    with np.errstate(all="ignore"):
        factor = np.where(mean > 0, np.arcsinh(softening * mean / stretch) * slope / mean, 0)
    colours = np.maximum(np.stack([r * factor, g * factor, b * factor], -1), 0)
    brightest = colours.max(-1, keepdims=True)
    return np.where(brightest > 1, colours / np.maximum(brightest, 1), colours)
