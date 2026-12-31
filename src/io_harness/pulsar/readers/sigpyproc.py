"""sigpyproc, which unpacks with Numba. It adds up polarizations where a whole recording is asked for, so those of
PSRFITS are read row by row.
"""

import numba
import numpy as np
from sigpyproc.header import Header
from sigpyproc.io.pfits import PFITSFile
from sigpyproc.readers import FilReader, PFITSReader

from io_harness.arrays import native
from io_harness.pulsar import contract, voltages


class Reader(contract.Reader):
    libraries = ("sigpyproc", "numba", "numpy")

    def threads(self, n):
        numba.set_num_threads(min(n, numba.config.NUMBA_NUM_THREADS))

    def about(self, path):
        if _is_sigproc(path):
            header = Header.from_sigproc(path)
            shape = [header.nsamples, header.nifs, header.nchans]
        else:
            with self.open(path) as file:
                header = Header.from_pfits(path)
                shape = [header.nsamples, file.sub_hdr.npol, header.nchans]
        about = {"shape": shape, "bits": header.nbits, "step": header.tsamp}
        return about | {"frequencies": np.asarray(header.chan_freqs, "f8")}

    def samples(self, path):
        with self.open(path) as file:
            return _part(file, 0, _length(file))

    def window(self, path, start, n):
        with self.open(path) as file:
            return _part(file, start, n)

    def scaled(self, path, start, n, weighted):
        with self.open(path) as file:
            return _part(file, start, n, True, weighted).astype("f4", copy=False)

    def dedispersed(self, path, dm):
        with FilReader(path) if _is_sigproc(path) else PFITSReader(path) as file:
            return file.dedisperse(dm, parallel=numba.get_num_threads() > 1, quiet=True).data

    def open(self, path):
        if voltages.is_other(path):
            raise NotImplementedError("only SIGPROC and PSRFITS")
        try:
            return FilReader(path) if _is_sigproc(path) else PFITSFile(path)
        except ValueError as error:
            if "SEARCH-mode" in str(error) or "Unsupported NBITS" in str(error):
                raise NotImplementedError(str(error)) from error
            raise

    def windows(self, file, starts, n, scaled):
        found = [_part(file, start, n, scaled) for start in starts]
        return np.stack(found, dtype="f4" if scaled else None)

    def band(self, file, first, last):
        if not isinstance(file, FilReader):
            return native(_part(file, 0, _length(file))[:, :, first:last])
        header = file.header
        frequency = header.fch1 + first * header.foff
        return native(file.read_block(0, header.nsamples, frequency, last - first).data.T[:, None])

    def epoch(self, path, batches, n, scaled):
        with self.open(path) as file:
            return [self.windows(file, starts, n, scaled) for starts in batches]

    def write(self, path, numbers, bits, about):
        header = Header(
            filename=path,
            data_type="filterbank",
            nchans=numbers.shape[1],
            nbits=bits,
            nsamples=len(numbers),
            source=about["source_name"],
            **{name: about[name] for name in ("fch1", "foff", "tsamp", "tstart")},
        )
        with header.prep_outfile(path, sources=()) as file:
            file.cwrite(numbers.reshape(-1))
        return path


def _is_sigproc(path):
    return path.endswith(".fil")


def _length(file):
    return file.header.nsamples if isinstance(file, FilReader) else file.sub_hdr.nsubint * file.sub_hdr.subint_samples


def _part(file, start, n, scaled=False, weighted=False):
    if isinstance(file, FilReader):
        return native(file.read_block(start, n).data.T[:, None])
    if file.sub_hdr.nbits == 2:
        raise NotImplementedError("it has levels of its own for 2 bits")
    size = file.sub_hdr.subint_samples
    first, last = start // size, -(-(start + n) // size)
    rows = [file.read_subint(row, scloffs=scaled, weights=weighted) for row in range(first, last)]
    start -= first * size
    return native((rows[0] if len(rows) == 1 else np.concatenate(rows))[start : start + n])
