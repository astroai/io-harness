"""What a library for recordings of pulsars can be asked, and what its answers have to be.

A file of SIGPROC (.fil) or PSRFITS (.sf, .fits) has a number for each sample, polarization and channel, in this order,
also where the file has one polarization. A file with folded pulses has one for each subintegration, polarization,
channel and bin of the pulse. Channels stay in the order of the file, and nothing is added up. The numbers of the file
may come in any type that holds them. Where "scaled" ones are asked for, they are floats of 32 bits,

    (number - ZERO_OFF) * DAT_SCL + DAT_OFFS

with the columns of PSRFITS for the row, the polarization and the channel, and just the numbers for SIGPROC.
"""

from io_harness import reader

OPENED = ("windows", "band")  # the methods for an open file


class Reader(reader.Reader):
    # ---- a file that nobody has open ----

    def about(self, path):
        """{"shape": as above, "bits": of a number in the file, "step": seconds from sample to sample, or None for
        folded pulses, "frequencies": the middle of each channel in MHz, as an array}
        """
        raise NotImplementedError

    def begin(self, path):
        """When the first sample began: [the day, as a modified Julian date, the seconds since it began]."""
        raise NotImplementedError

    def samples(self, path):
        """All numbers of the file."""
        raise NotImplementedError

    def window(self, path, start, n):
        """The numbers of `n` samples from `start` on."""
        raise NotImplementedError

    def scaled(self, path, start, n, weighted):
        """The same, scaled, and also multiplied by the weights DAT_WTS if they should be."""
        raise NotImplementedError

    def folded(self, paths):
        """All of each of these files with folded pulses, scaled, [array, ...]."""
        raise NotImplementedError

    def column(self, path, name):
        """A column of the table SUBINT of PSRFITS, [rows], or [rows, numbers in a row] if they have several."""
        raise NotImplementedError

    def dedispersed(self, path, dm):
        """The sum over all channels of a file with one polarization, for each sample. A channel is taken as many
        samples later as its signal comes after that of the first channel, 4148.808 * dm * (f^-2 - f_first^-2) / step,
        rounded. There are sums only for samples that have all channels.
        """
        raise NotImplementedError

    # ---- an open file ----

    def open(self, path):
        """The file, ready for many reads. What it returns stays with the library."""
        raise NotImplementedError

    def windows(self, file, starts, n, scaled):
        """`n` samples from each of `starts` on, [len(starts), n, polarizations, channels]."""
        raise NotImplementedError

    def band(self, file, first, last):
        """All samples of the channels from `first` to before `last`."""
        raise NotImplementedError

    def epoch(self, path, batches, n, scaled):
        """`windows` for each list of starts in `batches`, [array, ...]. The file is opened for it."""
        raise NotImplementedError

    def distant(self, url, ask, given):
        """The answer to `ask`, one of the methods, for a file at http:// or s3://. Nothing of it has been read before.
        For a method for an open file it is opened first, and `folded` gets this one file.
        """
        raise NotImplementedError

    # ---- writing ----

    def write(self, path, numbers, bits, about):
        """Write a new file of SIGPROC with small whole numbers [samples, channels] in so many bits, and return its
        path. `about` has "fch1" and "foff" in MHz, "tsamp" in seconds, "tstart" as a Julian date, and "source_name".
        """
        raise NotImplementedError

    def rewrite(self, path, new, ending, start, n):
        """Write `n` samples of a recording, from `start` on, into the new folder `new`, as a file whose name has this
        ending: ".fil" for SIGPROC, ".sf" for PSRFITS, ".h5" for a filterbank in HDF5, ".dat" for PRESTO, ".raw" for
        GUPPI and ".dada". It has the same numbers, frequencies and times. Return its path, or for PRESTO the folder.
        """
        raise NotImplementedError
