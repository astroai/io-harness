# io-harness

Asks libraries that read and write scientific files the same questions about the same real files, and compares

- the **answers**, bit by bit, with those of an independent library, and
- the **times**, in turns, with other versions, other libraries, and the least that the machine has to do.

Each library, and each version of it, runs in a process and an environment of its own. So two versions of one library
can compete, and one that crashes, hangs or eats all memory is a line in the report and not the end of the run.

| family | what the questions are about |
| --- | --- |
| `fits` | images, compressed or not, and boxes from them. Headers. Tables, also packed ones. Writing and changing files, checked by fitsverify as well. Tables for pandas, Polars, Astropy and Arrow. Training sets. Steps before a model. Commands. Files on servers |
| `hdf5` | arrays, tables, attributes and small parts of 14 kinds of files, from satellites to brains. What the files of netCDF, MATLAB, pandas and AnnData mean. Models of PyTorch and Keras. Training sets. Writing and changing. Files on servers |
| `visibilities` | Measurement Sets of versions 2 and 4, and uvfits, of 14 telescopes: whole observations, parts of them, channels, and what describes them |
| `zarr` | stores of versions 2 and 3, with shards or without, of weather, the Sun and microscopes: whole arrays, cutouts, points, and training sets. All types, codecs and filters that are common. Writing. Stores on servers |
| `asdf` | images of the Roman Space Telescope and its mosaics, the reference files of the standard, and what is in the trees: values, tags, arrays in blocks or in the text, tables, masks. Cutouts, training sets, writing. Files on servers |
| `pulsar` | recordings in SIGPROC and PSRFITS, with 1 to 32 bits for each number, and folded pulses: the numbers of the file, and scaled and weighted ones. Windows, bands, dispersion, training sets, writing. Files on servers. `sweep` also has filterbanks in HDF5, time series of PRESTO, and voltages in GUPPI, DADA, VDIF, Mark 5B and Mark 4 |
| `hats` | catalogs of Gaia and of variable stars, some with light curves: whole ones, cones, boxes, polygons, ids, the nearest neighbour in another catalog. Training sets. Catalogs on servers |

[The census](census/README.md) counts which codecs, layouts and tile shapes the FITS files of public archives really have,
over 1,512 files, and so which questions about them matter most.

## Use

It needs Linux, Python 3.11 or later with NumPy, a C compiler, and [uv](https://docs.astral.sh/uv/), which installs the
libraries.

    pip install -e .                 # or: PYTHONPATH=src python -m io_harness.cli
    io-harness data fetch fits       # 0.8 GB of public files, once, into ~/.cache/io-harness
    io-harness data fetch fits --large                # and those of several GB, for a machine with much memory

While you work on a library, give the interpreter of the environment that your build is installed in. The first reader
is the one that has to become quicker, the second is the one it is measured against.

    NEW=new=torchfits@$HOME/envs/dev/bin/python

    io-harness parity fits $NEW -j 4                                  # are all answers right?
    io-harness speed fits $NEW torchfits-141 machine                  # is it twice as fast, or is the machine the limit?
    io-harness speed fits $NEW torchfits-141 machine -q "*cutouts*"   # one piece of it
    io-harness speed fits $NEW torchfits-141 -q "DESI: 3 of*" --seconds 0.3 -o out.json
    io-harness show out.json other.json                               # the tables again, with the parts of a run joined
    io-harness show --short *.json                                    # one line for each pair, and where NEW is slower
    io-harness show --since before.json now.json                      # what may have become faster or slower

`-q` takes the name of a question or a group, with `*` for anything, and can be repeated. `parity` ends with status 1
when an answer is wrong. With `--truth old=torchfits@/another/python` it compares two builds with each other.
`IO_HARNESS_THREADS=16` changes the questions about 4 threads, and `IO_HARNESS_DATA` says where the files lie, for example
on the storage that you want to know about.

The Python after the `@` decides which build of a library is asked. `PYTHONPATH` does not, because the workers get one of
their own. So install a build into an environment, one for each build that takes part.

Several races may run at once. They take turns, question by question, through the lock on `/tmp/bolide-timing.lock`. Hold
the same lock around other heavy work on the machine, such as a build (`flock /tmp/bolide-timing.lock cargo build`), but
never around a whole `speed` command, which would then wait for itself. It says so after a minute.

    io-harness parity fits $NEW --way often      # and when much was asked before? See below
    io-harness parity fits $NEW --way threads    # are they still right when 6 threads ask at once?
    io-harness parity fits $NEW --way fork       # and in a forked process, as in the data loader of PyTorch?
    io-harness damage hdf5 mine=torchhdf5@$PYTHON h5py --tries 500 --keep found   # nobody's file is always whole

`--way often` asks for up to 8 things of a kind, such as cutouts at other places, again and again in any order, first from
one thread and then from 6. A library that keeps something from one call for the next, such as unpacked tiles, must give
the same answers as at first. A check that asks for everything once does not see that.

`damage` gives a reader changed copies of the files, with a limit on its time and memory. It should refuse them or answer
as the truth does. A crash, a hang, or a request for all memory is a failure, and `--keep` saves the file that caused it.
With `--live` the files are whole at first and get shorter while the reader has them open, as when another program writes
them anew. The system kills a reader there that maps files into its memory, unless it handles the signal.
`examples/safe_map.c` shows how, without a jump out of the handler.
In some of these tries another program writes other numbers over the whole file, and the old ones again: without a pause,
or once in the middle of each reading. The other numbers come from one bit in each byte, or from the library of the
format, which also packs them. An answer may then be that of either version, or an error, but not a mix of both. In
others, that library changes the file in its place between two readings, and what was known of it is no longer true.
Where a question is about a folder, one file in it is changed, and mostly one that the question needs.
`--kind` asks for one of these only. h5py, fitsio and Astropy mix two versions in about every fourth try.

    io-harness vary fits $NEW --tries 1000 --keep found    # files that are right, but unlike those of the archives

`vary` writes new files with random numbers of many kinds, stored in each way that is common, such as tiles that were
packed with any setting of DEFLATE. The answers have to be those of the truth. That finds the rare case in a decoder that
no real file of a small collection needs. The number of a try always stands for the same file, and `--first` goes on
where another run has stopped.

    io-harness sweep hdf5 $NEW h5py -j 4                   # everything about many files that no question was made for
    io-harness sweep asdf $NEW -f "Webb-*" --drop          # some of them, without keeping what had to be fetched
    io-harness data add hdf5 NAME https://… "what it has"  # one more such file
    io-harness damage hdf5 $NEW --more --tries 1000        # damaged copies of those that are here and small

`sweep` needs no questions. The `plan.py` of a family looks into each file of `more.toml` and asks for everything, for
random parts, rows and boxes of each kind of array that it finds, and twice, because a library may remember something.
Where the first reader takes 1.5 times as long as the best of the others, the report says so. So a file of an instrument
that nobody has tried yet costs one line, and its faults show up before anybody knows what is special about it. It also
has the libraries write these files again, or change a copy, and reads that with the library that is the truth.

Some questions are about files on a server, http:// and s3://. The harness has one of its own (`server.py`), which can be
near, far away, or in trouble: it is busy once, breaks a connection, or only sends whole files. A question about
distance is a matter of how many requests a library makes, and in what order, so it needs no network and gives the same
times everywhere. A library that reads s3:// through fsspec needs s3fs in its environment.

Three checks for a new version of a library:

    io-harness gate fits $NEW $OLD --seconds 0.2                          # PASS, or what is now wrong or slower
    io-harness names torchfits OLD_PYTHON NEW_PYTHON --gone gone.txt      # public names and arguments that got lost
    python -m pytest -p io_harness.known --known known.txt tests/         # old tests: fails if a new one fails

And one for the questions themselves:

    io-harness untouched fits $NEW torchfits                              # public functions that no question calls

## What the numbers mean

- **Times as fast** is the ratio of the medians, with the range that holds 95 % of what comes out when the rounds are
  drawn again. All readers take turns within a round, so a disturbance of the machine hits them alike.
- **The machine has phases**, above all one that is shared. For minutes its memory or its other processors are slower, and
  the same library was 1.6 times as fast in one run as in the next. So a race asks everything in two passes, or more with
  `--passes`. To judge a change of your own, put both builds in one race, as `new=…` and `old=…`. `show --since` compares
  two runs, and only points at what may be worth such a race.
- **The machine alone** is a small C program that knows where the numbers are, and only gets them and puts their bytes in
  order. It tries several ways and keeps the quickest. A reader within 25 % of it is *at the limit of the machine*.
  It has no answer where something has to be decoded. There, *short* says nothing about what is possible. For a whole
  part of a Measurement Set it copies the bytes, but does not put them into the order of the rows. One of the ways is a
  mapping of the file, which kills a program when another one cuts the file off, unless it handles the signal as
  `examples/safe_map.c` does. `IO_HARNESS_MAPS=0` shows the limit for those who only read.
  Nobody can reach the limit for a cold file on distant storage whose structures are scattered: a reader has to find the
  numbers first, and each step on the way there is a wait of its own.
- **Cold** means that the file is not in the page cache, which is checked before each call. The memory of the disk or of
  the host below a virtual machine may still have it, and so may a file server. Questions about a small part of a file
  therefore make a new copy for each call. Otherwise the server would have more of the file for a library whose earlier
  calls have read more than they needed.
- **The second time from a cold disk** shows what a quick first reading costs. A library that reads past the page cache
  leaves nothing there, and then the next reading, or another process, has to wait for the disk again.
- **One thread** is what a question allows unless its name says otherwise, and it gets one core for it (on Linux), another
  one in each round. A library that starts more threads all the same gains nothing by them.
- A question gets new places, rows and names of files in each round, the same for all readers. Whoever is quick answers
  several times in a round, for 20 ms in all. Before that come half as many calls that do not count, at least one, because
  the first ones find in the caches what the others have left there. Cold calls all count.
- **A loop over cold files** can end differently from a single cold call. After a pause the machine has to wake up, which
  takes all the same time, and what is read ahead for one file can delay the next. A training sees the loop.
- **Memory**: `--way threads` keeps 6 answers for each of the `-j` workers. With the files of `--large`, of 5 GB each, that
  can be more than the machine has, so ask for those with `-j 1` and `-q`. Each answer that is compared lies in a file, that
  of the truth as well, in the folder that `TMPDIR` names.

## Plug in

**A library.** Write a file with a class `Reader`, and implement the methods of the contract that the library can do in
one or a few calls, in the way that its manual recommends for speed. What is left out counts as not offered. Do not
repair wrong answers. `src/io_harness/fits/readers/fitsio.py` is a short example. It can lie anywhere:

    io-harness parity fits mine=path/to/mine.py@path/to/bin/python

If others can install the library, put the file into `readers/`, and add an entry to `readers.toml`.

**A question.** Add a `Question` to `questions.py` of the family. `rule` says how exact the answer has to be: to the bit,
or with a tolerance where a codec or the order of additions decides about the last digits. `question.py` explains the fields. If no method of the
contract fits, add one with a docstring that says exactly what the answer is, and implement it in the truth reader.

**A file.** Add an entry to `data.toml`: public, from a stable https address, with size and hash, and with what a careless
reader gets wrong there. `io-harness data fetch` tells the hash when it is missing.

A file that is only one more of its kind, or from an instrument that nobody has tried, goes to `more.toml` instead, with
`io-harness data add`, which finds out its size and hash. `sweep` asks about it at once.

A folder of which only some files are needed, such as the chunks of a few hours in a store of 40 years, gets the address
of the folder and a list of its `parts`.

If it has to be made from others, name a function of `make.py` instead of an address. It runs in an environment of its
own, with what `[make]` in `readers.toml` requires.

**Another kind of files.** A family is a folder with a contract, questions, files and readers, with a `varied.py` if it can
write files for `vary`, and a `plan.py` for `sweep`. `tests/toy` is a complete one with small files. It does not have to
be in this package: a path such as `./checks/myfamily` works as well.
