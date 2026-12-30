# Handoff: io-harness

State on 29 December 2026. For whoever goes on with it, a person or an agent. The [README](README.md) says how to use it,
and [AGENTS.md](AGENTS.md) has the rules.

- **What it is.** It asks libraries that read scientific files the same questions about real public files, and compares
  answers bit by bit, and times in turns. The families are `fits`, `hdf5` and `visibilities`.
- **State.** All 1,123 answers of the newest torchfits 2.0, torchhdf5 and torchvisibility are right, alone, from threads
  and again and again. After a fork, two questions about torchfits hang, because they ask PyTorch for four threads there.
  They do so with torchfits 1.4.1, too. 2,547 tries with files that were damaged or changed during a read gave no crash, no
  hang and no mixed data.
- **The last race** was on 16 cores of a cluster on 27 December: torchfits 2.0 is 6.2 times as fast as 1.4.1 over 330
  questions, 28 times as fast as fitsio and Astropy, torchhdf5 6 times as fast as h5py, and torchvisibility 7.4 times as fast
  as casacore and 12.4 times as fast as xradio.

## Open

1. There are no questions about ASDF, Zarr, HATS or files of pulsars yet. The four libraries for them only have tests of
   their own.
2. There are no questions about tables on servers that come in parts, which torchfits can do since 29 December.
3. Of the 330 questions about torchfits, 34 are short of twice as fast without the machine being the limit: 14 wait for
   pandas, Astropy, Arrow or Parquet, 7 for a server, and the rest for the system.
4. Times have not been measured again since 27 December. Only answers have.
