# For those who change this repository

- Run `ruff check . && ruff format --check . && pytest` before a commit. The tests need no data and no libraries.
- The harness stays small. It has no plugins, no configuration files beside data.toml and readers.toml, and depends on
  NumPy alone. The code that runs in the process of a reader is worker.py, question.py, answers.py, data.py, family.py and
  reader.py. Keep it importable on Python 3.11 without anything but NumPy.
- A reader shows a library at its best and as it is. Use the calls that its manual recommends, and do not correct its
  answers. What a user would not do, such as leaving out comment cards, belongs in `finish`, after the clock.
- The truth reader is another implementation than what is tested. Where it is wrong itself, repair it in the truth reader
  and say why there.
- A number in a report needs the file it came from (`-o`), and one machine. Never compare times of two runs.
- Files come from public archives. Nothing from a private repository is named here.
