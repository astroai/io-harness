"""What machine a result comes from."""

import os
import platform
import re
from pathlib import Path


def describe():
    found = {"system": f"{platform.system()} {platform.release()}", "architecture": platform.machine()}
    found["cores"] = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    processors = Path("/proc/cpuinfo")
    if processors.exists() and (model := re.search(r"model name\s*: (.*)", processors.read_text())):
        found["processor"] = model[1]
    else:
        found["processor"] = platform.processor() or "unknown"
    if hasattr(os, "sysconf") and "SC_PHYS_PAGES" in os.sysconf_names:
        found["memory_gb"] = round(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 1e9)
    return found
