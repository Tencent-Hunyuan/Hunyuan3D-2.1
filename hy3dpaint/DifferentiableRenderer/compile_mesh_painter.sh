#!/usr/bin/env bash
set -eu

# Use the inference interpreter for both headers and ABI (not a system python3-config).
exec "${PYTHON:-python}" - "$(dirname -- "$0")" <<'PY'
import os
import shlex
import subprocess
import sys
import sysconfig
from pathlib import Path

try:
    import pybind11
except ImportError as exc:
    raise SystemExit(f"Install pybind11 with {sys.executable} -m pip install pybind11==2.13.4") from exc

src = Path(sys.argv[1]).resolve() / "mesh_inpaint_processor.cpp"
suffix = sysconfig.get_config_var("EXT_SUFFIX")
if not suffix:
    raise SystemExit(f"Missing extension ABI suffix for {sys.executable}")
output = src.with_name(src.stem + suffix)
# A conda interpreter's build-time compiler may not exist on the inference host.
compiler = shlex.split(os.environ.get("CXX") or "c++")
includes = {sysconfig.get_path("include"), sysconfig.get_path("platinclude"), pybind11.get_include()}
flags = ["-O3", "-Wall", "-shared", "-std=c++11", "-fPIC"]
if sys.platform == "darwin":
    flags += ["-undefined", "dynamic_lookup"]
subprocess.run([*compiler, *flags, *(f"-I{p}" for p in sorted(includes)), str(src), "-o", str(output)], check=True)
print(f"Built {output.name} for {sys.executable}")
PY