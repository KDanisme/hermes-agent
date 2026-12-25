"""Pin the Nix-computed gateway service/label names to Hermes's own Python rule.

nix/moduleCommon.nix reimplements hermes_cli.gateway._profile_suffix() /
get_service_name() and hermes_cli.gateway_launchd.get_launchd_label() so the
Nix modules can name their systemd unit / launchd agent without hardcoding a
name that can drift from what hermes_cli.gateway_runtime_service's own
service discovery looks for (see the long comment in moduleCommon.nix for the
consequence of a mismatch: a Nix-installed gateway becomes invisible to
Hermes's own discovery, a competing unmanaged gateway wins the host lock, and
the real unit crash-loops). This test calls the real Python implementation
with the same two homes the Nix side was given, and asserts byte-for-byte
agreement, so the two definitions can never silently diverge again.

The REQUESTED-home form (hermes_cli.gateway_runtime_service.service_suffix)
is used directly: it already takes a home Path argument instead of reading
HERMES_HOME out of the process environment, which is exactly what both this
test and the real discovery functions (_systemd, _launchd) need.
hermes_constants.account_default_hermes_home() is monkeypatched to the same
fixture home the Nix side was given, so the test's result does not depend on
whatever account this check happens to build under.
"""
from __future__ import annotations

import sys
from pathlib import Path

import hermes_constants
from hermes_cli.gateway_runtime_service import service_suffix

(
    default_hermes_home,
    custom_hermes_home,
    nix_default_suffix,
    nix_custom_suffix,
    nix_default_unit,
    nix_custom_unit,
    nix_default_label,
    nix_custom_label,
) = sys.argv[1:]

hermes_constants.account_default_hermes_home = lambda: Path(default_hermes_home)

py_default_suffix = service_suffix(Path(default_hermes_home))
py_custom_suffix = service_suffix(Path(custom_hermes_home))


def unit_name(suffix: str) -> str:
    return f"hermes-gateway-{suffix}.service" if suffix else "hermes-gateway.service"


def launchd_label(suffix: str) -> str:
    return f"ai.hermes.gateway-{suffix}" if suffix else "ai.hermes.gateway"


failures = []

if py_default_suffix != "":
    failures.append(f"default home suffix: Python gave {py_default_suffix!r}, expected ''")
if py_default_suffix != nix_default_suffix:
    failures.append(f"default home suffix: Nix gave {nix_default_suffix!r}, Python gave {py_default_suffix!r}")
if py_custom_suffix != nix_custom_suffix:
    failures.append(f"custom home suffix: Nix gave {nix_custom_suffix!r}, Python gave {py_custom_suffix!r}")

py_default_unit = unit_name(py_default_suffix)
py_custom_unit = unit_name(py_custom_suffix)
if nix_default_unit != py_default_unit:
    failures.append(f"default unit name: Nix gave {nix_default_unit!r}, Python gave {py_default_unit!r}")
if nix_custom_unit != py_custom_unit:
    failures.append(f"custom unit name: Nix gave {nix_custom_unit!r}, Python gave {py_custom_unit!r}")

py_default_label = launchd_label(py_default_suffix)
py_custom_label = launchd_label(py_custom_suffix)
if nix_default_label != py_default_label:
    failures.append(f"default launchd label: Nix gave {nix_default_label!r}, Python gave {py_default_label!r}")
if nix_custom_label != py_custom_label:
    failures.append(f"custom launchd label: Nix gave {nix_custom_label!r}, Python gave {py_custom_label!r}")

if failures:
    raise AssertionError("gateway service name mismatch between Nix and Python:\n  - " + "\n  - ".join(failures))

print(f"PASS: Nix and Python agree — default: {py_default_unit!r}, custom: {py_custom_unit!r}")
