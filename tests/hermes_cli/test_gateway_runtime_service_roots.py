"""Explicit requested-root naming and start-response encoding contracts."""
import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

import hermes_constants


@pytest.mark.parametrize('named', [False, True])
def test_requested_service_name_does_not_borrow_callers_home(tmp_path, monkeypatch, named):
    from hermes_cli.gateway_runtime_service import service_suffix
    from hermes_cli.gateway import _profile_suffix
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    requested = tmp_path / 'custom'
    if named:
        requested = requested / 'profiles' / 'worker'
    requested.mkdir(parents=True)
    monkeypatch.setenv('HERMES_HOME', str(requested))
    installed = _profile_suffix()
    monkeypatch.setenv('HERMES_HOME', str(tmp_path / '.hermes'))
    assert service_suffix(requested) == installed


@pytest.mark.platforms("linux")
def test_service_start_does_not_decode_irrelevant_supervisor_output():
    from hermes_cli.gateway_runtime_service import ExistingService, start_existing_gateway_service
    service = ExistingService('systemd', (sys.executable, '-c', 'import sys; sys.stdout.buffer.write(bytes([255]))'))
    start_existing_gateway_service(service, deadline=time.monotonic() + 5)


def test_malformed_installed_plist_has_a_bounded_refusal():
    import plistlib
    from hermes_cli.gateway_runtime_service import _verify_binding, RuntimeStartError
    with pytest.raises(RuntimeStartError, match='service_identity_unverified'):
        _verify_binding(plistlib.loads, b'<?xml version="1.0"?><plist><dict>')
    definition = {'Label': 'ai.hermes.gateway'}
    assert _verify_binding(plistlib.loads, plistlib.dumps(definition)) == definition


@pytest.mark.platforms("linux")
def test_bare_unit_pinning_a_custom_home_agrees_with_profile_suffix(tmp_path, monkeypatch):
    """Client discovery must resolve the bare unit name that ``_profile_suffix`` resolves for the
    home a bare ``hermes-gateway.service`` pins."""
    import hermes_cli.gateway as gateway_cli
    from hermes_cli.gateway_runtime_service import service_suffix
    default_home = tmp_path / "account" / ".hermes"
    custom_home = tmp_path / "custom-home"
    unit_dir = tmp_path / "user-units"
    for p in (default_home, custom_home, unit_dir):
        p.mkdir(parents=True)
    (unit_dir / f"{gateway_cli._SERVICE_BASE}.service").write_text(
        f'[Service]\nEnvironment="HERMES_HOME={custom_home}"\n', encoding="utf-8")
    monkeypatch.setattr(gateway_cli, "user_systemd_unit_dir", lambda: unit_dir)
    monkeypatch.setattr(os, "geteuid", lambda: 1000)
    monkeypatch.setattr(hermes_constants, "account_default_hermes_home", lambda: default_home)
    monkeypatch.setenv("HERMES_HOME", str(custom_home))
    assert service_suffix(custom_home) == ""
    assert service_suffix(custom_home) == gateway_cli._profile_suffix()


@pytest.mark.platforms("linux")
def test_custom_home_without_a_bare_unit_still_hashes(tmp_path, monkeypatch):
    """No bare unit pins the custom home: ``service_suffix`` keeps hashing it (unchanged behaviour)."""
    import hermes_cli.gateway as gateway_cli
    from hermes_cli.gateway_runtime_service import service_suffix
    default_home = tmp_path / "account" / ".hermes"
    custom_home = tmp_path / "custom-home"
    unit_dir = tmp_path / "user-units"
    for p in (default_home, custom_home, unit_dir):
        p.mkdir(parents=True)
    monkeypatch.setattr(gateway_cli, "user_systemd_unit_dir", lambda: unit_dir)
    monkeypatch.setattr(os, "geteuid", lambda: 1000)
    monkeypatch.setattr(hermes_constants, "account_default_hermes_home", lambda: default_home)
    suffix = service_suffix(custom_home)
    assert suffix != ""
    assert suffix == hashlib.sha256(str(custom_home.resolve()).encode()).hexdigest()[:8]


@pytest.mark.platforms("linux")
def test_a_unit_pinning_another_home_does_not_change_this_homes_suffix(tmp_path, monkeypatch):
    """A bare unit pinning a DIFFERENT custom home must not perturb an unrelated home's suffix."""
    import hermes_cli.gateway as gateway_cli
    from hermes_cli.gateway_runtime_service import service_suffix
    default_home = tmp_path / "account" / ".hermes"
    pinned_home = tmp_path / "pinned-home"
    other_home = tmp_path / "other-home"
    unit_dir = tmp_path / "user-units"
    for p in (default_home, pinned_home, other_home, unit_dir):
        p.mkdir(parents=True)
    (unit_dir / f"{gateway_cli._SERVICE_BASE}.service").write_text(
        f'[Service]\nEnvironment="HERMES_HOME={pinned_home}"\n', encoding="utf-8")
    monkeypatch.setattr(gateway_cli, "user_systemd_unit_dir", lambda: unit_dir)
    monkeypatch.setattr(os, "geteuid", lambda: 1000)
    monkeypatch.setattr(hermes_constants, "account_default_hermes_home", lambda: default_home)
    assert service_suffix(other_home) == hashlib.sha256(str(other_home.resolve()).encode()).hexdigest()[:8]


@pytest.mark.platforms("linux")
def test_bare_unit_pinning_a_named_profile_home_keeps_the_bare_name(tmp_path, monkeypatch):
    """The pin wins over the profile branch (as in ``_profile_suffix``); without a pin the profile
    keeps its name."""
    import hermes_cli.gateway as gateway_cli
    from hermes_cli.gateway_runtime_service import service_suffix
    default_home = tmp_path / "account" / ".hermes"
    profile_home = default_home / "profiles" / "work"
    unit_dir = tmp_path / "user-units"
    for p in (default_home, profile_home, unit_dir):
        p.mkdir(parents=True)
    monkeypatch.setattr(gateway_cli, "user_systemd_unit_dir", lambda: unit_dir)
    monkeypatch.setattr(os, "geteuid", lambda: 1000)
    monkeypatch.setattr(hermes_constants, "account_default_hermes_home", lambda: default_home)
    assert service_suffix(profile_home) == "work"  # no pin: unchanged profile-name behaviour

    (unit_dir / f"{gateway_cli._SERVICE_BASE}.service").write_text(
        f'[Service]\nEnvironment="HERMES_HOME={profile_home}"\n', encoding="utf-8")
    assert service_suffix(profile_home) == ""
    monkeypatch.setenv("HERMES_HOME", str(profile_home))
    assert service_suffix(profile_home) == gateway_cli._profile_suffix()


@pytest.mark.platforms("linux")
def test_nix_generated_gateway_unit_passes_identity_verification(tmp_path, monkeypatch):
    """Regression for the unit that discovery finds but verify_systemd then rejects: build the exact
    ExecStart/Environment shape nix/homeManagerModules.nix's mkUnit renders for a renamed
    ``hermes-gateway`` unit (argv from moduleCommon.nix's gatewayArgv, which must end in "gateway run"
    for verify_gateway_argv to accept it) and assert verify_systemd verifies it."""
    from hermes_cli.gateway_runtime_service_identity import SYSTEMD_IDENTITY_PROPERTIES, verify_systemd

    home = tmp_path / "custom-home"
    home.mkdir()
    launcher = tmp_path / "hermes"
    launcher.write_text("#!/bin/true\n")
    launcher.chmod(0o755)
    # gatewayArgv: [ "<pkg>/bin/hermes" "gateway" "run" ] ++ cfg.extraArgs (here: none)
    command = f"{launcher} gateway run"
    props = {
        "User": str(os.getuid()), "DynamicUser": "no",
        "ExecStart": f"{{ path={launcher} ; argv[]={command} ; ignore_errors=no ; }}",
        # mkUnit's Environment list: processEnvironment's HERMES_HOME/HERMES_MANAGED, then PATH.
        "Environment": f'"HERMES_HOME={home}" "HERMES_MANAGED=true" "PATH=/nix/store/fake/bin"',
        "EnvironmentFiles": "", "PassEnvironment": "", "UnsetEnvironment": "", "PAMName": "",
        "RootDirectory": "", "RootImage": "", "ExecStartPre": "", "ExecCondition": "", "DropInPaths": "",
    }
    assert set(SYSTEMD_IDENTITY_PROPERTIES) <= props.keys()
    verify_systemd(props, manager_env="", home=home, system=False)  # must not raise
