"""Spans from different Hermes profiles in ONE process carry their own ``hermes.profile``.

Relay's OTLP ``service.name`` is a process-wide Resource field: the first profile host to start
initializes the plugin configuration for every profile hosted by the process, so a delegated coder
profile exports as the default profile's service. Each Hermes-owned scope therefore carries
``hermes.profile`` as scope metadata, which the exporter's ``promote_metadata_prefixes`` turns into a
per-SPAN attribute (a Resource attribute would be shared by all spans and could not differ).
"""

from __future__ import annotations

import json

import pytest

pytest.importorskip("nemo_relay")

from agent import relay_runtime
from hermes_cli.relay_plugin_migrate import dumps_toml


def _write_relay_config(path, out_dir):
    from nemo_relay import observability as obs

    sink = obs.OpenTelemetryFileSinkConfig(
        output_directory=str(out_dir), filename="spans.jsonl", service_name="hermes-agent",
        promote_metadata_prefixes=["hermes.profile"],
    )
    spec = obs.ComponentSpec(config=obs.ObservabilityConfig(
        opentelemetry=obs.OpenTelemetrySectionConfig(enabled=True, file_sinks=[sink]),
    ))
    path.write_text(dumps_toml({"version": 1, "components": [spec.to_dict()]}), encoding="utf-8")


def _exported_spans(out_dir):
    spans = []
    for line in (out_dir / "spans.jsonl").read_text().splitlines():
        for resource_spans in json.loads(line)["resourceSpans"]:
            service = {a["key"]: a["value"].get("stringValue") for a in resource_spans["resource"]["attributes"]}
            for scope_spans in resource_spans["scopeSpans"]:
                for span in scope_spans["spans"]:
                    attrs = {a["key"]: a["value"].get("stringValue") for a in span["attributes"]}
                    spans.append((span["name"], service.get("service.name"), attrs.get("hermes.profile")))
    return spans


@pytest.fixture()
def hermes_root(tmp_path, monkeypatch):
    root = tmp_path / "hermes"
    (root / "profiles" / "coder").mkdir(parents=True)
    config, out_dir = tmp_path / "relay-plugins.toml", tmp_path / "out"
    out_dir.mkdir()
    _write_relay_config(config, out_dir)
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setenv(relay_runtime.RELAY_PLUGINS_CONFIG_ENV, str(config))
    relay_runtime._reset_for_tests()
    yield root, out_dir
    relay_runtime._reset_for_tests()


def _run_turn(monkeypatch, home, session_id):
    monkeypatch.setenv("HERMES_HOME", str(home))
    coordinator = relay_runtime.SESSION_COORDINATOR
    lease = coordinator.acquire_conversation(
        profile_key=relay_runtime.current_profile_key(), session_id=session_id, platform="cli",
    )
    turn = coordinator.begin_turn(lease, turn_id=f"t-{session_id}", task_id=f"task-{session_id}")
    coordinator.end_turn(turn, outcome="completed")
    return lease


def test_two_profiles_in_one_process_export_distinct_profile_attributes(hermes_root, monkeypatch):
    root, out_dir = hermes_root
    default_lease = _run_turn(monkeypatch, root, "s-default")
    coder_lease = _run_turn(monkeypatch, root / "profiles" / "coder", "s-coder")

    assert default_lease.host is not coder_lease.host  # really two profile hosts, one Relay config
    assert (default_lease.host.profile_name, coder_lease.host.profile_name) == ("default", "coder")

    relay_runtime._reset_for_tests()  # closes sessions and flushes the exporter
    spans = _exported_spans(out_dir)
    turns = {profile for name, _svc, profile in spans if name == relay_runtime.TURN_SCOPE}
    assert turns == {"default", "coder"}
    # Documents the limitation this works around: service.name is still the first host's.
    assert {svc for _name, svc, _profile in spans} == {"hermes-agent"}


def test_unnameable_profile_adds_no_attribute(monkeypatch):
    import hermes_cli.profiles as profiles

    monkeypatch.setattr(profiles, "get_active_profile_name", lambda: "custom")
    assert relay_runtime._active_profile_display_name() == ""

    def boom():
        raise RuntimeError("no profile layout")

    monkeypatch.setattr(profiles, "get_active_profile_name", boom)
    assert relay_runtime._active_profile_display_name() == ""  # labelling never blocks host construction
    assert relay_runtime.RUNTIME_PROFILE_KEY not in relay_runtime.runtime_metadata("rid", profile_name="")
    assert relay_runtime.runtime_metadata("rid", profile_name="coder")[relay_runtime.RUNTIME_PROFILE_KEY] == "coder"
