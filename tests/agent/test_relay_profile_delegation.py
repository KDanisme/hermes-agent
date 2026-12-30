"""Relay traces across profile delegation.

A child delegated to another Hermes profile runs under that profile's own ``RelayRuntime``
(``delegated_profile_scope`` rebinds HERMES_HOME). Its session scope must still parent under the
delegating turn, or the delegation splits into two traces. A delegated child also runs inside the
parent's ``delegate_task`` managed tool call, whose #77244 guard must not leak into the child's own
worker thread, or none of the child's model/tool calls are spanned.
"""

from __future__ import annotations

import threading

import pytest

pytest.importorskip("nemo_relay")

from agent import relay_runtime


@pytest.fixture()
def two_profiles(tmp_path, monkeypatch):
    parent_home, child_home = tmp_path / "default", tmp_path / "coder"
    parent_home.mkdir()
    child_home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(parent_home))
    relay_runtime._reset_for_tests()
    yield monkeypatch, parent_home, child_home
    relay_runtime._reset_for_tests()


def _open_child_on_other_profile(two_profiles, *, pass_handle: bool):
    monkeypatch, _parent_home, child_home = two_profiles
    coordinator = relay_runtime.SESSION_COORDINATOR
    parent_lease = coordinator.acquire_conversation(
        profile_key=relay_runtime.current_profile_key(), session_id="parent", platform="cli",
    )
    parent_turn = coordinator.begin_turn(parent_lease, turn_id="t-parent", task_id="task-parent")
    handle = parent_turn.handle if pass_handle else None
    monkeypatch.setenv("HERMES_HOME", str(child_home))  # what delegated_profile_scope does
    child_lease = coordinator.acquire_conversation(
        profile_key=relay_runtime.current_profile_key(), session_id="child", platform="subagent",
        parent_session_id="parent", parent_handle=handle,
    )
    return parent_lease, parent_turn, child_lease


def test_profile_child_session_parents_under_the_delegating_turn(two_profiles):
    parent_lease, parent_turn, child_lease = _open_child_on_other_profile(two_profiles, pass_handle=True)

    assert child_lease.host is not parent_lease.host  # really two profile hosts
    assert parent_turn.handle is not None
    assert child_lease.session.handle.parent_uuid == parent_turn.handle.uuid


def test_profile_child_without_handle_is_a_new_root(two_profiles):
    """The failure mode the hand-off fixes: the other host cannot find the parent itself."""
    _parent_lease, parent_turn, child_lease = _open_child_on_other_profile(two_profiles, pass_handle=False)

    assert child_lease.session.handle.parent_uuid != parent_turn.handle.uuid


def test_same_profile_child_still_resolves_its_parent_turn(two_profiles):
    coordinator = relay_runtime.SESSION_COORDINATOR
    lease = coordinator.acquire_conversation(
        profile_key=relay_runtime.current_profile_key(), session_id="parent", platform="cli",
    )
    turn = coordinator.begin_turn(lease, turn_id="t", task_id="task")
    child = coordinator.acquire_conversation(
        profile_key=relay_runtime.current_profile_key(), session_id="child", platform="subagent",
        parent_session_id="parent",
    )
    assert child.session.handle.parent_uuid == turn.handle.uuid


def test_closed_parent_turn_gives_no_handle(two_profiles):
    """A delegation that outlives its spawning turn must not parent under the popped scope."""
    coordinator = relay_runtime.SESSION_COORDINATOR
    lease = coordinator.acquire_conversation(
        profile_key=relay_runtime.current_profile_key(), session_id="parent", platform="cli",
    )
    turn = coordinator.begin_turn(lease, turn_id="t", task_id="task")
    assert relay_runtime.relay_parent_handle_if_live(turn) is turn.handle  # live: hand off

    coordinator.end_turn(turn, outcome="completed")  # the parent finishes first

    assert relay_runtime.relay_parent_handle_if_live(turn) is None
    assert relay_runtime.relay_parent_handle_if_live(None) is None


def test_child_of_a_closed_parent_turn_opens_cleanly(two_profiles):
    """End to end through the coordinator: a dead parent yields a new root, not an error."""
    monkeypatch, _parent_home, child_home = two_profiles
    coordinator = relay_runtime.SESSION_COORDINATOR
    parent_lease = coordinator.acquire_conversation(
        profile_key=relay_runtime.current_profile_key(), session_id="parent", platform="cli",
    )
    parent_turn = coordinator.begin_turn(parent_lease, turn_id="t-parent", task_id="task-parent")
    stale_uuid = parent_turn.handle.uuid
    coordinator.end_turn(parent_turn, outcome="completed")

    monkeypatch.setenv("HERMES_HOME", str(child_home))
    child_lease = coordinator.acquire_conversation(
        profile_key=relay_runtime.current_profile_key(), session_id="child", platform="subagent",
        parent_session_id="parent", parent_handle=relay_runtime.relay_parent_handle_if_live(parent_turn),
    )
    assert child_lease.session is not None and child_lease.session.handle is not None
    assert child_lease.session.handle.parent_uuid != stale_uuid


def test_delegated_child_runs_managed_and_receives_the_parent_turn(two_profiles):
    """Drive the REAL _ChildRun path: deleting either line in child_run.py fails this test."""
    from agent.subagents.spawn import _run_single_child
    from tests.tools.test_delegate_output_schema import _StubChild, _StubParent

    coordinator = relay_runtime.SESSION_COORDINATOR
    lease = coordinator.acquire_conversation(
        profile_key=relay_runtime.current_profile_key(), session_id="parent", platform="cli",
    )
    parent_turn = coordinator.begin_turn(lease, turn_id="t", task_id="task")
    observed: dict = {}
    child = _StubChild(["done"])
    inner = child.run_conversation

    def run_conversation(user_message, task_id=None, **kw):
        observed["depth"] = relay_runtime._MANAGED_CALLBACK_DEPTH.get()
        observed["parent_turn"] = getattr(child, "_relay_parent_turn", None)
        return inner(user_message, task_id=task_id, **kw)

    child.run_conversation = run_conversation
    with relay_runtime.managed_callback_guard():  # as when delegate_task runs as a managed tool call
        assert relay_runtime._MANAGED_CALLBACK_DEPTH.get() == 1
        entry = _run_single_child(0, "goal", child, _StubParent())
        assert relay_runtime._MANAGED_CALLBACK_DEPTH.get() == 1  # the parent keeps its guard

    assert entry["status"] == "completed", entry
    assert observed["depth"] == 0  # the child's calls are managed again
    assert observed["parent_turn"] is parent_turn


def test_managed_callback_depth_reset_is_restored():
    with relay_runtime.managed_callback_guard():
        token = relay_runtime.reset_managed_callback_depth()
        assert relay_runtime._MANAGED_CALLBACK_DEPTH.get() == 0
        relay_runtime.restore_managed_callback_depth(token)
        assert relay_runtime._MANAGED_CALLBACK_DEPTH.get() == 1
    assert relay_runtime._MANAGED_CALLBACK_DEPTH.get() == 0


class _Subscribers:
    def __init__(self, wedge: threading.Event | None = None) -> None:
        self.flushes, self._wedge = 0, wedge

    async def flush_async(self) -> None:
        self.flushes += 1
        if self._wedge is not None:
            self._wedge.wait()


class _Relay:
    def __init__(self, wedge: threading.Event | None = None) -> None:
        self.subscribers = _Subscribers(wedge)


def test_host_shutdown_flushes_while_a_sibling_profile_keeps_relay_alive():
    config = relay_runtime._ProcessRelayPluginConfiguration()
    first, sibling, relay = object(), object(), _Relay()
    config._owners = {id(first), id(sibling)}

    config.flush_while_shared(first, relay)

    assert relay.subscribers.flushes == 1


def test_last_host_leaves_the_flush_to_final_cleanup():
    config = relay_runtime._ProcessRelayPluginConfiguration()
    last, relay = object(), _Relay()
    config._owners = {id(last)}

    config.flush_while_shared(last, relay)

    assert relay.subscribers.flushes == 0


def test_wedged_shutdown_flush_is_bounded(monkeypatch):
    monkeypatch.setattr(relay_runtime, "SCOPE_OP_TIMEOUT", 0.2)
    wedge = threading.Event()
    config = relay_runtime._ProcessRelayPluginConfiguration()
    first, sibling, relay = object(), object(), _Relay(wedge)
    config._owners = {id(first), id(sibling)}
    try:
        done = threading.Event()
        threading.Thread(target=lambda: (config.flush_while_shared(first, relay), done.set()), daemon=True).start()
        assert done.wait(timeout=5), "a wedged exporter must not hang host shutdown"
    finally:
        wedge.set()
