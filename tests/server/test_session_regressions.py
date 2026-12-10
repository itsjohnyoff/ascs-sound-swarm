"""Regressions found in the December audit: stale arms, layout turns, room resizes, phone removal."""

import asyncio

import pytest
from fastapi.testclient import TestClient

from backend.server.app import create_app
from backend.server.events import EventGrouper, EventLoop, max_spread_s
from backend.server.session import ARM_TIMEOUT_S, Session
from shared.protocol import RoomConfig
from sim.room import CENTRED_ROOM


class SyncedEngine:
    """Every phone is synced until its clock is invalidated."""

    def __init__(self):
        self.jumps: list[str] = []

    def mark_clock_jump(self, phone_id):
        self.jumps.append(phone_id)

    def is_synced(self, phone_id):
        return phone_id not in self.jumps

    def to_global(self, phone_id, n):
        return n / 8000


def _synced_session(**positions) -> Session:
    session = Session(sync_engine=SyncedEngine())
    session.update_room(CENTRED_ROOM)
    for pid, (x, y) in positions.items():
        session.connect(pid)
        session.set_phone(pid, x_m=x, y_m=y)
    session.sync_engine.jumps.clear()  # placing the phones unsynced them; now a calibration ran
    for pid in positions:
        session.phones[pid] = session.phones[pid].model_copy(update={"sync_state": "synced", "residual_ms": 0.2})
    return session


def test_abandoned_calibration_arm_stops_blocking_detections():
    session = _synced_session(a=(1, 1))
    run = session.arm("lfm_single")
    assert session.calibration_armed()
    assert session.snapshot()["calibration_status"] == "armed"

    run.armed_at_s -= ARM_TIMEOUT_S + 1  # the dashboard never came back to solve
    assert not session.calibration_armed()
    assert session.snapshot()["calibration_status"] != "armed"

    session.onsets["a"] = [(16000, 0.0)]
    loop = EventLoop(session, lambda _: None, min_phones=3)
    loop._collect_onsets(session.sync_engine)
    assert [ev.onsets for ev in loop.grouper.pending] == [{"a": 2.0}]


def test_turning_the_layout_keeps_phones_synced():
    # Turning about the speaker keeps every phone's distance to it, which is all sync depends on.
    session = _synced_session(a=(5.0, 3.0), b=(4.0, 1.5), c=(2.5, 3.0))
    session.turn_layout(90, mirror=False)
    session.turn_layout(0, mirror=True)
    assert (session.phones["a"].x_m, session.phones["a"].y_m) == pytest.approx((4.0, 4.0))
    assert session.sync_engine.jumps == []
    assert {p.sync_state for p in session.phones.values()} == {"synced"}
    assert session.phones["a"].residual_ms == 0.2


def test_turn_that_hits_a_wall_resyncs_only_that_phone():
    session = _synced_session(a=(7.5, 3.0), b=(5.0, 3.0))  # a is 3.5 m from the speaker at (4, 3)
    session.turn_layout(180, mirror=False)  # a lands at (0.5, 3), b at (3, 3): both still inside
    assert session.sync_engine.jumps == []
    session.turn_layout(90, mirror=False)  # a would land at y = -0.5 and is clamped onto the wall
    assert session.sync_engine.jumps == ["a"]
    assert session.phones["a"].sync_state == "unsynced"
    assert session.phones["b"].sync_state == "synced"


def test_room_shrink_clamps_offline_phones_instead_of_refusing():
    session = Session()
    with TestClient(create_app(lambda: session)) as client:
        session.set_phone("gone", x_m=7.5, y_m=5.5, connected=False)
        session.connect("here")
        session.set_phone("here", x_m=1.0, y_m=1.0)
        small = {"width_m": 5, "height_m": 4, "temperature_c": 20, "speaker_x_m": 2.5, "speaker_y_m": 2}
        assert client.put("/api/room", json=small).status_code == 200
        assert (session.phones["gone"].x_m, session.phones["gone"].y_m) == (5.0, 4.0)

        session.set_phone("here", x_m=4.5, y_m=1.0)
        tiny = {**small, "width_m": 4, "speaker_x_m": 2}
        assert client.put("/api/room", json=tiny).status_code == 422  # a phone on screen stays put


def test_event_grouper_follows_room_size():
    session = Session(sync_engine=SyncedEngine())
    loop = EventLoop(session, lambda _: None)
    asyncio.run(loop.process_once())  # adopts the current clock epoch, so no rebuild hides the bug
    session.update_room(RoomConfig(width_m=30, height_m=20, speaker_x_m=15, speaker_y_m=10))
    asyncio.run(loop.process_once())
    assert loop.grouper.max_spread_s == pytest.approx(max_spread_s(session.room))
    assert isinstance(loop.grouper, EventGrouper)


def test_removed_phone_takes_its_hello_position_when_it_rejoins():
    session = Session()
    with TestClient(create_app(lambda: session)) as client:
        session.set_phone("old", x_m=2.0, y_m=2.0, connected=False)
        session.positioned.add("old")
        session.located["old"] = (2.0, 2.0)
        assert client.delete("/api/phones/old").status_code == 204
        assert "old" not in session.positioned and "old" not in session.located
        assert session.hello_position("old", {"x_m": 6.0, "y_m": 1.0}) == {"x_m": 6.0, "y_m": 1.0}


def test_recent_detections_limit_is_validated():
    with TestClient(create_app()) as client:
        assert client.get("/api/detections/recent?limit=0").status_code == 422
        assert client.get("/api/detections/recent?limit=-3").status_code == 422
        assert client.get("/api/detections/recent?limit=5").status_code == 200
