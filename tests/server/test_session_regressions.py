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


def test_clock_jump_resets_onset_detector_so_new_counter_detects_onsets():
    import numpy as np

    from shared.protocol import FLAG_CLOCK_JUMP, decode_audio_frame, encode_audio_frame

    session = Session(sync_engine=SyncedEngine())
    session.connect("a")
    session.set_phone("a", sample_rate=8000)
    rng = np.random.default_rng(0)
    quiet = lambda: (rng.standard_normal(800) * 0.001).astype(np.float32)  # noqa: E731
    clap = np.concatenate([quiet()[:400], np.full(400, 0.5, np.float32)])

    def send(seq, start, samples, flags=0):
        session.ingest("a", decode_audio_frame(encode_audio_frame(samples, seq, 8000, start, flags=flags)))

    for k in range(10):
        send(k, 1_000_000 + 800 * k, quiet())
    send(10, 1_008_000, clap)
    assert session.onsets["a"], "precondition: onset before the jump"
    send(11, 0, quiet(), flags=FLAG_CLOCK_JUMP)  # the phone restarted its sample counter
    assert session.onsets["a"] == []  # old-timeline onsets are dropped
    for k in range(1, 10):
        send(11 + k, 800 * k, quiet())
    send(21, 8000, clap)
    assert any(n >= 8000 for n, _ in session.onsets["a"])


def test_pending_cluster_resolves_when_a_member_disconnects():
    grouper = EventGrouper(0.03, min_phones=3)
    for pid in ("a", "b", "c", "d"):
        grouper.add(pid, 1.0)
    ends = {"a": 2.0, "b": 2.0, "c": 2.0, "d": None}  # d left before the playout slack passed
    ready = grouper.pop_ready(ends.get)
    assert [set(ev.onsets) for ev in ready] == [{"a", "b", "c"}]

    for pid in ("a", "b", "c"):
        grouper.add(pid, 10.0)
    ends = {"a": 11.0, "b": None, "c": None}
    assert grouper.pop_ready(ends.get) == [] and grouper.pending == []  # too few left: expired


def _detection_session():
    from shared.protocol import LocalizationResult

    session = Session()
    session.record_detection(LocalizationResult(
        event_id="evt-1", timestamp_s=1.0, x_m=3.3, y_m=3.4, uncertainty_m=0.1, residual_ms=0.1,
        confidence=0.9, phones_used=["a", "b", "c"], sound_class="drone", update_seq=4))
    return session


@pytest.mark.parametrize("path", ["/api/eval/trials", "/api/eval/known-point"])
def test_trial_rejects_a_detection_updated_after_selection(path):
    session = _detection_session()
    body = {"label": "t", "gt_x_m": 3.0, "gt_y_m": 3.0, "expected_class": "drone", "event_id": "evt-1"}
    with TestClient(create_app(lambda: session)) as client:
        stale = client.post(path, json={**body, "update_seq": 3})
        assert stale.status_code == 409 and stale.json()["detail"] == "Detection was updated; reselect it"
        assert client.post(path, json={**body, "update_seq": 4}).status_code == 200
        assert client.post(path, json=body).status_code == 200  # older clients without update_seq


def test_geometry_edits_are_refused_while_recording(tmp_path):
    session = Session()
    with TestClient(create_app(lambda: session, recordings_dir=tmp_path)) as client:
        assert client.put("/api/phones/a", json={"x_m": 1.0, "y_m": 1.0}).status_code == 200
        assert client.post("/api/record/start").status_code == 200
        room = session.room.model_dump()
        moved = client.put("/api/phones/a", json={"x_m": 2.0, "y_m": 1.0})
        assert moved.status_code == 409 and moved.json()["detail"] == "Stop the recording before changing geometry"
        assert client.put("/api/room", json={**room, "temperature_c": 25.0}).status_code == 409
        assert client.put("/api/room", json={**room, "width_m": 9.0}).status_code == 409
        assert client.put("/api/room", json=room).status_code == 200  # unchanged room is fine
        relabel = client.put("/api/phones/a", json={"label": "North", "x_m": 1.0, "y_m": 1.0})
        assert relabel.status_code == 200 and relabel.json()["label"] == "North"
        assert session.phones["a"].x_m == 1.0


@pytest.mark.parametrize("bad", ["<img src=x onerror=alert(1)>", "a" * 33, "a.b", "p%201"])
def test_invalid_phone_ids_are_rejected(bad):
    from starlette.websockets import WebSocketDisconnect

    session = Session()
    with TestClient(create_app(lambda: session)) as client:
        with pytest.raises(WebSocketDisconnect) as closed:
            with client.websocket_connect(f"/ws/phone/{bad}") as ws:
                ws.send_json({"type": "phone_ping", "t": 1.0})
                ws.receive_json()
        assert closed.value.code == 1008
        assert session.phones == {}
        assert client.put(f"/api/phones/{bad}", json={"x_m": 1.0, "y_m": 1.0}).status_code in (404, 422)
        assert client.delete(f"/api/phones/{bad}").status_code == 422
        assert session.phones == {}


def test_valid_phone_ids_still_connect():
    session = Session()
    with TestClient(create_app(lambda: session)) as client:
        for pid in ("phone-a1b2", "p1", "nw", "A_b-9"):
            with client.websocket_connect(f"/ws/phone/{pid}") as ws:
                ws.send_json({"type": "phone_ping", "t": 1.0})
                assert ws.receive_json()["type"] == "phone_pong"
        assert client.put("/api/phones/phone-a1b2", json={"x_m": 1.0, "y_m": 1.0}).status_code == 200


def test_layout_turn_and_applying_locate_are_refused_while_recording(tmp_path):
    session = Session()
    with TestClient(create_app(lambda: session, recordings_dir=tmp_path)) as client:
        assert client.put("/api/phones/a", json={"x_m": 1.0, "y_m": 1.0}).status_code == 200
        assert client.post("/api/record/start").status_code == 200
        assert client.post("/api/layout/turn", json={"degrees": 15}).status_code == 409
        assert client.post("/api/locate/arm", json={"apply": True}).status_code == 409
        assert session.phones["a"].x_m == 1.0
