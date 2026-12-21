r"""Hotkeys via RegisterHotKey: registration, F8 kill releases held input, rebind, stop.

    .venv\Scripts\python -m tests.test_hotkeys

No key is pressed anywhere: a WM_HOTKEY message is posted to the hotkey thread itself,
which is exactly what Windows sends when the registered key is pressed.
"""
from __future__ import annotations

import ctypes
import json
import sys
import threading
import time

from deepline.hotkeys import WM_HOTKEY, Hotkeys, vk_for
from deepline.inputs import NullBackend

U32 = ctypes.windll.user32 if sys.platform == "win32" else None
BIND = {"toggle": "f6", "recalibrate": "f7", "kill": "f8", "record": "f9"}


def _press(hk: Hotkeys, action: str) -> None:
    hid = next(i for i, a in hk._ids.items() if a == action)
    U32.PostThreadMessageW(hk._tid, WM_HOTKEY, hid, 0)


def _wait(pred, t=2.0):
    end = time.time() + t
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.01)
    return False


def test_vk_names():
    assert vk_for("f8") == 0x77 and vk_for("f6") == 0x75 and vk_for("F12") == 0x7B
    assert vk_for("x") == ord("X") and vk_for("5") == ord("5") and vk_for("pause") == 0x13
    assert vk_for("arrowup") == 0x26 and vk_for("nonsense") is None
    return "ok"


def test_kill_releases_everything():
    inp = NullBackend()
    inp.key_down("e")
    inp.mouse_down("left")
    killed = {"thread": None}

    def kill():
        inp.enabled = False
        inp.release_all()
        killed["thread"] = threading.current_thread().name

    ran = []
    hk = Hotkeys(BIND, {"toggle": lambda: ran.append("toggle")}, kill=kill)
    hk.start()
    try:
        assert "kill" in hk._ids.values(), f"F8 not registered: {hk.failed}"
        assert set(hk._ids.values()) | set(hk.failed) == set(BIND)
        _press(hk, "kill")
        assert _wait(lambda: killed["thread"]), "kill never ran"
        assert killed["thread"] == "hotkeys", "kill must run synchronously on the hotkey thread"
        assert not inp._held_keys and not inp._held_buttons, "input still held after kill"
        if "toggle" in hk._ids.values():
            _press(hk, "toggle")
            assert _wait(lambda: ran == ["toggle"]), "toggle handler did not run"
    finally:
        hk.stop()
    note = f" (taken by another program here: {hk.failed})" if hk.failed else ""
    return "F8 released key + button on the hotkey thread" + note


def test_rebind_and_stop():
    hit = []
    hk = Hotkeys(BIND, {}, kill=lambda: hit.append("kill"))
    hk.start()
    n = len(hk._ids)
    try:
        hk.rebind(dict(BIND, kill="f10"))
        assert _wait(lambda: "f10" in [hk.bindings[a] for a in hk._ids.values()]), "rebind not applied"
        _press(hk, "kill")
        assert _wait(lambda: hit == ["kill"])
    finally:
        hk.stop()
    assert not hk._ids and hk._tid == 0
    # after stop the keys are free again: a second instance can register them
    again = Hotkeys(BIND, {}, kill=lambda: None)
    again.start()
    try:
        assert len(again._ids) == n, "keys not released by stop()"
    finally:
        again.stop()
    return "rebind + stop ok"


def main() -> int:
    if U32 is None:
        print("SKIP: Windows only")
        return 0
    fails = 0
    for fn in (test_vk_names, test_kill_releases_everything, test_rebind_and_stop):
        try:
            print(f"ok   {fn.__name__}: {fn()}")
        except Exception as ex:   # noqa: BLE001
            fails += 1
            print(f"FAIL {fn.__name__}: {type(ex).__name__}: {ex}")
    print(json.dumps({"failed": fails}))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
