"""Discord webhook pings. Queue + one sender thread, rate-limited, never raises.

The webhook URL is only ever read from config and never logged.
"""
from __future__ import annotations

import json
import logging
import queue
import threading
import time
import urllib.error
import urllib.request

log = logging.getLogger(__name__)

RARITY_COLORS = {"Mythical": 0xFF5FA2, "Legendary": 0xFFB347, "Common": 0x9FB3BA}
ORANGE, TEAL = 0xFF7A45, 0x1E7F8A


def valid_webhook(url: str) -> bool:
    return url.startswith(("https://discord.com/api/webhooks/",
                           "https://discordapp.com/api/webhooks/",
                           "https://ptb.discord.com/api/webhooks/",
                           "https://canary.discord.com/api/webhooks/"))


class Discord:
    def __init__(self, cfg):
        self.cfg = cfg
        self.q: queue.Queue = queue.Queue(maxsize=50)
        self._last = 0.0
        threading.Thread(target=self._worker, daemon=True, name="discord").start()

    def _url(self) -> str:
        return (self.cfg.get("discord.webhook") or "").strip()

    def send(self, title: str, desc: str = "", color: int = TEAL) -> bool:
        if not valid_webhook(self._url()):
            return False
        payload = {"username": "Deepline",
                   "embeds": [{"title": title[:250], "description": desc[:1500], "color": color}]}
        try:
            self.q.put_nowait(payload)
            return True
        except queue.Full:
            log.warning("discord queue full, dropping ping")
            return False

    def test(self) -> tuple[bool, str]:
        """Synchronous send used by the Test button."""
        url = self._url()
        if not valid_webhook(url):
            return False, "That doesn't look like a Discord webhook URL"
        ok, msg = self._post(url, {"username": "Deepline",
                                   "embeds": [{"title": "Deepline test ping",
                                               "description": "Pings work.", "color": TEAL}]})
        return ok, msg

    def _post(self, url: str, payload: dict) -> tuple[bool, str]:
        req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json",
                                              "User-Agent": "Deepline"})
        try:
            with urllib.request.urlopen(req, timeout=8) as r:
                return 200 <= r.status < 300, f"HTTP {r.status}"
        except urllib.error.HTTPError as e:
            if e.code == 429:
                try:
                    wait = float(json.loads(e.read()).get("retry_after", 2))
                except Exception:
                    wait = 2.0
                time.sleep(min(wait, 30))
                return False, "rate limited"
            return False, f"HTTP {e.code}"
        except Exception as e:
            return False, type(e).__name__

    def _worker(self) -> None:
        while True:
            payload = self.q.get()
            try:
                gap = float(self.cfg.get("discord.min_interval_s", 3.0))
                wait = self._last + gap - time.time()
                if wait > 0:
                    time.sleep(wait)
                url = self._url()
                if valid_webhook(url):
                    ok, msg = self._post(url, payload)
                    if not ok:
                        log.warning("discord ping failed: %s", msg)
                self._last = time.time()
            except Exception:
                log.exception("discord worker error (ignored)")

    # helpers ----------------------------------------------------------------
    def catch(self, c: dict, run_s: float) -> None:
        rare = c.get("rare")
        mut = c.get("mutation")
        if not ((rare and self.cfg.get("discord.rare_catch")) or
                (mut and self.cfg.get("discord.any_mutation"))):
            return
        h, m = int(run_s // 3600), int(run_s % 3600 // 60)
        w = f"{c['weight']:.1f} kg" if c.get("weight") else "? kg"
        parts = [w] + ([mut] if mut else []) + [f"{h}h {m}m in"]
        self.send(f"{c.get('rarity', 'Catch')} caught: {c.get('name', 'unknown')}",
                  " · ".join(parts), RARITY_COLORS.get(c.get("rarity", ""), TEAL))

    def stuck(self, reason: str) -> None:
        if self.cfg.get("discord.stuck"):
            self.send("Deepline stopped", reason, ORANGE)
