import time
import logging



logger = logging.getLogger(__name__)


class Telemetry:

    def __init__(self):
        self._timers = {}
        self._durations = {}

    def start_timer(self, name: str):
        self._timers[name] = time.time()

    def stop_timer(self, name: str):
        if name not in self._timers:
            return

        duration = time.time() - self._timers[name]
        self._durations[name] = duration
        logger.info(f"{name} latency: {duration:.4f}s")

    def get(self, name: str):
        return self._durations.get(name, 0.0)