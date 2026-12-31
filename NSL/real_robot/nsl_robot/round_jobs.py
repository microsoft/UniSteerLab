"""One writer per learner. Only committed weights are visible to collectors."""

import os
from threading import Lock, Thread


class BusyError(ValueError):
    pass


class TrainingJobs:
    def __init__(self, train):
        self.train = train
        self.lock = Lock()
        self.active = None
        self.failed = {}
        self.published = train.actor()

    def start(self, stream, revision):
        rid, digest = self.train.identify(stream)
        with self.lock:
            if self.active and self.active[0] != rid:
                raise BusyError("Train is busy with another round")
            previous = self.active[1] if self.active else self.train.state["rounds"].get(rid)
            if previous is not None:
                if previous != digest:
                    raise ValueError("Round ID was reused with different data")
                return rid
            if revision != self.train.state["revision"]:
                raise ValueError("Stale actor revision")
            # The request handler closes its copy when it returns HTTP 202.
            owned = os.fdopen(os.dup(stream.fileno()), "rb")
            self.active = (rid, digest)
            self.failed.pop(rid, None)
            Thread(target=self._run, args=(owned, rid, digest)).start()
        return rid

    def _run(self, stream, rid, digest):
        try:
            with stream:
                actor = self.train.apply(stream, rid, digest)
        except Exception as error:
            with self.lock:
                self.failed[rid] = str(error)
                self.active = None
        else:
            with self.lock:
                self.published = actor
                self.active = None

    def status(self, rid):
        with self.lock:
            if self.active and self.active[0] == rid:
                return {"status": "training", "request_id": rid}
            if rid in self.failed:
                return {"status": "failed", "request_id": rid, "error": self.failed[rid]}
            if rid in self.train.state["rounds"]:
                return {
                    "status": "completed",
                    "request_id": rid,
                    "revision": self.train.state["revision"],
                }
            return {"status": "unknown", "request_id": rid}

    def summary(self):
        with self.lock:
            return {
                "busy": self.active is not None,
                "request_id": self.active[0] if self.active else None,
            }
