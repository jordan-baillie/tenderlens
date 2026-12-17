from tenderlens.ingest.throttle import Throttle


class FakeClock:
    def __init__(self) -> None:
        self.t = 100.0
        self.sleeps: list[float] = []

    def now(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.sleeps.append(s)
        self.t += s


def test_throttle_spaces_calls() -> None:
    c = FakeClock()
    th = Throttle(5.0, clock=c.now, sleep=c.sleep)
    th.wait()  # first call: no wait
    c.t += 1.0
    th.wait()  # 4 s left
    th.wait()  # full 5 s
    c.t += 10.0
    th.wait()  # already past
    assert c.sleeps == [4.0, 5.0]
