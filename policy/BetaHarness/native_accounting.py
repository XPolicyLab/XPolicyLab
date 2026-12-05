"""Host-only accounting of official exclusions; never produces policy scores."""
import math
import re


class NativeSummary:
    def __init__(self):
        self.counts = None
        self.unstable_rounds = set()
        self.exhausted = False

    async def forward(self, stream, sink):
        # A native progress line may be longer than asyncio's readline limit.
        # Split both separators on bytes before decoding, including partial reads.
        tail = b""
        while chunk := await stream.read(65536):
            sink.write(chunk)
            sink.flush()
            lines = (tail + chunk).replace(b"\r", b"\n").split(b"\n")
            tail = lines.pop()
            for line in lines:
                self.observe(line.decode("utf-8", errors="replace"))
        self.observe(tail.decode("utf-8", errors="replace"))

    def observe(self, text):
        # Each completed, non-batched official round prints one cumulative summary.
        for line in text.splitlines():
            line = re.sub(r"\x1b\[[0-9;]*m", "", line).strip()
            match = re.fullmatch(r"Success nums: (\d+), Fail nums: (\d+), Unstable nums: (\d+)", line)
            if match:
                counts = tuple(map(int, match.groups()))
                previous = self.counts or (0, 0, 0)
                if sum(counts) != sum(previous) + 1 or any(a < b for a, b in zip(counts, previous)):
                    raise ValueError("official round has missing or inconsistent counters")
                if counts[2] > previous[2]:
                    self.unstable_rounds.add(sum(counts))
                self.counts = counts
            if line == "No more seeds to run, exiting.":
                self.exhausted = True

    def validate(self, result, *, retired_rounds, target):
        if self.counts is None:
            raise ValueError("missing official terminal counters")
        success, failure, unstable = self.counts
        scored = success + failure
        # The official outcome is emitted after run_eval returns, possibly after pair_close.
        retired = len(retired_rounds)
        excluded = len(retired_rounds & self.unstable_rounds)
        if max(retired_rounds, default=0) > scored + unstable or scored != retired - excluded:
            raise ValueError("official counters disagree with retired episodes")
        if scored != target and not (scored < target and self.exhausted and scored + unstable >= target):
            raise ValueError("official evaluation stopped before completing the requested sample")
        if result is None:
            if scored or retired:
                raise ValueError("missing official score file")
        else:
            if not isinstance(result, dict):
                raise ValueError("invalid official score file")
            count = result.get("eval_time")
            rows = result.get("details")
            if type(count) is not int or count != scored or not isinstance(rows, dict) or len(rows) != scored:
                raise ValueError("official score file disagrees with terminal counters")
            flags = [row.get("success") for row in rows.values() if isinstance(row, dict)]
            if len(flags) != scored or any(type(flag) is not bool for flag in flags) or sum(flags) != success:
                raise ValueError("official score details disagree with terminal counters")
            scores = [row.get("score") for row in rows.values()]
            if any(type(score) not in (int, float) or not math.isfinite(score) for score in scores):
                raise ValueError("missing or invalid official layout score")
            layouts = [row.get("layout_id") for row in rows.values()]
            if any(type(n) is not int or n < 0 for n in layouts) or len(set(layouts)) != scored:
                raise ValueError("missing or duplicate official layout ID")
        return {"scored": scored, "unstable": unstable, "retired": retired, "excluded_retired": excluded,
                "excluded_before_open": unstable - excluded}


def check_open(packet, previous):
    scored, issued, unstable = (packet.get(k) for k in ("scored", "issued", "unstable"))
    if (any(type(n) is not int or n < 0 for n in (scored, issued, unstable))
            or issued != scored + unstable + 1):
        raise ValueError("official issued count disagrees with settled outcomes")
    # Only the previous leased round could have scored since the last open.
    # Additional advances of the official selector must all be pre-open exclusions.
    if previous is None:
        valid = scored == 0
    else:
        last_issued, last_scored = previous
        valid = issued > last_issued and scored in (last_scored, last_scored + 1)
    if not valid:
        raise ValueError("official episode boundary did not advance exactly once")
    return issued, scored
