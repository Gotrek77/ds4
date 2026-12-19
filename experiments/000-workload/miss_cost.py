#!/usr/bin/env python3
"""Cost of live KV cache misses in ds4-server logs (R0.1 follow-up).

Reads ds4-server log lines on stdin, for example:
    docker logs --since 168h ds4srv-hermes 2>&1 | python3 miss_cost.py

For every request it pairs "prompt start" with "prompt done" to get the
prefilled tokens and seconds. When the request follows a
"live kv cache miss ... common=C", it also records where prefill restarted
(S, from a disk checkpoint or 0). The tokens in [S, C) were already shared
with the live session but were computed again. That is the most a finer
checkpoint grid (semantic anchors at turn or </think> boundaries) could save
on that miss. Tokens past C are new to the live session, and checkpoints
taken on the live session cannot avoid them.

Run with --selftest to check the parser on sample lines.
"""
import re
import sys

MISS_RE = re.compile(r"^(\d{4} \d\d:\d\d:\d\d) .*live kv cache miss live=(\d+) prompt=(\d+) common=(\d+).*reason=(\S+)")
START_RE = re.compile(r"chat ctx=(\d+)\.\.(\d+):(\d+) .*prompt start")
DONE_RE = re.compile(r"chat ctx=(\d+)\.\.(\d+):(\d+) .*prompt done ([\d.]+)s")


def parse(lines):
    """Return one dict per prefilled request.

    Each dict has keys time, start, end, tokens, seconds and miss. miss is None,
    or a dict with live, prompt, common and reason.
    """
    requests, miss, start = [], None, None
    for line in lines:
        m = MISS_RE.search(line)
        if m:
            miss = {"time": m[1], "live": int(m[2]), "prompt": int(m[3]),
                    "common": int(m[4]), "reason": m[5]}
            continue
        m = START_RE.search(line)
        if m:
            start = (int(m[1]), int(m[2]), int(m[3]), line[:14])
            continue
        m = DONE_RE.search(line)
        if m and start and (int(m[1]), int(m[2])) == start[:2]:
            requests.append({"time": start[3], "start": start[0], "end": start[1],
                             "tokens": start[2], "seconds": float(m[4]), "miss": miss})
            miss, start = None, None
    return requests


def wasted_tokens(req):
    """Tokens shared with the live session but prefilled again."""
    miss = req["miss"]
    if not miss:
        return 0
    return max(min(miss["common"], req["end"]) - req["start"], 0)


def report(requests, out=sys.stdout):
    """Print one row per miss and the totals."""
    total_s = sum(r["seconds"] for r in requests)
    misses = [r for r in requests if r["miss"]]
    print(f"requests={len(requests)} prefill_s={total_s:.1f} misses={len(misses)}", file=out)
    print("time           reason          live  prompt  common restore prefill  sec  wasted  wasted_s", file=out)
    waste_s = 0.0
    for r in misses:
        w = wasted_tokens(r)
        ws = r["seconds"] * w / r["tokens"] if r["tokens"] else 0.0
        waste_s += ws
        m = r["miss"]
        print(f"{m['time']:14} {m['reason']:14} {m['live']:6} {m['prompt']:7} {m['common']:7} "
              f"{r['start']:7} {r['tokens']:7} {r['seconds']:5.1f} {w:7} {ws:8.1f}", file=out)
    miss_s = sum(r["seconds"] for r in misses)
    print(f"miss_prefill_s={miss_s:.1f} wasted_s={waste_s:.1f} "
          f"(upper bound saved by finer checkpoints)", file=out)


def selftest():
    """Check the parser on log lines copied from gx10 (2026-12-17)."""
    sample = """\
1217 17:27:18 ds4-server: live kv cache miss live=12064 prompt=10111 common=10066 vision=match reason=token-mismatch
1217 17:27:18 ds4-server: kv cache hit text tokens=8192 text=34327 quant=4 key=token-text load=28.9 ms file=x.kv
1217 17:27:18 ds4-server: chat ctx=8192..10111:1919 TOOLS prompt start
1217 17:27:19 ds4-server: chat ctx=8192..10111:1919 TOOLS prompt done 0.994s
1217 17:27:21 ds4-server: chat ctx=10197..13204:3007 TOOLS prompt start
1217 17:27:23 ds4-server: chat ctx=10197..13204:3007 TOOLS prompt done 1.623s
1218 09:34:31 ds4-server: live kv cache miss live=22657 prompt=41269 common=63 vision=match reason=token-mismatch
1218 09:34:31 ds4-server: chat ctx=0..41269:41269 TOOLS prompt start
1218 09:34:52 ds4-server: chat ctx=0..41269:41269 TOOLS prompt done 20.869s
""".splitlines()
    reqs = parse(sample)
    assert len(reqs) == 3, reqs
    assert reqs[1]["miss"] is None
    assert wasted_tokens(reqs[0]) == 10066 - 8192
    assert wasted_tokens(reqs[1]) == 0
    assert wasted_tokens(reqs[2]) == 63
    print("selftest ok")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        report(parse(sys.stdin))
