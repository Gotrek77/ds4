"""Compare a Qwen4 v3 checkpoint (full ik rows) with a v4 one (open-block ik rows only).
Everything else must match byte for byte; v3 ik sections are skipped down to their tail."""
import struct, sys

def load(path):
    b = open(path, "rb").read()
    tb = struct.unpack_from("<I", b, 48)[0]
    pbytes = struct.unpack_from("<Q", b, 40)[0]
    p0 = 52 + tb
    return b, b[52:p0], b[p0:p0 + pbytes], b[p0 + pbytes:]

b3, t3, p3, tr3 = load(sys.argv[1])
b4, t4, p4, tr4 = load(sys.argv[2])
h3, h4 = struct.unpack_from("<13I", p3), struct.unpack_from("<13I", p4)
assert t3 == t4, "text differs"
assert tr3 == tr4, "trailer differs"
assert h3[:12] == h4[:12], (h3, h4)
assert (h3[12], h4[12]) == (0x51573803, 0x51573804), (hex(h3[12]), hex(h4[12]))
rows, rb = h3[7], h3[10] * 4
mtp_rows = struct.unpack_from("<I", p3, 52 + rows * 4 + h3[11] * 4)[0]
print(f"rows={rows} (%4={rows % 4}) mtp_rows={mtp_rows} (%4={mtp_rows % 4}) ik_row_bytes={rb}")
skips = {n - n % 4: n % 4 for n in (rows, mtp_rows)}   # v3 head rows to skip -> tail rows kept
i = j = 52
PROBE = 1 << 16
sections = 0
while i < len(p3) or j < len(p4):
    # bulk compare in chunks for speed
    lo = 0
    step = 1 << 20
    while i + lo < len(p3) and j + lo < len(p4):
        n = min(step, len(p3) - i - lo, len(p4) - j - lo)
        if p3[i + lo:i + lo + n] == p4[j + lo:j + lo + n]:
            lo += n
        elif step > 1:
            step //= 2
        else:
            break
    i += lo; j += lo
    if i == len(p3) and j == len(p4): break
    # mismatch: an ik section starts at or slightly before here (row-aligned in v3)
    found = False
    for d in range(0, rb + 1):
        for head in skips:
            a, c = i - d + head * rb, j - d
            n = min(PROBE, len(p3) - a, len(p4) - c) if a <= len(p3) else -1
            if n > 0 and p3[a:a + n] == p4[c:c + n] and (n == PROBE or len(p3) - a == len(p4) - c):
                i, j, found = a, c, True
                sections += 1
                break
        if found: break
    if not found:
        sys.exit(f"MISMATCH at v3 {i} / v4 {j}: not an ik section")
print(f"identical outside ik; v3 ik head sections skipped={sections}")
