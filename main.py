"""Fastest Run-Length Encoder using chunked SWAR bitwise operations."""

import os

_CHUNK_SIZE = 32768
_REP_10_16 = (
    (b"\x80", b"10"),
    (b"\x81", b"11"),
    (b"\x82", b"12"),
    (b"\x83", b"13"),
    (b"\x84", b"14"),
    (b"\x85", b"15"),
    (b"\x86", b"16"),
)


def _find_run_len_back(data: bytes, abs_pos: int, chunk_start: int, ch: int) -> int:
    """Return length of maximal run of byte `ch` ending at `abs_pos` within [chunk_start, abs_pos]."""
    bch = bytes((ch,))
    lo = abs_pos - 63
    if lo < chunk_start:
        lo = chunk_start
    s = data[lo : abs_pos + 1]
    rem = len(s.rstrip(bch))
    if rem or lo == chunk_start:
        return len(s) - rem
    cur = lo
    while cur > chunk_start:
        nxt = cur - 4096
        if nxt < chunk_start:
            nxt = chunk_start
        blk_len = cur - nxt
        if data.startswith(bch * blk_len, nxt):
            cur = nxt
        else:
            return abs_pos - (nxt + len(data[nxt:cur].rstrip(bch))) + 1
    return abs_pos - chunk_start + 1


def encode_parts(data: bytes, n: int) -> list:
    """Encode data[:n] into a list of byte-like buffers ready for os.writev."""
    if n == 0:
        return []
    b0 = data[0]
    if n == 1:
        return [bytes((b0, 49))]
    if (
        n >= 8
        and b0 == data[1] == data[2] == data[3] == data[n - 1] == data[n >> 1]
        and data.startswith(bytes((b0,)) * n)
    ) or (n < 8 and data.startswith(bytes((b0,)) * n)):
        return [bytes((b0,)) + str(n).encode("ascii")]

    mv = memoryview(data)
    chunk_size = _CHUNK_SIZE
    use_cs = n if n <= chunk_size else chunk_size
    m01 = int.from_bytes(b"\x01" * use_cs, "little")
    m80 = m01 << 7
    m7f = m80 - m01
    m18_n1 = None

    unpack26_char = None
    unpack26_digit = None
    unpack8_char = {}
    unpack8_len = None

    out_parts = []
    append = out_parts.append
    tail_char = -1
    tail_len = 0

    pos = 0
    while pos < n:
        end = pos + chunk_size
        if end > n:
            end = n
        clen = end - pos
        cb0 = data[pos]

        # Fast path: uniform chunk (all identical bytes) checked via C memcmp (startswith)
        if (
            clen >= 16
            and cb0 == data[pos + 1] == data[pos + 2] == data[pos + 3]
            and cb0 == data[pos + 7] == data[pos + 15] == data[end - 1] == data[pos + (clen >> 1)]
            and data.startswith(bytes((cb0,)) * clen, pos)
        ) or (clen < 16 and data.startswith(bytes((cb0,)) * clen, pos)):
            if cb0 == tail_char:
                tail_len += clen
            else:
                if tail_char != -1:
                    append(bytes((tail_char,)) + str(tail_len).encode("ascii"))
                tail_char = cb0
                tail_len = clen
            pos = end
            continue

        if clen == use_cs:
            cm80, cm7f, cm01 = m80, m7f, m01
        else:
            cm01 = int.from_bytes(b"\x01" * clen, "little")
            cm80 = cm01 << 7
            cm7f = cm80 - cm01

        chunk_mv = mv[pos:end]
        x = int.from_bytes(chunk_mv, "little")
        d = x ^ (x >> 8)
        h = (d + cm7f) & cm80

        # Fast path: all runs in this chunk have length 1
        if h == cm80:
            out = bytearray(b"\x001" * clen)
            out[0::2] = chunk_mv
            if end == n and tail_char == -1:
                return [out]
            if cb0 == tail_char:
                append(bytes((tail_char,)) + str(tail_len + 1).encode("ascii"))
                s_idx = 2
            else:
                if tail_char != -1:
                    append(bytes((tail_char,)) + str(tail_len).encode("ascii"))
                s_idx = 0
            e_idx = (clen << 1) - 2
            if e_idx > s_idx:
                append(memoryview(out)[s_idx:e_idx])
            tail_char = data[end - 1]
            tail_len = 1
            pos = end
            continue

        h1 = h >> 7

        # Fast path: sparse runs (avg run length > 16) detected via O(1) hardware POPCNT
        # Skips Hillis-Steele and packing completely when a chunk has very few runs.
        r_est = h.bit_count()
        if r_est * 16 < clen:
            chars = (x & (h1 * 255)).to_bytes(clen, "little").translate(None, b"\x00")
            parts = h.to_bytes(clen, "little").split(b"\x80")
            parts.pop()
            out_list = [None] * (2 * r_est)
            out_list[0::2] = [bytes((ch,)) for ch in chars]
            out_list[1::2] = [str(len(p) + 1).encode("ascii") for p in parts]
            enc = b"".join(out_list)
            pos = end
            if pos == n and tail_char == -1:
                return [enc]
            enc_mv = memoryview(enc)
            if cb0 == tail_char:
                i = 1
                elen = len(enc)
                while i < elen and enc[i] < 97:
                    i += 1
                append(bytes((tail_char,)) + str(tail_len + int(enc[1:i])).encode("ascii"))
                enc_start = i
            else:
                if tail_char != -1:
                    append(bytes((tail_char,)) + str(tail_len).encode("ascii"))
                enc_start = 0
            j = len(enc) - 1
            while enc[j] < 97:
                j -= 1
            tail_char = enc[j]
            tail_len = int(enc[j + 1 :])
            if j > enc_start:
                append(enc_mv[enc_start:j])
            continue

        z1 = (cm80 ^ h) << 1

        # Exact check for 8-letter aligned alphabet subset (3 char bits + 5 length bits)
        is8 = False
        if (
            ((cb0 ^ data[pos + 1]) | (cb0 ^ data[end - 1]) | (cb0 ^ data[pos + (clen >> 1)])) & 0x18
        ) == 0:
            if clen == use_cs:
                if m18_n1 is None:
                    m18_n1 = (m01 >> 8) * 0x18
                cm18 = m18_n1
            else:
                cm18 = (cm01 >> 8) * 0x18
            is8 = not (d & cm18)

        if is8:
            # Hillis-Steele parallel prefix run-length counter up to 16 (with exact-10 shortcut)
            a = z1 & (z1 << 8)
            cnt = z1 + a
            max_len = 2
            if a:
                cnt += (cnt << 16) & (a * 3)
                a &= a << 16
                max_len = 4
                if a:
                    cnt += (cnt << 32) & (a * 7)
                    a &= a << 32
                    max_len = 8
                    if a:
                        a9 = a & (a << 8)
                        if a9:
                            a10 = a9 & (a9 << 8)
                            if not a10:
                                cnt += a9
                                max_len = 10
                            else:
                                cnt += (cnt << 64) & (a * 15)
                                max_len = 16

            packed_int = ((x & (h1 * 7)) << 5) | ((cnt & (h1 * 31)) + h1)
            raw = packed_int.to_bytes(clen, "little")
            packed = raw.translate(None, b"\x00")
            r = len(packed)

            base = cb0 & 0x78
            u8c = unpack8_char.get(base)
            if u8c is None:
                u8c = b"".join(bytes((base | c,)) * 32 for c in range(8))
                unpack8_char[base] = u8c
            if unpack8_len is None:
                unpack8_len = (b"\x00123456789" + bytes(range(128, 150))) * 8

            out = bytearray(2 * r)
            out[0::2] = packed.translate(u8c)
            out[1::2] = packed.translate(unpack8_len)

            if max_len == 10:
                enc = out.replace(b"\x80", b"10")
            elif max_len > 10:
                enc = out
                for code, rep in _REP_10_16:
                    if code in enc:
                        enc = enc.replace(code, rep)
                if b"\x87" in enc:
                    raw_m = raw.translate(unpack8_len)
                    long_lens = []
                    p = raw_m.find(135)
                    while p != -1:
                        rlen = _find_run_len_back(data, pos + p, pos, data[pos + p])
                        long_lens.append(str(rlen).encode("ascii"))
                        p = raw_m.find(135, p + 1)
                    parts = enc.split(b"\x87")
                    merged = [None] * (len(parts) + len(long_lens))
                    merged[0::2] = parts
                    merged[1::2] = long_lens
                    enc = b"".join(merged)
            else:
                enc = out
        else:
            # General 26-letter SWAR path: pack (char_1..26 * 9 + cnt_0..8) in 9..242, 255 = long
            a = z1 & (z1 << 8)
            cnt = z1 + a
            long_end = 0
            if a:
                cnt += (cnt << 16) & (a * 3)
                a &= a << 16
                if a:
                    ge5 = a & h1
                    if ge5.bit_count() <= 16:
                        long_end = ge5
                    else:
                        cnt += (cnt << 32) & (a * 7)
                        a &= a << 32
                        if a:
                            ge9 = a & h1
                            if ge9.bit_count() <= 16:
                                long_end = ge9
                            else:
                                a9 = a & (a << 8)
                                if a9:
                                    long_end = a9 & h1

            mask_1f = h1 * 31
            c = x & mask_1f
            packed_int = c * 9 + (cnt & mask_1f)

            if unpack26_char is None:
                unpack26_char = (
                    b"\x00" * 9
                    + b"".join(bytes((97 + i,)) * 9 for i in range(26))
                    + b"\x00" * 12
                    + b"\xff"
                )
                unpack26_digit = b"\x00" * 9 + b"123456789" * 26 + b"\x00" * 12 + b"\xff"

            if not long_end:
                packed = packed_int.to_bytes(clen, "little").translate(None, b"\x00")
                out = bytearray(2 * len(packed))
                out[0::2] = packed.translate(unpack26_char)
                out[1::2] = packed.translate(unpack26_digit)
                enc = out
            else:
                raw = (packed_int | (long_end * 255)).to_bytes(clen, "little")
                packed = raw.translate(None, b"\x00")
                r = len(packed)
                out = bytearray(2 * r)
                out[0::2] = packed.translate(unpack26_char)
                out[1::2] = packed.translate(unpack26_digit)

                # Stream long-run replacements directly into out_parts without split/join
                raw_find = raw.find
                out_find = out.find
                mv_out = memoryview(out)
                olen = len(out)
                rp = raw_find(255)
                op = out_find(b"\xff\xff")

                if op == 0:
                    lead_len = _find_run_len_back(data, pos + rp, pos, cb0)
                    s_idx = 2
                    rp = raw_find(255, rp + 1)
                    op = out_find(b"\xff\xff", 2)
                else:
                    lead_len = out[1] - 48
                    s_idx = 2

                if cb0 == tail_char:
                    append(bytes((tail_char,)) + str(tail_len + lead_len).encode("ascii"))
                else:
                    if tail_char != -1:
                        append(bytes((tail_char,)) + str(tail_len).encode("ascii"))
                    append(bytes((cb0,)) + str(lead_len).encode("ascii"))

                last_start = olen - 2
                prev_o = s_idx
                while op != -1 and op < last_start:
                    if op > prev_o:
                        append(mv_out[prev_o:op])
                    ch = data[pos + rp]
                    rlen = _find_run_len_back(data, pos + rp, pos, ch)
                    append(bytes((ch,)) + str(rlen).encode("ascii"))
                    prev_o = op + 2
                    rp = raw_find(255, rp + 1)
                    op = out_find(b"\xff\xff", prev_o)

                if last_start > prev_o:
                    append(mv_out[prev_o:last_start])

                if op == last_start:
                    tail_char = data[pos + rp]
                    tail_len = _find_run_len_back(data, pos + rp, pos, tail_char)
                else:
                    tail_char = out[last_start]
                    tail_len = out[last_start + 1] - 48

                pos = end
                continue

        pos = end

        # Single-chunk fast exit: skip boundary parsing when entire input fit in one chunk
        if pos == n and tail_char == -1:
            return [enc]

        # Merge leading run with previous chunk's tail and peel trailing run
        enc_mv = memoryview(enc)
        if cb0 == tail_char:
            i = 1
            elen = len(enc)
            while i < elen and enc[i] < 97:
                i += 1
            append(bytes((tail_char,)) + str(tail_len + int(enc[1:i])).encode("ascii"))
            enc_start = i
        else:
            if tail_char != -1:
                append(bytes((tail_char,)) + str(tail_len).encode("ascii"))
            enc_start = 0

        j = len(enc) - 1
        while enc[j] < 97:
            j -= 1
        tail_char = enc[j]
        tail_len = int(enc[j + 1 :])
        if j > enc_start:
            append(enc_mv[enc_start:j])

    if tail_char != -1:
        append(bytes((tail_char,)) + str(tail_len).encode("ascii"))
    return out_parts


def _write_parts(out_dir: str, out_path: str, parts: list) -> None:
    parts.append(b"\n")
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    try:
        fd = os.open(out_path, flags, 0o666)
    except FileNotFoundError:
        os.makedirs(out_dir, exist_ok=True)
        fd = os.open(out_path, flags, 0o666)
    try:
        idx = 0
        total = len(parts)
        while idx < total:
            batch = parts[idx : idx + 1024]
            idx += len(batch)
            bi = 0
            nb = len(batch)
            while bi < nb:
                written = os.writev(fd, batch[bi:])
                while bi < nb and written >= len(batch[bi]):
                    written -= len(batch[bi])
                    bi += 1
                if bi < nb and written > 0:
                    batch[bi] = memoryview(batch[bi])[written:]
    finally:
        os.close(fd)


def main() -> None:
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")

    entries = os.listdir(in_dir)
    in_name = next((e for e in entries if e.endswith(".in")), entries[0])
    in_path = f"{in_dir}/{in_name}"
    stem = in_name[:-3] if in_name.endswith(".in") else in_name
    out_path = f"{out_dir}/{stem}.out"

    fd = os.open(in_path, os.O_RDONLY)
    try:
        size = os.fstat(fd).st_size
        if size > 0:
            data = os.read(fd, size)
            if len(data) < size:
                chunks = [data]
                rem = size - len(data)
                while rem > 0:
                    blk = os.read(fd, rem)
                    if not blk:
                        break
                    chunks.append(blk)
                    rem -= len(blk)
                data = b"".join(chunks)
        else:
            chunks = []
            while True:
                blk = os.read(fd, 65536)
                if not blk:
                    break
                chunks.append(blk)
            data = b"".join(chunks)
    finally:
        os.close(fd)

    n = len(data)
    while n and (data[n - 1] == 10 or data[n - 1] == 13):
        n -= 1

    parts = encode_parts(data, n)
    _write_parts(out_dir, out_path, parts)


if __name__ == "__main__":
    main()
