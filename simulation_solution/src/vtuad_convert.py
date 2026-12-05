"""Convert vessel-passage WAV clips into minute-level 25-band power (numpy only, no scipy).

Reproduces the starter notebook's minute_band_power(): non-overlapping 2 s segments, mean removed,
periodic Hann window, one-sided PSD (density), integrated over each deci-decade band, averaged over
30 segments per complete minute. Unsupported bands are NaN.

usage: python vtuad_convert.py OUT.npz SRC [SRC ...]   (SRC = .zip file, directory or .wav)
Output npz: refs (object array of (minutes, 25) float64 band power), names, sr, n_min.
"""
import io, os, struct, sys, zipfile
import numpy as np

CENTRES = 10.0 ** (1.5 + 0.1 * np.arange(25))


def read_wav(buf):
    """Minimal RIFF/WAVE reader for PCM 16/24/32-bit and IEEE float 32/64. Returns (samples float64 1-D, sr)."""
    if buf[:4] != b'RIFF' or buf[8:12] != b'WAVE':
        raise ValueError('not a WAV')
    pos, fmt, data = 12, None, None
    while pos + 8 <= len(buf):
        cid, size = buf[pos:pos + 4], struct.unpack('<I', buf[pos + 4:pos + 8])[0]
        body = buf[pos + 8:pos + 8 + size]
        if cid == b'fmt ':
            tag, ch, sr, _, _, bits = struct.unpack('<HHIIHH', body[:16])
            if tag == 0xFFFE and len(body) >= 26:
                tag = struct.unpack('<H', body[24:26])[0]
            fmt = (tag, ch, sr, bits)
        elif cid == b'data':
            data = body
        pos += 8 + size + (size & 1)
    tag, ch, sr, bits = fmt
    if tag == 3:
        x = np.frombuffer(data, '<f4' if bits == 32 else '<f8').astype(np.float64)
    elif bits == 16:
        x = np.frombuffer(data, '<i2').astype(np.float64) / 32768.0
    elif bits == 24:
        b = np.frombuffer(data[: len(data) // 3 * 3], np.uint8).reshape(-1, 3)
        v = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
        v = np.where(v >= 1 << 23, v - (1 << 24), v)
        x = v.astype(np.float64) / (1 << 23)
    elif bits == 32:
        x = np.frombuffer(data, '<i4').astype(np.float64) / 2147483648.0
    else:
        raise ValueError(f'unsupported WAV format {fmt}')
    if ch > 1:
        x = x[: len(x) // ch * ch].reshape(-1, ch)[:, 0]
    return x, sr


def minute_band_power(samples, fs):
    seg = int(2 * fs)
    minutes = samples.size // (30 * seg)
    if minutes == 0:
        return np.zeros((0, 25))
    out = np.full((minutes, 25), np.nan)
    n = np.arange(seg)
    win = 0.5 - 0.5 * np.cos(2 * np.pi * n / seg)  # periodic Hann (scipy default)
    scale = 1.0 / (fs * (win**2).sum())
    freq = np.fft.rfftfreq(seg, 1 / fs)
    df = freq[1] - freq[0]
    bands = []
    for c in CENTRES:
        lo, hi = c / 10**0.05, c * 10**0.05
        bins = (freq >= lo) & (freq < hi)
        bands.append(bins if (hi <= fs / 2 and bins.any()) else None)
    for m in range(minutes):
        s = samples[m * 30 * seg:(m + 1) * 30 * seg].reshape(30, seg)
        s = s - s.mean(1, keepdims=True)
        P = np.abs(np.fft.rfft(s * win, axis=1)) ** 2 * scale
        P[:, 1:] *= 2
        if seg % 2 == 0:
            P[:, -1] /= 2
        for b, bins in enumerate(bands):
            if bins is not None:
                out[m, b] = (P[:, bins].sum(1) * df).mean()
    return out


class MultiPartFile(io.RawIOBase):
    """Read several split-archive parts (name.zip.part01, part02, ...) as one seekable file, without copying."""
    def __init__(self, paths):
        self.paths = sorted(paths); self.sizes = [os.path.getsize(p) for p in self.paths]
        self.starts = np.concatenate([[0], np.cumsum(self.sizes)]); self.total = int(self.starts[-1]); self.pos = 0
        self.fhs = [open(p, 'rb') for p in self.paths]
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.total + off
        return self.pos
    def readinto(self, b):
        n, got = len(b), 0
        while got < n and self.pos < self.total:
            i = int(np.searchsorted(self.starts, self.pos, side='right') - 1)
            fh = self.fhs[i]; fh.seek(self.pos - int(self.starts[i]))
            chunk = fh.read(min(n - got, int(self.starts[i + 1]) - self.pos))
            b[got:got + len(chunk)] = chunk; got += len(chunk); self.pos += len(chunk)
        return got


def iter_sources(paths):
    parts = [p for p in paths if '.zip.part' in p]
    paths = [p for p in paths if '.zip.part' not in p]
    if parts:
        with zipfile.ZipFile(io.BufferedReader(MultiPartFile(parts), 1 << 20)) as z:
            for info in z.infolist():
                if info.filename.lower().endswith('.wav'):
                    yield info.filename, z.read(info)
    for p in paths:
        if p.endswith('.zip'):
            with zipfile.ZipFile(p) as z:
                for info in z.infolist():
                    if info.filename.lower().endswith('.wav'):
                        yield info.filename, z.read(info)
        elif os.path.isdir(p):
            for root, _, files in os.walk(p):
                for f in sorted(files):
                    if f.lower().endswith('.wav'):
                        with open(os.path.join(root, f), 'rb') as fh:
                            yield os.path.join(root, f), fh.read()
        else:
            with open(p, 'rb') as fh:
                yield p, fh.read()


if __name__ == '__main__':
    out, srcs = sys.argv[1], sys.argv[2:]
    done = {}
    if os.path.exists(out):  # resume
        R = np.load(out, allow_pickle=True)
        done = {n: (r, s) for n, r, s in zip(R['names'], R['refs'], R['sr'])}
    refs, names, srs = [v[0] for v in done.values()], list(done.keys()), [v[1] for v in done.values()]
    k = 0
    for name, buf in iter_sources(srcs):
        if name in done:
            continue
        try:
            x, sr = read_wav(buf)
            refs.append(minute_band_power(x, sr)); names.append(name); srs.append(sr)
        except Exception as e:
            print('skip', name, e, flush=True)
        k += 1
        if k % 20 == 0:
            np.savez(out, refs=np.array(refs + [None], dtype=object)[:-1], names=np.array(names), sr=np.array(srs))
            print(k, 'converted', flush=True)
    np.savez(out, refs=np.array(refs + [None], dtype=object)[:-1], names=np.array(names), sr=np.array(srs))
    print('done', len(refs), 'clips,', sum(len(r) for r in refs), 'minutes')
