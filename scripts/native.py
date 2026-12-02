import ctypes as ct
import os
import shutil
from pathlib import Path

import numpy as np

from core import BIN

P = ct.c_void_p
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("KMP_BLOCKTIME", "0")
I = ct.c_int
S = ct.c_char_p
ip = ct.POINTER(I)
fp = ct.POINTER(ct.c_float)
_dll_dir = os.add_dll_directory(str(BIN.resolve()))
_compiler_dir = os.add_dll_directory(str(Path(shutil.which("g++")).parent))
lib = ct.CDLL(str((BIN / "rq-bridge.dll").resolve()))
for func, inputs, output in [
    ("init", [S], None), ("open_model", [S, I, I, I, I, I], P), ("close_model", [P], None),
    ("vocab", [P], I), ("tokenize", [P, S, I, ip, I], I), ("piece", [P, I, P, I], I),
    ("forward", [P, ip, I, I, I], I), ("logits", [P], fp), ("hidden", [P, ip], fp)
]:
    call = getattr(lib, func)
    call.argtypes, call.restype = inputs, output
lib.init(os.fsencode(BIN))


class Model:
    def __init__(self, path, c, layer=-1, capture_only=False):
        self.p = lib.open_model(os.fsencode(path), c["threads"], c["context"], c["input_tokens"], layer, int(capture_only))
        if not self.p:
            raise OSError(f"llama.cpp could not open {path}")
        self.vocab = lib.vocab(self.p)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        lib.close_model(self.p)
        self.p = None

    def tokens(self, text):
        raw = text.encode("utf-8")
        arr = np.empty(len(raw) + 8, np.int32)
        n = lib.tokenize(self.p, raw, len(raw), arr.ctypes.data_as(ip), len(arr))
        if n < 0:
            raise ValueError(n)
        return arr[:n]

    def detokenize(self, tokens):
        buf = ct.create_string_buffer(2048)
        pieces = []
        for t in tokens:
            n = lib.piece(self.p, int(t), buf, len(buf))
            if not 0 <= n <= len(buf):
                raise ValueError(n)
            pieces.append(buf.raw[:n])
        return b"".join(pieces)

    def forward(self, ids, start=0, all_logits=True):
        arr = np.ascontiguousarray(ids, dtype=np.int32)
        status = lib.forward(self.p, arr.ctypes.data_as(ip), len(arr), start, int(all_logits))
        if status:
            raise RuntimeError(f"llama_decode error {status}")

    def logits(self, n):
        return np.ctypeslib.as_array(lib.logits(self.p), shape=(n, self.vocab))

    def hidden(self, n):
        count = I()
        ptr = lib.hidden(self.p, ct.byref(count))
        if count.value != n * 512:
            raise ValueError(f"block callback returned {count.value}, expected {n} x 512")
        return np.ctypeslib.as_array(ptr, shape=(n, 512)).copy()
