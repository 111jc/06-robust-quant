"""Index native GGUF artifacts, assemble isolation probes and check physical layouts."""
import io
import math
import mmap
import re
import struct
from dataclasses import dataclass
from pathlib import Path

from core import BIN, BITS, MODELS, run_logged

MATRIX = re.compile(r"^blk\.(\d+)\.(attn_qkv|attn_output|ffn_up|ffn_down)\.weight$")
TYPES = {0:"F32", 1:"F16", 2:"Q4_0", 3:"Q4_1", 6:"Q5_0", 7:"Q5_1", 8:"Q8_0",
         10:"Q2_K", 11:"Q3_K", 12:"Q4_K", 13:"Q5_K", 14:"Q6_K", 16:"IQ2_XXS",
         17:"IQ2_XS",18:"IQ3_XXS",19:"IQ1_S",20:"IQ4_NL",21:"IQ3_S",22:"IQ2_S",23:"IQ4_XS",
         29:"IQ1_M",30:"BF16",34:"TQ1_0",35:"TQ2_0",39:"MXFP4",40:"NVFP4",41:"Q1_0"}
SIZES = {0:(1,4), 1:(1,2), 11:(256,110), 12:(256,144), 14:(256,210)}
BASE = MODELS / "f16.gguf"
PRESET = MODELS / "preset.gguf"


@dataclass
class Tensor:
    name: str
    dims: tuple
    kind: int
    patch: int
    offset: int
    span: int = 0


class Index:
    def __init__(self, path):
        self.path = Path(path)
        self.size = self.path.stat().st_size
        with self.path.open("rb") as f:
            def num(fmt):
                return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]
            def string():
                return f.read(num("Q")).decode("utf-8")
            def metadata(t):
                fmt = {0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}
                if t in fmt:
                    return num(fmt[t])
                if t == 8:
                    return string()
                if t == 9:
                    element, count = num("I"), num("Q")
                    if element in fmt:
                        f.seek(count * struct.calcsize("<" + fmt[element]), io.SEEK_CUR)
                    else:
                        for _ in range(count):
                            metadata(element)
                    return None
                raise ValueError(f"unknown GGUF metadata type {t}")
            if f.read(4) != b"GGUF" or num("I") != 3:
                raise ValueError("expected little-endian GGUF v3")
            ntensors, nmeta = num("Q"), num("Q")
            self.alignment = 32
            for _ in range(nmeta):
                name = string()
                value = metadata(num("I"))
                if name == "general.alignment":
                    self.alignment = value
            self.metadata_end = f.tell()
            tensors = []
            for _ in range(ntensors):
                name = string()
                dims = tuple(num("Q") for _ in range(num("I")))
                patch = f.tell()
                tensors.append(Tensor(name, dims, num("I"), patch, num("Q")))
            self.directory_end = f.tell()
            self.data = math.ceil(self.directory_end / self.alignment) * self.alignment
            f.seek(0)
            self.header = f.read(self.data)
        self.order = sorted(tensors, key=lambda t: t.offset)
        assert self.order[0].offset == 0
        for i, t in enumerate(self.order):
            nxt = self.order[i+1].offset if i+1 < len(tensors) else self.size - self.data
            t.span = nxt - t.offset
            if t.kind in SIZES:
                block, size = SIZES[t.kind]
                raw = math.prod(t.dims) // block * size
                assert raw <= t.span < raw + self.alignment
        self.by_name = {t.name:t for t in self.order}


def bank_exports():
    if not PRESET.exists():
        quantize(PRESET, [], "preset")
    for b in BITS:
        path = MODELS / f"u{b}.gguf"
        if not path.exists():
            pattern = rf"^blk\.[0-9]+\.(attn_qkv|attn_output|ffn_up|ffn_down)\.weight$=q{b}_K"
            quantize(path, ["--tensor-type", pattern], f"u{b}")


def quantize(path, options, log_name):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial.gguf")
    run_logged([BIN / "llama-quantize.exe", *options, BASE, tmp, "Q4_K_M", "4"],
               Path("logs") / f"quant-{log_name}.log")
    tmp.replace(path)


class Banks:
    def __init__(self):
        bank_exports()
        self.index = {"f":Index(BASE), "p":Index(PRESET), **{b:Index(MODELS / f"u{b}.gguf") for b in BITS}}
        self.mem = {}
        for key, obj in self.index.items():
            with obj.path.open("rb") as f:
                self.mem[key] = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        self.tpl = self.index["p"]
        self.cost = [{b:0 for b in BITS} for _ in range(6)]
        self.fixed = self.tpl.data
        for t in self.tpl.order:
            match = MATRIX.fullmatch(t.name)
            if not match:
                assert len(t.dims) == 1 or t.name in {"token_embd.weight","output.weight"}
                self.fixed += t.span
                continue
            layer = int(match[1])
            for b in BITS:
                q = self.index[b].by_name[t.name]
                assert TYPES[q.kind] == f"Q{b}_K" and q.dims == t.dims
                self.cost[layer][b] += q.span
        assert len([t for t in self.tpl.order if MATRIX.fullmatch(t.name)]) == 24
        for b in BITS:
            assert self.size([b] * 6) == self.index[b].size

    def size(self, plan):
        return self.fixed + sum(row[b] for row,b in zip(self.cost, plan, strict=True))

    def budgets(self):
        lo, mid, hi = (self.size([b]*6) for b in BITS)
        peak = self.tpl.size
        return {"low":(lo+mid)//2, "uniform4":mid, "primary":peak, "high":(peak+hi)//2}

    def assemble(self, path, plan, exterior, overrides=None):
        header = bytearray(self.tpl.header)
        parts, offset = [], 0
        for t in self.tpl.order:
            match = MATRIX.fullmatch(t.name)
            key = plan[int(match[1])] if match else exterior
            if overrides and t.name in overrides:
                key = overrides[t.name]
            source = self.index[key]
            tensor = source.by_name[t.name]
            assert tensor.dims == t.dims and offset % self.tpl.alignment == 0
            struct.pack_into("<IQ", header, t.patch, tensor.kind, offset)
            begin = source.data + tensor.offset
            parts.append((key, begin, begin + tensor.span))
            offset += tensor.span
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as out:
            out.write(header)
            for key, begin, end in parts:
                out.write(memoryview(self.mem[key])[begin:end])
        assert path.stat().st_size == len(header) + offset

    def native_plan(self, plan, out, label):
        opts = []
        for i,b in enumerate(plan):
            opts += ["--tensor-type", rf"^blk\.{i}\.(attn_qkv|attn_output|ffn_up|ffn_down)\.weight$=q{b}_K"]
        quantize(out, opts, label)
        assert out.stat().st_size == self.size(plan)
        obj = Index(out)
        for t in obj.order:
            m = MATRIX.fullmatch(t.name)
            expect = self.index[plan[int(m[1])]].by_name[t.name] if m else self.tpl.by_name[t.name]
            assert t.kind == expect.kind and t.span == expect.span, t.name

    def close(self):
        for m in self.mem.values():
            m.close()


def tensor_report(path):
    obj = Index(path)
    return [dict(tensor=t.name, dims="x".join(map(str,t.dims)), type=TYPES.get(t.kind,f"ggml_{t.kind}"),
                 offset=obj.data+t.offset, aligned_bytes=t.span) for t in obj.order]
