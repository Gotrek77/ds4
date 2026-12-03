#!/usr/bin/env python3
"""Convert a DeepSeek V4.1 recurrent-depth loop adapter to ds4's loop file.

The adapters are published by the "Looped DeepSeek V4.1 Flash" project
(jasontitus/dsv41-loop-eval, Hugging Face sliderforthewin/Looped-DeepSeek-V4.1-Flash)
in two layouts, both read here the way the vLLM `dsv41_loop` plugin reads
them (math_ops.py):

  * a sushi export directory: loop.json, entry.safetensors, and core/ and
    coda/ PEFT-style adapters (adapter_config.json + adapter.safetensors);
  * a trainer checkpoint: loop_config.json + loop.safetensors (optionally in
    a loop/ subdirectory).

The output is the little-endian format documented in ds4_loop.c.  LoRA
matrices are stored as A [in][rank] and B [rank][out] with the LoRA scale
folded into B.  Only the Python standard library is needed.

    python3 gguf-tools/loop_adapter.py ADAPTER_DIR out.ds4loop
    python3 gguf-tools/loop_adapter.py --self-test
"""

import argparse
import array
import json
import os
import struct
import sys
import tempfile

MAGIC = b"DS4LOOP1"
SITES = ["wq_a", "wkv", "wq_b", "wo_a", "wo_b", "w1", "w3", "w2"]

# Module paths per site, as the plugin searches them in sushi exports.
SUSHI_PATTERNS = {
    "wq_a": ("attn.linears.wq_a", "attn.wq_a", "self_attn.wq_a"),
    "wq_b": ("attn.linears.wq_b", "attn.wq_b", "self_attn.wq_b"),
    "wkv": ("attn.linears.wkv", "attn.wkv", "self_attn.wkv"),
    "wo_b": ("attn.linears.wo_b", "attn.wo_b", "self_attn.wo_b"),
    "w1": ("ffn.shared_experts.w1", "mlp.shared_experts.gate_proj", "ffn.shexp_w1"),
    "w3": ("ffn.shared_experts.w3", "mlp.shared_experts.up_proj", "ffn.shexp_w3"),
    "w2": ("ffn.shared_experts.w2", "mlp.shared_experts.down_proj", "ffn.shexp_w2"),
}
TRAINER_SUBS = {
    "wq_a": "attn.linears.wq_a", "wq_b": "attn.linears.wq_b", "wkv": "attn.linears.wkv",
    "wo_b": "attn.linears.wo_b", "w1": "ffn.shared_experts.w1",
    "w3": "ffn.shared_experts.w3", "w2": "ffn.shared_experts.w2",
}
TARGET_TO_SITE = {
    "wq_a": "wq_a", "wq_b": "wq_b", "wkv": "wkv", "wo_a": "wo_a", "wo_b": "wo_b",
    "shexp_w1": "w1", "shexp_w3": "w3", "shexp_w2": "w2", "w1": "w1", "w3": "w3", "w2": "w2",
}


class Tensor:
    """A 2-D or 1-D float32 tensor held as array('f') in row-major order."""

    def __init__(self, shape, data):
        self.shape = list(shape)
        self.data = data

    def rows_cols(self):
        if len(self.shape) == 1:
            return 1, self.shape[0]
        if len(self.shape) != 2:
            raise ValueError(f"expected a matrix, got shape {self.shape}")
        return self.shape[0], self.shape[1]

    def transposed(self):
        rows, cols = self.rows_cols()
        out = array.array("f", bytes(4 * rows * cols))
        for c in range(cols):
            out[c * rows:(c + 1) * rows] = self.data[c::cols]
        return Tensor([cols, rows], out)


def read_safetensors(path):
    with open(path, "rb") as fp:
        raw = fp.read()
    (hlen,) = struct.unpack_from("<Q", raw, 0)
    header = json.loads(raw[8:8 + hlen])
    base = 8 + hlen
    out = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        start, end = info["data_offsets"]
        blob = raw[base + start:base + end]
        dtype = info["dtype"]
        n = 1
        for d in info["shape"]:
            n *= d
        if dtype == "F32":
            data = array.array("f")
            data.frombytes(blob)
        elif dtype == "BF16":
            wide = bytearray(4 * n)
            wide[2::4] = blob[0::2]
            wide[3::4] = blob[1::2]
            data = array.array("f")
            data.frombytes(bytes(wide))
        elif dtype == "F16":
            data = array.array("f", struct.unpack(f"<{n}e", blob))
        else:
            raise ValueError(f"{path}: tensor {name} has unsupported dtype {dtype}")
        if sys.byteorder != "little":
            data.byteswap()
        if len(data) != n:
            raise ValueError(f"{path}: tensor {name} size mismatch")
        out[name] = Tensor(info["shape"], data)
    return out


def stack(tensors):
    data = array.array("f")
    for t in tensors:
        data.extend(t.data)
    return Tensor([len(tensors)] + tensors[0].shape, data)


def load_sushi_layers(adapter_dir):
    cfg = json.load(open(os.path.join(adapter_dir, "adapter_config.json")))
    tensors = read_safetensors(os.path.join(adapter_dir, "adapter.safetensors"))
    groups = int(cfg.get("wo_a_groups", 8))
    expected = [TARGET_TO_SITE.get(t) for t in cfg.get("targets", ["wq_a", "wo_b"])]
    if None in expected:
        raise ValueError(f"{adapter_dir}: unsupported LoRA target in {cfg.get('targets')}")
    layers = {}
    for layer in (int(x) for x in cfg["adapter_layers"]):
        prefixes = (f"blocks.{layer}.", f"layers.{layer}.", f"model.layers.{layer}.")
        keys = {k: v for k, v in tensors.items() if k.startswith(prefixes)}
        if not keys:
            raise ValueError(f"{adapter_dir}: no LoRA tensors for layer {layer}")

        def find_pair(patterns):
            for pat in patterns:
                ka = next((k for k in keys if k.endswith(f"{pat}.lora_A.weight") or
                           k.endswith(f"{pat}.lora_a")), None)
                kb = next((k for k in keys if k.endswith(f"{pat}.lora_B.weight") or
                           k.endswith(f"{pat}.lora_b")), None)
                if ka and kb:
                    a, b = keys[ka], keys[kb]
                    if ka.endswith(".lora_A.weight"):   # PEFT: A [r, in], B [out, r]
                        a, b = a.transposed(), b.transposed()
                    return a, b
            return None

        sites = {s: find_pair(p) for s, p in SUSHI_PATTERNS.items()}
        if find_pair(("attn.linears.wo_a.g0", "attn.wo_a.g0", "attn.wo_a_0")):
            pairs = []
            for g in range(groups):
                pair = find_pair((f"attn.linears.wo_a.g{g}", f"attn.wo_a.g{g}", f"attn.wo_a_{g}"))
                if pair is None:
                    raise ValueError(f"{adapter_dir}: missing wo_a group {g} for layer {layer}")
                pairs.append(pair)
            sites["wo_a"] = (stack([p[0] for p in pairs]), stack([p[1] for p in pairs]))
        for site in expected:
            if sites.get(site) is None:
                raise ValueError(f"{adapter_dir}: expected LoRA target {site} missing for layer {layer}")
        layers[layer] = {s: v for s, v in sites.items() if v is not None}
    return layers


def load_sushi(export_dir):
    meta = json.load(open(os.path.join(export_dir, "loop.json")))
    if meta.get("control"):
        raise ValueError("control adapters (LoRA also on the first pass) are not supported")
    entries = read_safetensors(os.path.join(export_dir, "entry.safetensors"))
    passes = int(meta["passes"])
    spec = {
        "core_start": int(meta["core"][0]), "core_end": int(meta["core"][1]),
        "passes": passes, "scale": float(meta["lora_scale"]),
        "entries": [tuple(entries[f"entry.p{q}.{k}"] for k in ("gs", "gm", "a", "b"))
                    for q in range(1, passes)],
        "layers": {},
    }
    for part in ("core", "coda"):
        d = os.path.join(export_dir, part)
        if os.path.isfile(os.path.join(d, "adapter_config.json")):
            spec["layers"].update(load_sushi_layers(d))
    return spec


def load_trainer(loop_dir):
    cfg = json.load(open(os.path.join(loop_dir, "loop_config.json")))
    s = cfg["spec"]
    if s.get("lora_mode") != "stem":
        raise ValueError(f"only stem lora_mode is supported, got {s.get('lora_mode')!r}")
    tensors = read_safetensors(os.path.join(loop_dir, "loop.safetensors"))
    passes = int(s["passes"])
    tcfg = (cfg.get("training") or {}).get("cfg") or {}
    if tcfg.get("control"):
        raise ValueError("control adapters (LoRA also on the first pass) are not supported")
    spec = {
        "core_start": int(s["core_start"]), "core_end": int(s["core_end"]),
        "passes": passes, "scale": float(tcfg.get("scale", 2.0)),
        "entries": [tuple(tensors[f"loop.entry.p{q}.{k}"] for k in ("gs", "gm", "a", "b"))
                    for q in range(1, passes)],
        "layers": {},
    }
    for part in ("core", "coda"):
        ids = sorted({int(k.split(".")[3]) for k in tensors
                      if k.startswith(f"loop.{part}.blocks.")})
        for layer in ids:
            pfx = f"loop.{part}.blocks.{layer}."
            sites = {}
            for site, sub in TRAINER_SUBS.items():
                ka, kb = f"{pfx}{sub}.lora_a", f"{pfx}{sub}.lora_b"
                if ka in tensors and kb in tensors:
                    sites[site] = (tensors[ka], tensors[kb])
            if f"{pfx}attn.linears.wo_a.g0.lora_a" in tensors:
                g = 0
                pairs = []
                while f"{pfx}attn.linears.wo_a.g{g}.lora_a" in tensors:
                    pairs.append((tensors[f"{pfx}attn.linears.wo_a.g{g}.lora_a"],
                                  tensors[f"{pfx}attn.linears.wo_a.g{g}.lora_b"]))
                    g += 1
                sites["wo_a"] = (stack([p[0] for p in pairs]), stack([p[1] for p in pairs]))
            spec["layers"][layer] = sites
    return spec


def load_adapter(path):
    if os.path.isfile(os.path.join(path, "loop_config.json")):
        return load_trainer(path)
    if os.path.isfile(os.path.join(path, "loop", "loop_config.json")):
        return load_trainer(os.path.join(path, "loop"))
    if os.path.isfile(os.path.join(path, "loop.json")):
        return load_sushi(path)
    raise FileNotFoundError(f"{path}: expected loop_config.json, loop/loop_config.json, or loop.json")


def write_ds4loop(spec, out_path):
    gs0, _, a0, _ = spec["entries"][0]
    hc, hidden = gs0.rows_cols()
    if a0.rows_cols()[0] != 2 * hidden:
        raise ValueError(f"entry A has shape {a0.shape}, expected [{2 * hidden}, rank]")
    entry_rank = a0.rows_cols()[1]
    scale = spec["scale"]
    with open(out_path, "wb") as fp:
        fp.write(MAGIC)
        fp.write(struct.pack("<7I", spec["core_start"], spec["core_end"], spec["passes"],
                             hc, hidden, entry_rank, len(spec["layers"])))
        for gs, gm, a, b in spec["entries"]:
            for t, shape in ((gs, (hc, hidden)), (gm, (hc, hidden)),
                             (a, (2 * hidden, entry_rank)), (b, (entry_rank, hidden))):
                if tuple(t.rows_cols()) != shape:
                    raise ValueError(f"entry tensor shape {t.shape}, expected {list(shape)}")
                fp.write(t.data.tobytes())
        for layer in sorted(spec["layers"]):
            sites = spec["layers"][layer]
            mask = sum(1 << i for i, s in enumerate(SITES) if s in sites)
            fp.write(struct.pack("<2I", layer, mask))
            for site in SITES:
                if site not in sites:
                    continue
                a, b = sites[site]
                if site == "wo_a":
                    groups, n_in, rank = a.shape
                    if b.shape[0] != groups or b.shape[1] != rank:
                        raise ValueError(f"layer {layer} wo_a: A {a.shape} and B {b.shape} disagree")
                    n_out = b.shape[2]
                else:
                    groups = 1
                    n_in, rank = a.rows_cols()
                    rank_b, n_out = b.rows_cols()
                    if rank_b != rank:
                        raise ValueError(f"layer {layer} {site}: A {a.shape} and B {b.shape} disagree")
                fp.write(struct.pack("<4I", groups, n_in, rank, n_out))
                fp.write(a.data.tobytes())
                fp.write(array.array("f", (v * scale for v in b.data)).tobytes())


# --------------------------------------------------------------------------
# Self-test: synthetic adapters in every supported layout.

def write_safetensors(path, tensors, dtype="F32"):
    header, blobs, offset = {}, [], 0
    for name, (shape, values) in tensors.items():
        if dtype == "F32":
            blob = array.array("f", values).tobytes()
        else:   # BF16: the high half of float32, values chosen exactly representable
            f32 = array.array("f", values).tobytes()
            blob = bytearray(2 * len(values))
            blob[0::2] = f32[2::4]
            blob[1::2] = f32[3::4]
            blob = bytes(blob)
        header[name] = {"dtype": dtype, "shape": list(shape),
                        "data_offsets": [offset, offset + len(blob)]}
        blobs.append(blob)
        offset += len(blob)
    raw = json.dumps(header).encode()
    with open(path, "wb") as fp:
        fp.write(struct.pack("<Q", len(raw)))
        fp.write(raw)
        for blob in blobs:
            fp.write(blob)


def parse_ds4loop(path):
    raw = open(path, "rb").read()
    assert raw[:8] == MAGIC
    pos = 8
    head = struct.unpack_from("<7I", raw, pos)
    pos += 28
    core_start, core_end, passes, hc, hidden, er, n_layers = head

    def floats(n):
        nonlocal pos
        v = array.array("f")
        v.frombytes(raw[pos:pos + 4 * n])
        pos += 4 * n
        return list(v)

    entries = [tuple(floats(n) for n in (hc * hidden, hc * hidden, 2 * hidden * er, er * hidden))
               for _ in range(passes - 1)]
    layers = {}
    for _ in range(n_layers):
        layer, mask = struct.unpack_from("<2I", raw, pos)
        pos += 8
        sites = {}
        for i, site in enumerate(SITES):
            if mask & (1 << i):
                g, n_in, r, n_out = struct.unpack_from("<4I", raw, pos)
                pos += 16
                sites[site] = ((g, n_in, r, n_out), floats(g * n_in * r), floats(g * r * n_out))
        layers[layer] = sites
    assert pos == len(raw)
    return head, entries, layers


def self_test():
    hc, hidden, er, r, din, dout, groups = 2, 4, 2, 2, 3, 5, 2
    vals = lambda n, k: [((i * 7 + k * 3) % 11 - 5) / 4.0 for i in range(n)]   # exact in BF16
    entry = {k: v for k, v in (("gs", ([hc, hidden], vals(hc * hidden, 1))),
                               ("gm", ([hc, hidden], vals(hc * hidden, 2))),
                               ("a", ([2 * hidden, er], vals(2 * hidden * er, 3))),
                               ("b", ([er, hidden], vals(er * hidden, 4))))}
    wq_a = (vals(din * r, 5), vals(r * dout, 6))           # [in, r], [r, out]
    wo_a = [(vals(din * r, 7 + g), vals(r * dout, 9 + g)) for g in range(groups)]

    def transpose(v, rows, cols):
        return [v[i * cols + j] for j in range(cols) for i in range(rows)]

    def expect(head, entries, layers, layer_ids, scale):
        assert head[:3] == (24, 36, 2) and head[3:6] == (hc, hidden, er), head
        for k, got in zip(("gs", "gm", "a", "b"), entries[0]):
            assert got == entry[k][1], k
        for layer in layer_ids:
            (shape, a, b) = layers[layer]["wq_a"]
            assert shape == (1, din, r, dout) and a == wq_a[0]
            assert b == [v * scale for v in wq_a[1]]
            (shape, a, b) = layers[layer]["wo_a"]
            assert shape == (groups, din, r, dout)
            assert a == wo_a[0][0] + wo_a[1][0]
            assert b == [v * scale for v in wo_a[0][1] + wo_a[1][1]]
            assert set(layers[layer]) == {"wq_a", "wo_a"}

    with tempfile.TemporaryDirectory() as tmp:
        # Sushi export with PEFT (transposed, BF16) core and plain coda.
        exp = os.path.join(tmp, "export")
        os.makedirs(os.path.join(exp, "core"))
        os.makedirs(os.path.join(exp, "coda"))
        json.dump({"core": [24, 36], "passes": 2, "hidden": hidden, "hc_mult": hc,
                   "entry_rank": er, "lora_rank": r, "lora_scale": 2.0},
                  open(os.path.join(exp, "loop.json"), "w"))
        write_safetensors(os.path.join(exp, "entry.safetensors"),
                          {f"entry.p1.{k}": v for k, v in entry.items()})
        for part, layer, peft in (("core", 24, True), ("coda", 36, False)):
            json.dump({"adapter_layers": [layer], "targets": ["wq_a", "wo_a"], "wo_a_groups": groups},
                      open(os.path.join(exp, part, "adapter_config.json"), "w"))
            t = {}
            pfx = f"blocks.{layer}.attn.linears."
            if peft:
                t[pfx + "wq_a.lora_A.weight"] = ([r, din], transpose(wq_a[0], din, r))
                t[pfx + "wq_a.lora_B.weight"] = ([dout, r], transpose(wq_a[1], r, dout))
                for g in range(groups):
                    t[pfx + f"wo_a.g{g}.lora_A.weight"] = ([r, din], transpose(wo_a[g][0], din, r))
                    t[pfx + f"wo_a.g{g}.lora_B.weight"] = ([dout, r], transpose(wo_a[g][1], r, dout))
            else:
                t[pfx + "wq_a.lora_a"] = ([din, r], wq_a[0])
                t[pfx + "wq_a.lora_b"] = ([r, dout], wq_a[1])
                for g in range(groups):
                    t[pfx + f"wo_a.g{g}.lora_a"] = ([din, r], wo_a[g][0])
                    t[pfx + f"wo_a.g{g}.lora_b"] = ([r, dout], wo_a[g][1])
            write_safetensors(os.path.join(exp, part, "adapter.safetensors"), t,
                              "BF16" if peft else "F32")
        out = os.path.join(tmp, "export.ds4loop")
        write_ds4loop(load_adapter(exp), out)
        expect(*parse_ds4loop(out), [24, 36], 2.0)

        # Trainer checkpoint in a loop/ subdirectory.
        ck = os.path.join(tmp, "step-000300", "loop")
        os.makedirs(ck)
        json.dump({"spec": {"core_start": 24, "core_end": 36, "passes": 2, "lora_rank": r,
                            "lora_mode": "stem"}, "training": {"cfg": {"scale": 1.5}}},
                  open(os.path.join(ck, "loop_config.json"), "w"))
        t = {f"loop.entry.p1.{k}": v for k, v in entry.items()}
        for part, layer in (("core", 30), ("coda", 37)):
            pfx = f"loop.{part}.blocks.{layer}.attn.linears."
            t[pfx + "wq_a.lora_a"] = ([din, r], wq_a[0])
            t[pfx + "wq_a.lora_b"] = ([r, dout], wq_a[1])
            for g in range(groups):
                t[pfx + f"wo_a.g{g}.lora_a"] = ([din, r], wo_a[g][0])
                t[pfx + f"wo_a.g{g}.lora_b"] = ([r, dout], wo_a[g][1])
        write_safetensors(os.path.join(ck, "loop.safetensors"), t)
        out = os.path.join(tmp, "trainer.ds4loop")
        write_ds4loop(load_adapter(os.path.dirname(ck)), out)
        expect(*parse_ds4loop(out), [30, 37], 1.5)

        # Control adapters run different math and are refused.
        meta = json.load(open(os.path.join(exp, "loop.json")))
        json.dump(dict(meta, control=True), open(os.path.join(exp, "loop.json"), "w"))
        try:
            load_adapter(exp)
        except ValueError as e:
            assert "control" in str(e)
        else:
            raise AssertionError("control adapter accepted")
        json.dump(meta, open(os.path.join(exp, "loop.json"), "w"))

        # A missing expected target is an error, as in the plugin.
        json.dump({"adapter_layers": [24], "targets": ["wq_a", "wo_b"], "wo_a_groups": groups},
                  open(os.path.join(exp, "core", "adapter_config.json"), "w"))
        try:
            load_adapter(exp)
        except ValueError as e:
            assert "wo_b" in str(e)
        else:
            raise AssertionError("missing target accepted")
    print("loop_adapter: self-test ok")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("adapter", nargs="?", help="sushi export or trainer checkpoint directory")
    ap.add_argument("out", nargs="?", help="output .ds4loop file")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.adapter or not args.out:
        ap.error("ADAPTER and OUT are required")
    spec = load_adapter(args.adapter)
    write_ds4loop(spec, args.out)
    sites = sum(len(s) for s in spec["layers"].values())
    print(f"{args.out}: layers {spec['core_start']}..{spec['core_end'] - 1} looped, "
          f"{spec['passes']} trained passes, {len(spec['layers'])} adapted layers, "
          f"{sites} LoRA sites, scale {spec['scale']}")


if __name__ == "__main__":
    main()
