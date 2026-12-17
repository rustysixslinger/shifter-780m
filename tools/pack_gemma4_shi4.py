#!/usr/bin/env python3
"""Pack a Shifter INT8+SQ6 checkpoint for Gemma 4 E4B from convert_gemma4_shi4 parts.

  pack_gemma4_shi4.py SRC_GGUF PARTS_DIR OUT.gguf \
      [--tokenizer-dir tokenizer_dir]

Reads the source GGUF for metadata (tokenizer, chat template, etc.),
reads the parts manifest, and writes a self-contained Shifter GGUF.
"""
import argparse
import hashlib
import json
import mmap
import os
import struct
import sys

ALIGN = 32
GGML_F32, GGML_F16, GGML_I8, GGML_BF16 = 0, 1, 24, 30
GGML_U8 = 25
GGML_SQ6 = 2130837510


def put_str(f, s):
    b = s.encode("utf-8")
    f.write(struct.pack("<Q", len(b)))
    f.write(b)


def put_value(f, kind, v):
    scal = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    if kind == 8:
        put_str(f, v)
    elif kind in scal:
        f.write(struct.pack("<" + scal[kind], v))
    else:
        raise ValueError(f"unsupported scalar kind {kind}")


def parse_gguf(mm):
    p = [24]
    magic, ver, nt, nf = struct.unpack_from("<4sIQQ", mm, 0)
    assert magic == b"GGUF" and ver == 3

    def u(fmt):
        v = struct.unpack_from("<" + fmt, mm, p[0])
        p[0] += struct.calcsize("<" + fmt)
        return v

    def s():
        n, = u("Q")
        v = bytes(mm[p[0]:p[0] + n])
        p[0] += n
        return v

    scal = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

    def read_val(kind):
        if kind == 8:
            return s().decode("utf-8", "replace")
        if kind == 9:
            sub, n = u("IQ")
            if sub == 8:
                return [s().decode("utf-8", "replace") for _ in range(n)]
            return list(u(f"{n}{scal[sub]}"))
        return u(scal[kind])[0]

    meta_raw = {}
    meta_vals = {}
    for _ in range(nf):
        k = s().decode("utf-8")
        kind, = u("I")
        start = p[0]
        if kind == 8:
            val = s().decode("utf-8", "replace")
            meta_raw[k] = (8, val)
            meta_vals[k] = val
        elif kind == 9:
            meta_vals[k] = read_val(9)
            meta_raw[k] = (9, bytes(mm[start:p[0]]))
        else:
            val = u(scal[kind])[0]
            meta_raw[k] = (kind, val)
            meta_vals[k] = val

    tensors = {}
    for _ in range(nt):
        name = s().decode("utf-8")
        rank, = u("I")
        ne = list(u(f"{rank}Q"))
        gt, off = u("IQ")
        tensors[name] = (ne, gt, off)
    data_start = (p[0] + 31) // 32 * 32
    return meta_raw, meta_vals, tensors, data_start


def chunks(src, size=64 << 20):
    kind, where, n = src
    if kind == "bytes":
        yield where
    else:
        with open(where, "rb") as f:
            while True:
                b = f.read(size)
                if not b:
                    break
                yield b


def sha256_of(src):
    h = hashlib.sha256()
    for b in chunks(src):
        h.update(b)
    return h.hexdigest()


def build_config(meta_vals):
    """Build Gemma 4 config from source GGUF metadata."""
    block_count = int(meta_vals["gemma4.block_count"])
    hidden = int(meta_vals["gemma4.embedding_length"])
    ffn = int(meta_vals["gemma4.feed_forward_length"])
    heads = int(meta_vals["gemma4.attention.head_count"])
    kv_heads = int(meta_vals["gemma4.attention.head_count_kv"])
    head_dim = int(meta_vals["gemma4.attention.key_length"])
    head_dim_swa = int(meta_vals.get("gemma4.attention.key_length_swa", head_dim))
    val_dim = int(meta_vals["gemma4.attention.value_length"])
    val_dim_swa = int(meta_vals.get("gemma4.attention.value_length_swa", val_dim))
    sliding_window = int(meta_vals.get("gemma4.attention.sliding_window", 512))
    shared_kv = int(meta_vals.get("gemma4.attention.shared_kv_layers", 18))
    ple_dim = int(meta_vals.get("gemma4.embedding_length_per_layer_input", 256))
    rms_eps = float(meta_vals.get("gemma4.attention.layer_norm_rms_epsilon", 1e-6))
    rope_base = float(meta_vals.get("gemma4.rope.freq_base", 1000000.0))
    rope_base_swa = float(meta_vals.get("gemma4.rope.freq_base_swa", 10000.0))
    rope_dim = int(meta_vals.get("gemma4.rope.dimension_count", head_dim))
    rope_dim_swa = int(meta_vals.get("gemma4.rope.dimension_count_swa", head_dim_swa))
    softcap = float(meta_vals.get("gemma4.final_logit_softcapping", 30.0))
    ctx = int(meta_vals.get("gemma4.context_length", 131072))
    vocab = int(meta_vals.get("gemma4.vocab_size", 262144))

    # Sliding window pattern
    swp = meta_vals.get("gemma4.attention.sliding_window_pattern", [])
    if isinstance(swp, list) and len(swp) >= block_count:
        # True = sliding, False = global
        layer_types = ["sliding_attention" if swp[i] else "full_attention" for i in range(block_count)]
    else:
        # Default: every 6th layer is global (0-indexed: 5, 11, 17, 23, 29, 35, 41)
        layer_types = ["full_attention" if (i + 1) % 6 == 0 else "sliding_attention" for i in range(block_count)]

    return {
        "model_type": "gemma4",
        "hidden_size": hidden,
        "num_hidden_layers": block_count,
        "vocab_size": vocab,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "head_dim_swa": head_dim_swa,
        "value_dim": val_dim,
        "value_dim_swa": val_dim_swa,
        "rms_norm_eps": rms_eps,
        "rope_theta": rope_base,
        "rope_theta_swa": rope_base_swa,
        "rope_dim": rope_dim,
        "rope_dim_swa": rope_dim_swa,
        "sliding_window": sliding_window,
        "shared_kv_layers": shared_kv,
        "per_layer_input_dim": ple_dim,
        "final_logit_softcapping": softcap,
        "context_length": ctx,
        "layer_types": layer_types,
        "feed_forward_length": ffn,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src_gguf")
    ap.add_argument("parts_dir")
    ap.add_argument("out_gguf")
    ap.add_argument("--tokenizer-dir", default="")
    args = ap.parse_args()

    with open(args.src_gguf, "rb") as sf:
        mm = mmap.mmap(sf.fileno(), 0, access=mmap.ACCESS_READ)
        meta_raw, meta_vals, _, _ = parse_gguf(mm)
        manifest = json.load(open(os.path.join(args.parts_dir, "manifest.json")))

        cfg = build_config(meta_vals)

        weights = []
        parameters = {}
        plan = []  # (map_name, gguf_name, ggml_type, ne_list, src_tuple, map_shape)

        for wname, e in manifest.items():
            shape = e["shape"]
            codec = e["codec"]
            base = os.path.join(args.parts_dir, wname)

            if codec == "sq6-g8-a1s1-v1":
                n, k = shape
                hblk = e["hadamard_block"]
                plan += [
                    (wname + ".weight", wname + ".weight", GGML_SQ6, [k, n], ("file", base + ".sq6", os.path.getsize(base + ".sq6")), [n, k]),
                    (wname + ".scale_in", wname + ".scale_in", GGML_BF16, [k, 1], ("file", base + ".si", os.path.getsize(base + ".si")), [1, k]),
                    (wname + ".scale_out", wname + ".scale_out", GGML_BF16, [n], ("file", base + ".so", os.path.getsize(base + ".so")), [n]),
                    (wname + ".signs", wname + ".signs", GGML_BF16, [k], ("file", base + ".signs", os.path.getsize(base + ".signs")), [k]),
                ]
                weights.append({
                    "codec": "sq6-g8-a1s1-v1",
                    "name": wname,
                    "shape": [n, k],
                    "core": wname + ".weight",
                    "input_scale": wname + ".scale_in",
                    "output_scale": wname + ".scale_out",
                    "signs": wname + ".signs",
                    "input_scale_segments": [{"begin": 0, "end": n, "scale_index": 0}],
                    "rotation": {"block": hblk, "kind": "normalized_signed_hadamard", "order": "signs_then_hadamard_then_input_scale"},
                    "quantization": {
                        "bits": 6, "group": 8, "append_bits": 1, "shift_bits": 1,
                        "base_signed": True, "correction": "unsigned_append",
                        "order": "append_then_shift", "saturation": "none", "drop_lsb_bits": 0,
                    },
                    "fit_rel_error": e["rel_error"],
                })
                parameters[wname] = {"parts": [{"tensor": wname, "range": [0, n * k]}]}

            elif codec == "int8-channel-v1":
                n, k = shape
                plan += [
                    (wname + ".weight", wname + ".weight", GGML_I8, [k, n], ("file", base + ".i8", os.path.getsize(base + ".i8")), [n, k]),
                    (wname + ".scale_in", wname + ".scale_in", GGML_BF16, [k, 1], ("file", base + ".si", os.path.getsize(base + ".si")), [1, k]),
                    (wname + ".scale_out", wname + ".scale_out", GGML_BF16, [n], ("file", base + ".so", os.path.getsize(base + ".so")), [n]),
                ]
                weights.append({
                    "codec": "int8-channel-v1",
                    "name": wname,
                    "shape": [n, k],
                    "core": wname + ".weight",
                    "input_scale": wname + ".scale_in",
                    "output_scale": wname + ".scale_out",
                    "input_scale_segments": [{"begin": 0, "end": n, "scale_index": 0}],
                    "fit_rel_error": e["rel_error"],
                })
                parameters[wname] = {"parts": [{"tensor": wname, "range": [0, n * k]}]}

            elif codec == "fp32":
                fpath = base + ".f32"
                ne = list(reversed(shape))
                plan.append((wname, wname, GGML_F32, ne, ("file", fpath, os.path.getsize(fpath)), shape))
                weights.append({"codec": "fp32", "name": wname, "shape": shape, "core": wname})
                parameters[wname] = {"tensor": wname}

            elif codec == "bf16":
                fpath = base + ".bf16"
                ne = list(reversed(shape))
                plan.append((wname, wname, GGML_BF16, ne, ("file", fpath, os.path.getsize(fpath)), shape))
                weights.append({"codec": "bf16", "name": wname, "shape": shape, "core": wname})
                parameters[wname] = {"tensor": wname}

            else:
                raise ValueError(f"unsupported codec {codec}")

        # Embed tokenizer resources for self-contained serving
        if args.tokenizer_dir and os.path.isdir(args.tokenizer_dir):
            res_map = [
                ("resources.text.tokenizer.json", "compat_tokenizer.json"),
                ("resources.text.tokenizer_config.json", "compat_tokenizer_config.json"),
                ("resources.text.chat_template.jinja", "compat_chat_template.jinja"),
                ("resources.text.generation_config.json", "generation_config.json"),
            ]
            for rname, fname in res_map:
                fpath = os.path.join(args.tokenizer_dir, fname)
                if os.path.isfile(fpath):
                    raw = open(fpath, "rb").read()
                    plan.append((rname, rname, GGML_I8, [len(raw)], ("bytes", raw, len(raw)), [len(raw)]))
                    weights.append({"codec": "resource", "name": rname, "shape": [len(raw)], "core": rname})

        # Compute offsets & SHA-256 hashes
        storage, offset, entries = [], 0, []
        print(f"hashing {len(plan)} tensors...", file=sys.stderr)
        for mname, gname, gt, ne, src, shape in plan:
            sz = src[2]
            entries.append((gname, gt, ne, offset, src))
            storage.append({
                "name": mname,
                "offset": offset,
                "bytes": sz,
                "shape": shape,
                "type": gt,
                "sha256": sha256_of(src),
            })
            offset += (sz + ALIGN - 1) // ALIGN * ALIGN

        model_map = {
            "contract": {"format_version": "ggml-gemma4-mapped-0.1", "execution_profile": "protected-a8"},
            "preset": "Gemma 4 E4B INT8 + SQ6 (H512)",
            "provenance": {"source_gguf": os.path.basename(args.src_gguf), "converter": "convert_gemma4_shi4 + pack_gemma4_shi4"},
            "model_components": {"text": {"config": cfg}},
            "weights": weights,
            "parameters": parameters,
            "storage": storage,
        }

        # Copy metadata from source, strip split.* keys, add shifter.* keys
        meta_out = {k: v for k, v in meta_raw.items() if not k.startswith("split.")}
        meta_out["shifter.schema"] = (8, "shifter-ggml-0.1")
        meta_out["shifter.profile"] = (8, "gemma4-mapped-sq")
        meta_out["shifter.model_map"] = (8, json.dumps(model_map, separators=(",", ":")))

        with open(args.out_gguf, "wb") as out:
            out.write(b"GGUF")
            out.write(struct.pack("<IQQ", 3, len(entries), len(meta_out)))
            for k, (kind, v) in meta_out.items():
                put_str(out, k)
                out.write(struct.pack("<I", kind))
                if kind == 9:
                    out.write(v)
                else:
                    put_value(out, kind, v)
            for gname, gt, ne, off, src in entries:
                put_str(out, gname)
                out.write(struct.pack("<I", len(ne)))
                out.write(struct.pack(f"<{len(ne)}Q", *ne))
                out.write(struct.pack("<IQ", gt, off))
            out.write(b"\0" * ((-out.tell()) % ALIGN))
            start = out.tell()
            for gname, gt, ne, off, src in entries:
                assert out.tell() - start == off, gname
                for b in chunks(src):
                    out.write(b)
                out.write(b"\0" * ((-(out.tell() - start)) % ALIGN))
        print(f"wrote {args.out_gguf}: {len(entries)} tensors, {offset / 2**30:.2f} GiB data", file=sys.stderr)


if __name__ == "__main__":
    main()