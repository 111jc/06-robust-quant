"""Verify every stored F16 GGUF parameter against the publisher's safetensors bytes."""
import json
import struct
import subprocess
from pathlib import Path

import numpy as np

from core import MODELS, digest, write_json
from export import BASE, Index

REV = "e93a9faa9c77e5d09219f6c868bfc7a1bd65593c"
HASH = "3da388330e4549156d76b58d6d268c63cd005e9336b4f4d2d378421e7b7a33fd"
URL = f"https://huggingface.co/EleutherAI/pythia-70m-deduped/resolve/{REV}/model.safetensors?download=true"


def verify():
    weights = MODELS/"upstream.safetensors"
    if not weights.exists():
        subprocess.run(["curl.exe","-fsSL","--retry","3","-o",weights,URL],check=True)
    assert digest(weights)==HASH
    with weights.open("rb") as f:
        length=struct.unpack("<Q",f.read(8))[0]
        header=json.loads(f.read(length))
    idx=Index(BASE)
    base_names={"output.weight":"embed_out.weight","token_embd.weight":"gpt_neox.embed_in.weight",
                "output_norm.weight":"gpt_neox.final_layer_norm.weight","output_norm.bias":"gpt_neox.final_layer_norm.bias"}
    modules={"attn_norm":"input_layernorm","ffn_norm":"post_attention_layernorm",
             "attn_output":"attention.dense","attn_qkv":"attention.query_key_value",
             "ffn_down":"mlp.dense_4h_to_h","ffn_up":"mlp.dense_h_to_4h"}
    matched=[]
    for t in idx.order:
        if t.name in base_names:
            key=base_names[t.name]
        else:
            _,i,m,par=t.name.split(".")
            key=f"gpt_neox.layers.{i}.{modules[m]}.{par}"
        meta=header[key]
        orig=np.memmap(weights,dtype={"F16":"<f2","F32":"<f4"}[meta["dtype"]],mode="r",
                       offset=8+length+meta["data_offsets"][0],shape=tuple(meta["shape"]))
        if "query_key_value" in key:
            orig=orig.reshape((8,3,64)+orig.shape[1:]).swapaxes(0,1).reshape(orig.shape)
        dt={0:"<f4",1:"<f2"}[t.kind]
        gg=np.memmap(BASE,dtype=dt,mode="r",offset=idx.data+t.offset,shape=tuple(reversed(t.dims)))
        if not np.array_equal(orig.astype(dt,copy=False),gg):
            raise ValueError(t.name)
        matched.append(key)
    write_json("results/weight-provenance.json",{"publisher_revision":REV,"url":URL,"safetensors_sha256":HASH,
               "f16_gguf_sha256":digest(BASE),"checked_stored_tensors":len(matched),"elementwise_equal":True,
               "publisher_only_buffers":sorted(set(header)-set(matched)-{"__metadata__"})})


if __name__=="__main__":
    verify()
