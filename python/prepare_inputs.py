#!/usr/bin/env python3
"""Prepare fixed frontend inputs and ONNX reference outputs for SenseVoiceSmall."""
import argparse
import json
from pathlib import Path
import re
from time import perf_counter

import kaldi_native_fbank as knf
import numpy as np
import onnxruntime as ort
import soundfile as sf


def features(samples, rate, metadata):
    options=knf.FbankOptions()
    options.frame_opts.dither=0
    options.frame_opts.snip_edges=True
    options.frame_opts.window_type="hamming"
    options.frame_opts.samp_freq=rate
    options.mel_opts.num_bins=80
    fbank=knf.OnlineFbank(options)
    fbank.accept_waveform(rate,(samples*32768).tolist())
    fbank.input_finished()
    frames=np.stack([fbank.get_frame(i) for i in range(fbank.num_frames_ready)])
    window=int(metadata["lfr_window_size"])
    shift=int(metadata["lfr_window_shift"])
    count=(len(frames)-window)//shift+1
    stacked=np.stack([frames[i*shift:i*shift+window].reshape(-1) for i in range(count)])
    mean=np.fromstring(metadata["neg_mean"],sep=",",dtype=np.float32)
    scale=np.fromstring(metadata["inv_stddev"],sep=",",dtype=np.float32)
    return (stacked+mean)*scale


def decode(logits,tokens):
    indices=np.argmax(logits[0],axis=-1)
    indices=indices[np.r_[True,indices[1:]!=indices[:-1]]]
    indices=indices[indices!=0]
    return "".join(tokens[int(i)] for i in indices).replace("▁"," ")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    parser.add_argument("resources",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("audio",type=Path,nargs="+")
    parser.add_argument("--reference-model",type=Path,help="Optional exported ONNX for FP32 reference")
    args=parser.parse_args()
    settings=ort.SessionOptions()
    settings.intra_op_num_threads=4
    settings.inter_op_num_threads=1
    if args.model.suffix == ".json":
        metadata=json.loads(args.model.read_text())
        session=None
    else:
        session=ort.InferenceSession(str(args.model),sess_options=settings,providers=["CPUExecutionProvider"])
        metadata=session.get_modelmeta().custom_metadata_map
    if args.reference_model:
        session=ort.InferenceSession(str(args.reference_model),sess_options=settings,providers=["CPUExecutionProvider"])
    embedding=np.load(args.resources/"embedding_matrix.npy")
    tokens=[line.rstrip().rsplit(" ",1)[0] for line in (args.resources/"tokens.txt").read_text().splitlines()]
    args.output.mkdir(parents=True,exist_ok=True)
    report={}
    for audio in args.audio:
        samples,rate=sf.read(audio,always_2d=True,dtype="float32")
        samples=samples[:,0]
        if rate!=16000:
            from scipy.signal import resample_poly
            from math import gcd
            factor=gcd(rate,16000)
            samples=resample_poly(samples,16000//factor,rate//factor)
        duration=len(samples)/16000
        samples=np.pad(samples[:160000],(0,max(0,160000-len(samples))))
        begin=perf_counter()
        speech=features(samples,16000,metadata)
        prompt=embedding[[int(metadata["lang_auto"]),1,2,int(metadata["with_itn"])]]
        x=np.concatenate((prompt,speech),axis=0)[None].astype(np.float32)
        mask=np.ones(x.shape[:2],dtype=bool)
        frontend_ms=(perf_counter()-begin)*1000
        begin=perf_counter()
        logits=None
        if session:
            feeds={"x":x}
            if any(i.name == "x_masks" for i in session.get_inputs()):
                feeds["x_masks"]=mask
            logits=session.run(None,feeds)[0]
            if logits.ndim == 4:
                logits=logits[:,:,0,:].transpose(0,2,1)
        inference_ms=(perf_counter()-begin)*1000
        case=args.output/audio.stem
        case.mkdir(exist_ok=True)
        x.tofile(case/"input.f32")
        mask.astype(np.uint8).tofile(case/"mask.u8")
        if logits is not None:
            np.save(case/"logits.npy",logits)
        np.save(case/"input.npy",x)
        report[audio.stem]=dict(audio=str(audio.resolve()),audio_seconds=min(duration,10.0),source_audio_seconds=duration,
                               frontend_ms=frontend_ms,host_onnx_ms=inference_ms,
                               shape=list(x.shape),text=decode(logits,tokens) if logits is not None else None,
                               finite=bool(np.isfinite(logits).all()) if logits is not None else None,dither=0)
        print(audio.stem,report[audio.stem],flush=True)
    (args.output/"references.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")


if __name__=="__main__":
    main()
