#!/usr/bin/env python3
"""Export the checkpoint with a fixed feature length and optional all-valid mask."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import torch
import yaml

from reparameterize import apply_terminal_scale


class Encoder(torch.nn.Module):
    def __init__(self, model, frames, native_logits=False):
        super().__init__()
        self.model=model
        self.native_logits=native_logits
        self.register_buffer("mask",torch.ones((1,frames),dtype=torch.bool))

    def forward(self, x):
        hidden,_=self.model.encoder.onnx_forward(x,self.mask)
        logits=self.model.ctc.ctc_lo(hidden)
        return logits.transpose(1,2).unsqueeze(2) if self.native_logits else logits


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("--metadata",type=Path,required=True,help="metadata.json from prepare_assets.py")
    parser.add_argument("output",type=Path)
    parser.add_argument("--input",type=Path,required=True,help="Actual frontend input NPY")
    parser.add_argument("--native-logits",action="store_true",help="Output [1,vocabulary,1,frames] to avoid a CPU layout conversion")
    parser.add_argument("--terminal-residual-scale", type=float, default=0.5,
                        choices=(0.5, 1.0),
                        help="Equivalent terminal FFN/LN scaling; 1 restores the legacy export")
    args=parser.parse_args()
    from model import LayerNorm, SenseVoiceSmall

    torch.set_num_threads(4)
    config=yaml.safe_load((args.checkpoint/"config.yaml").read_text())
    net=SenseVoiceSmall(encoder="SenseVoiceEncoderSmall",encoder_conf=config["encoder_conf"],
                       input_size=560,vocab_size=25055).eval()
    net.load_state_dict(torch.load(args.checkpoint/"model.pt",map_location="cpu",weights_only=True),strict=True)
    for layer in net.modules():
        if isinstance(layer,LayerNorm):
            layer.rknn_fused_export=True
    sample=torch.from_numpy(np.load(args.input).copy())
    if tuple(sample.shape) != (1, 170, 560) or not torch.isfinite(sample).all():
        raise ValueError("Expected finite fixed frontend input [1,170,560]")
    model=Encoder(net,sample.shape[1],args.native_logits).eval()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with torch.inference_mode():
        expected=model(sample.clone()).numpy()
        apply_terminal_scale(net, args.terminal_residual_scale)
        scaled=model(sample.clone()).numpy()
        reparameterization_max_abs=float(abs(scaled-expected).max())
        reparameterization_argmax=float((scaled.argmax(1 if args.native_logits else -1)==
                                        expected.argmax(1 if args.native_logits else -1)).mean())
        if reparameterization_max_abs > 0.002 or reparameterization_argmax != 1.0:
            raise RuntimeError("Terminal residual reparameterization failed Torch parity")
        torch.onnx.export(model,(sample.clone(),),str(args.output),opset_version=13,
                          input_names=["x"],output_names=["logits"],dynamo=False)
    graph=onnx.load(args.output)
    for key, value in json.loads(args.metadata.read_text()).items():
        row = graph.metadata_props.add(); row.key = key; row.value = str(value)
    onnx.checker.check_model(graph)
    onnx.save(graph,args.output)
    import onnxruntime as ort
    settings=ort.SessionOptions();settings.intra_op_num_threads=4;settings.inter_op_num_threads=1
    session=ort.InferenceSession(str(args.output),sess_options=settings,providers=["CPUExecutionProvider"])
    actual=session.run(None,{"x":np.load(args.input)})[0]
    report=dict(max_abs=float(abs(actual-expected).max()),
                argmax_agreement=float((actual.argmax(1 if args.native_logits else -1)==expected.argmax(1 if args.native_logits else -1)).mean()))
    report.update(terminal_residual_scale=args.terminal_residual_scale,
                  reparameterization_max_abs=reparameterization_max_abs,
                  reparameterization_argmax_agreement=reparameterization_argmax)
    if not np.isfinite(actual).all() or report["argmax_agreement"] != 1.0:
        raise RuntimeError(f"ONNX parity failed: {report}")
    args.output.with_suffix(".validation.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report,flush=True)


if __name__=="__main__":
    main()
