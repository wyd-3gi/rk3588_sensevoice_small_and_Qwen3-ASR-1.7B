#!/usr/bin/env python3
"""Compare RKNN logits against the saved FP32 ONNX reference."""
import argparse
import json
from pathlib import Path
import re
import numpy as np
from prepare_inputs import decode


def distance(a,b):
    row=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        out=[i]
        for j,y in enumerate(b,1):
            out.append(min(out[-1]+1,row[j]+1,row[j-1]+(x!=y)))
        row=out
    return row[-1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference",type=Path)
    p.add_argument("tokens",type=Path)
    p.add_argument("outputs",type=Path,nargs="+")
    p.add_argument("--report",type=Path)
    p.add_argument("--require-same-text",action="store_true")
    p.add_argument("--layout",choices=("time-major","native","native-fp16"),default="time-major")
    p.add_argument("--native-width",type=int,help="Physical width printed by NATIVE_OUTPUT (native-fp16 only)")
    args=p.parse_args()
    if args.layout == "native-fp16" and (args.native_width is None or args.native_width < 1):
        p.error("--native-width is required for native-fp16")
    ref=np.load(args.reference)
    tokens=[x.rstrip().rsplit(" ",1)[0] for x in args.tokens.read_text().splitlines()]
    text=decode(ref,tokens)
    expected=re.sub(r"<\|.*?\|>|\s","",text)
    rows={}
    for path in args.outputs:
        if args.layout == "native-fp16":
            batch, frames, classes = ref.shape
            if args.native_width < frames:
                raise ValueError("Native width is shorter than the logical frame count")
            raw=np.fromfile(path,np.float16).reshape(batch,(classes+7)//8,args.native_width,8)
            actual=raw.transpose(0,1,3,2).reshape(batch,-1,args.native_width)
            actual=actual[:,:classes,:frames].transpose(0,2,1).astype(np.float32)
        else:
            raw=np.fromfile(path,np.float32)
            actual=(raw.reshape(ref.shape[0],ref.shape[2],1,ref.shape[1])[:,:,0,:].transpose(0,2,1)
                    if args.layout=="native" else raw.reshape(ref.shape))
        finite=bool(np.isfinite(actual).all())
        got=decode(actual,tokens)
        hypothesis=re.sub(r"<\|.*?\|>|\s","",got)
        row=dict(finite=finite,reference_text=text,text=got,
                 token_frame_agreement=float((actual.argmax(-1)==ref.argmax(-1)).mean()),
                 changed_characters=distance(expected,hypothesis),
                 reference_characters=len(expected),
                 relative_l2=float(np.linalg.norm(actual-ref)/np.linalg.norm(ref)) if finite else None,
                 mae=float(abs(actual-ref).mean()) if finite else None,
                 max_abs=float(abs(actual-ref).max()) if finite else None)
        rows[str(path)]=row
        print(path.name,json.dumps(row,ensure_ascii=False),flush=True)
    if args.report:args.report.write_text(json.dumps(rows,ensure_ascii=False,indent=2)+"\n")
    if any(not row["finite"] or (args.require_same_text and row["changed_characters"]) for row in rows.values()):
        raise SystemExit(3)


if __name__=="__main__":main()
