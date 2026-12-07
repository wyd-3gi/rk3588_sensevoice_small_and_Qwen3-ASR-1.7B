#!/usr/bin/env python3
"""Write fixed frontend constants for the board's WAV inference runner."""
import argparse
import json
from pathlib import Path
import struct
import numpy as np
import onnx


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('onnx',type=Path)
    parser.add_argument('embeddings',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    if args.onnx.suffix == ".json":
        metadata=json.loads(args.onnx.read_text())
    else:
        model=onnx.load(args.onnx,load_external_data=False)
        metadata={row.key:row.value for row in model.metadata_props}
    window=int(metadata['lfr_window_size']);shift=int(metadata['lfr_window_shift'])
    embeddings=np.load(args.embeddings)
    prompt=embeddings[[int(metadata['lang_auto']),1,2,int(metadata['with_itn'])]].astype('<f4')
    mean=np.fromstring(metadata['neg_mean'],sep=',',dtype='<f4')
    scale=np.fromstring(metadata['inv_stddev'],sep=',',dtype='<f4')
    if window!=7 or shift!=6 or mean.size!=560 or scale.size!=560 or prompt.shape!=(4,560):
        raise ValueError('Unexpected frontend configuration')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('wb') as output:
        output.write(struct.pack('<8s6I',b'SVFBNK1\0',560,4,170,window,shift,160000))
        mean.tofile(output);scale.tofile(output);prompt.tofile(output)
    print(args.output)


if __name__=='__main__':
    main()
