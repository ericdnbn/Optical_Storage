"""Build fixed-exposure visual comparison sheets for V7's 42 conditions.

Reads saved PNGs WITHOUT any per-image normalization, contrast stretching,
gamma changes, sharpening, or post-processing. Supports partial experiments.
"""
from __future__ import annotations
import argparse
import csv
from pathlib import Path

from PIL import Image,ImageDraw,ImageFont
from experiments.ot_free_xyz.benchmark_v7 import GAINS,STRATEGIES,PHOTO_WEIGHTS,run_id


def make_sheets(root,*,out=None,thumb=224):
    root=Path(root).resolve()
    if not (root/'state.json').is_file():
        raise FileNotFoundError('Not a V7 42-arm output directory: state.json missing')
    if not 64<=thumb<=1024:raise ValueError('thumb must be 64..1024')
    out=Path(out).resolve() if out else root/'contact_sheets'
    out.mkdir(parents=True,exist_ok=True)
    with (root/'summary.csv').open(newline='') as f:
        summary={row['run']:row for row in csv.DictReader(f)}
    font=ImageFont.load_default()
    banner=53;gap=10;outer=12
    def tile(uid):
        r=summary.get(uid,{})
        tile=Image.new('RGB',(thumb,thumb+banner),'#262626')
        d=ImageDraw.Draw(tile)
        title=uid.replace('interleave_xyz','XYZ interleave').replace('interleave_mesh','mesh interleave').replace('upfront','upfront')
        d.text((8,6),title,fill='white',font=font)
        status=r.get('status','pending')
        if status=='complete':
            path=root/'arms'/uid
            images=sorted(path.glob('checkpoint_*_final.png'))
            if images:
                with Image.open(images[-1]) as im:
                    # All source images already use the SAME target exposure.
                    preview=im.convert('RGB').resize((thumb,thumb),Image.Resampling.BILINEAR)
                    tile.paste(preview,(0,banner))
            bright=r.get('bright_final','')
            raw=r.get('raw_final','')
            if bright and raw:
                d.text((8,23),f'bright {float(bright):.1%}, raw corr {float(raw):.3f}',fill='white',font=font)
        else:
            d.text((8,23),f'status: {status}',fill='#c7c7c7',font=font)
        return tile
    widths=6*thumb+5*gap+2*outer
    rowh=thumb+banner+gap
    all_img=Image.new('RGB',(widths,outer+len(GAINS)*(rowh+24)+outer),'#111111')
    every=[]
    for gi,gain in enumerate(GAINS):
        x=outer;y=outer+gi*(rowh+24)
        gain_canvas=Image.new('RGB',(widths,thumb+banner+45),'#111111')
        for canvas,ytop in ((all_img,y),(gain_canvas,12)):
            ImageDraw.Draw(canvas).text((outer,ytop-1),f'Poisson relief gain {gain}x — identical display exposure',fill='white',font=font)
            for si,strategy in enumerate(STRATEGIES):
                for wi,weight in enumerate(PHOTO_WEIGHTS):
                    idx=si*2+wi
                    uid=run_id(gain,strategy,weight)
                    x=outer+idx*(thumb+gap)
                    canvas.paste(tile(uid),(x,ytop+18))
        path=out/f'gain_{gain:g}_comparison.png'
        gain_canvas.save(path)
        every.append(path)
    master=out/'all_42_comparison.png';all_img.save(master)
    return [master,*every]


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-root',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,default=None)
    p.add_argument('--thumb',type=int,default=224)
    args=p.parse_args(argv)
    for path in make_sheets(args.run_root,out=args.output_dir,thumb=args.thumb):
        print('Saved',path)


if __name__=='__main__':main()
