"""Preview a timeline or send its frames to FFmpeg for a silent H.264 proof."""
import argparse
from itertools import groupby
import json
import math
from pathlib import Path
import re
import subprocess
from PIL import Image, ImageDraw
from engine import wave21 as w


def plan(spec, fps):
    if not 1 <= fps <= 60 or not spec['scenes']:
        raise ValueError('Pick 1–60 fps and at least one shot')
    if not re.fullmatch('[a-z0-9_]+',spec['style']):
        raise ValueError('Expected a style name')
    at = 0.0
    for s in spec['scenes']:
        if s['kind'] not in w.SCENES or not math.isclose(s['t'],at,abs_tol=1e-7):
            raise ValueError('Unknown scene or discontinuous shot boundary')
        stop = at + s['d']
        if not 0 < stop <= 600 or round(stop*fps) <= round(at*fps):
            raise ValueError('Use at least one frame per shot and at most ten minutes total')
        at = stop
    return w._scene_frame_map(spec, fps, round(at*fps), w.load_style(spec['style']))


def paint(ctx):
    img=Image.new('RGB',(w.W,w.H), w.hex2rgb(ctx.style['palette']['bg']))
    w.SCENES[ctx.kind](img, ImageDraw.Draw(img,'RGBA'), ctx)
    return img


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('script',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--fps',type=int,default=24)
    args=parser.parse_args()
    frames=plan(json.loads(args.script.read_text()),args.fps)
    if args.output.exists():
        raise FileExistsError(args.output)
    print(len(frames),'frames')
    if args.output.suffix=='.png':
        groups=[list(g) for _,g in groupby(frames,key=lambda c:c.extra['scene_start'])]
        if len(groups)>36:
            raise ValueError('Split this sheet into groups of up to 36 shots')
        nw=min(3,len(groups))
        sheet=Image.new('RGB',(480*nw,270*((len(groups)+nw-1)//nw)))
        for i,g in enumerate(groups):
            sheet.paste(paint(g[len(g)//2]).resize((480,270),Image.Resampling.LANCZOS),
                        ((i%nw)*480,(i//nw)*270))
        sheet.save(args.output)
        return
    if args.output.suffix!='.mp4':
        raise ValueError('Use .mp4 or .png')
    cmd=['ffmpeg','-n','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080',
         '-r',str(args.fps),'-i','-','-c:v','libx264','-preset','veryfast','-threads','2',
         '-pix_fmt','yuv420p','-movflags','+faststart',str(args.output)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as ff:
        for ctx in frames:
            ff.stdin.write(paint(ctx).tobytes())
        ff.stdin.close()
        if ff.wait():
            raise RuntimeError('FFmpeg could not finish the movie')


if __name__=='__main__':
    main()
