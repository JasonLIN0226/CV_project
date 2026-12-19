"""Render recorded PushT frames and verified greedy memory paths, without rerunning the model."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import subprocess

from imageio_ffmpeg import get_ffmpeg_exe
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'runs/pusht_exact_dp_all_clocks'
DEST = ROOT / 'output/video'
W, H = 1920, 1080
FPS = 24
INK, MUTED, LINE, PAPER = '#18253C', '#53627B', '#CFD8E2', '#F7F9FC'
BLUE, GREEN, CUE = '#275BC3', '#00806F', '#B84013'
LIGHT = '#FFE5CE'


@lru_cache(None)
def font(size, weight):
    return ImageFont.truetype('/System/Library/Fonts/Avenir Next.ttc', size, index=weight)


def read_example(group, version, seed, sibling):
    path = SOURCE / version / f'seed_{seed}'
    doc = json.loads((path / f'{group}_paths.json').read_text())
    if not doc['checked_against_evaluation'] or doc['first_clock'] != 6 or doc['recent_frames'] != 4:
        raise ValueError('Playback requires verified two-slot traces')
    eid = doc['examples'][sibling]
    sample = doc['episodes'][eid]
    sample['sibling'] = sibling
    with np.load(path / 'example_rgb.npz') as archive:
        rgb = archive[eid]
    q = sample['q']
    assert rgb.shape == (q + 13, 96, 96, 3)
    paths = []
    for arm in ('terminal', 'dense'):
        pairs = [[], [], [], [], [0], [0, 1]] + sample['kept'][group + '_' + arm]
        assert len(pairs) == q + 1
        for t in range(6, q + 1):
            assert len(set(pairs[t])) == 2 and set(pairs[t]) <= {*pairs[t-1], t-4}
        paths.append(pairs)
    return sample, rgb, paths


def draw_frame(example, version, seed, group, t):
    sample, rgb, paths = example
    q, cue = sample['q'], sample['marker_frames']
    end = min(t, q)
    canvas = Image.new('RGB', (W, H), PAPER)
    draw = ImageDraw.Draw(canvas)

    def text(x, y, label, size=25, color=INK, weight=5, anchor='lm'):
        draw.text((x, y), label, fill=color, font=font(size, weight), anchor=anchor)

    def line(x1, y1, x2, y2, color=LINE, width=2):
        draw.line((x1, y1, x2, y2), fill=color, width=width)

    def photo(x, y, size, index, highlight=None):
        box = (x, y, x + size - 1, y + size - 1)
        if index is None:
            draw.rectangle(box, fill='#E9EEF5', outline=LINE, width=2)
            if size > 150:
                text(x + size / 2, y + size / 2, 'Empty', 27, MUTED, 5, 'mm')
            return
        original = Image.fromarray(rgb[index])
        canvas.paste(original.resize((size, size), Image.Resampling.NEAREST), (x, y))
        border = CUE if index in cue else highlight or LINE
        draw.rectangle((x-2, y-2, x+size+1, y+size+1), outline=border,
                       width=5 if border != LINE else 2)
        if index in cue and size >= 200:
            xy = sample['marker_px'][index]
            px, py = [round((round(v) + .5) * size / 96) for v in xy]
            radius = round(size * .085)
            for off, color in ((2, 'white'), (0, CUE)):
                r = radius + off
                draw.ellipse((x+px-r, y+py-r, x+px+r, y+py+r), outline=color, width=3)

    variant = 'Clean' if version == 'v5b' else 'With distractors'
    method = 'Exact DP  /  Current selector' if group == 'dp' else 'Control  /  One policy update'
    text(64, 54, 'Which frames stay in memory?', 53, INK, 0)
    text(66, 112, f'PushT     /     {variant}     /     {method}     /     Seed {seed}     /     Validation family 1, episode {sample["sibling"]+1}', 26, MUTED)
    text(1850, 55, f'Frame {t:02d} / {q+12}', 38, INK, 2, 'rm')
    text(1850, 111, f'Query at frame {q}' if t <= q else f'Observed future   +{t-q}', 26, MUTED, 5, 'rm')
    line(66, 153, 1852, 153)
    line(66, 153, 66 + round(1786 * t / (q+12)), 153, INK, 5)
    for x in [596, 1240]:
        line(x, 194, x, 944)
    text(67, 212, 'Observation' if t <= q else 'Observed future', 36, INK, 0)
    photo(67, 261, 480, t)
    text(67, 784, 'Four recent frames' if t <= q else f'Recent frames at query {q}', 26, INK, 2)
    for col in range(4):
        k = end - 3 + col
        x = 67 + col * 123
        photo(x, 819, 111, k if k >= 0 else None)
        text(x+55, 955, f'{k:02d}' if k >= 0 else '–', 23, CUE if k in cue else MUTED, 2, 'mm')

    for col, (name, color, pairs) in enumerate(zip(('Final only', 'Per step'), (BLUE, GREEN), paths)):
        left = [647, 1290][col]
        kept = pairs[end]
        text(left, 212, name, 36, color, 0)
        if set(kept) & set(cue):
            text(left+560, 212, 'Cue in memory', 26, CUE, 2, 'rm')
        elif end >= cue[-1]+4:
            text(left+560, 212, 'No cue retained', 25, MUTED, 5, 'rm')
        for pos in range(2):
            k = kept[pos] if pos < len(kept) else None
            x = left + pos * 292
            added = k is not None and k == t-4 and t <= q
            photo(x, 261, 268, k, color if added else None)
            if k is None:
                label = '—'
            elif k in cue:
                label = f'Frame {k:02d}  ·  cue'
            elif added:
                label = f'Frame {k:02d}  ·  new'
            else:
                label = f'Frame {k:02d}'
            text(x+134, 566, label, 29, CUE if k in cue else color, 2, 'mm')

        if t > q:
            action = f'Memory at query {q}'
        elif t < 4:
            action = 'Filling the recent window'
        elif t < 6:
            action = f'Archive frame {t-4:02d} in an empty slot'
        else:
            dropped, = ({*pairs[t-1], t-4} - set(kept))
            if t-4 == dropped:
                action = f'Skip frame {dropped:02d}   ·   Keep both'
            else:
                action = f'Keep frame {t-4:02d}   ·   Drop frame {dropped:02d}'
        text(left, 629, action, 27, INK, 2)
        line(left, 667, left+560, 667)
        text(left, 709, 'Retained frame ID', 24, MUTED, 2)
        lx, rx, by, ty = left+49, left+546, 916, 754
        def sx(s):
            return lx + round((rx-lx)*s/q)
        top = max(16, ((max(k for p in paths for pair in p for k in pair) + 3) // 4) * 4)
        def sy(s):
            return by - round((by-ty)*s/top)
        draw.rectangle((lx, sy(cue[-1]+1), rx, sy(cue[0]-1)), fill=LIGHT)
        for k in (0, top//2, top):
            line(lx, sy(k), rx, sy(k))
            text(lx-13, sy(k), str(k), 22, MUTED, 5, 'rm')
        for k in (0, q//2, q):
            text(sx(k), by+32, f'Time {k}' if k == q//2 else str(k), 21, MUTED, 5, 'mm')
        line(sx(end), ty-4, sx(end), by+4, '#A2ACBD', 2)
        for s in range(4, end+1):
            for k in pairs[s]:
                c = CUE if k in cue else color
                if k in pairs[s-1]:
                    line(sx(s-1),sy(k),sx(s),sy(k),c,3)
                r = 5 if s == end else 2
                cx, cy = sx(s), sy(k)
                draw.ellipse((cx-r,cy-r,cx+r,cy+r),fill=c)

    draw.rectangle((0, 988, W, H), fill=INK)
    if t <= q:
        caption = f'The red dot on the T reveals its center of gravity in frames {cue[0]}–{cue[-1]}.'
        if 4 <= t <= 5:
            caption = 'A frame can enter memory once it leaves the four most recent frames.'
        if t >= 6:
            caption = f'Frame {t-4:02d} leaves the recent window. Each selector keeps two of the three candidates.'
        if t in cue:
            caption = 'The circled red dot reveals the center of gravity. Only the viewer sees the circle.'
        elif t == q:
            caption = f'Final query. The predictor uses these two memories and the four recent frames to forecast +6 and +12.'
        elif t == cue[-1]+4:
            caption = 'This is the last chance to store a frame showing the center of gravity.'
    else:
        caption = f'Selection ended at frame {q}. The left panel now shows the recorded future.'
        if t-q in (6, 12):
            caption = f'Observed outcome at +{t-q}. The forecasts from frame {q} are scored against this observation.'
    text(66, 1032, caption, 27, 'white', 5)
    draw.rectangle((1507, 1021, 1535, 1043), fill=LIGHT)
    text(1550, 1032, f'Cue frames {cue[0]}–{cue[-1]}', 26, 'white', 2)
    return canvas


def render(group, version, seed, sibling, preview):
    example = read_example(group, version, seed, sibling)
    sample = example[0]
    q, cue = sample['q'], sample['marker_frames']
    DEST.mkdir(parents=True, exist_ok=True)
    stem = f'pusht-memory-{group}-{version}-seed{seed}-s{sibling}'
    if preview:
        for t in (0, cue[0], cue[-1]+4, q, q+12):
            draw_frame(example, version, seed, group, t).save(DEST / f'{stem}-{t}.png')
        return
    tmp = DEST / f'.{stem}.tmp.mp4'
    cmd = [get_ffmpeg_exe(), '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
           '-s', f'{W}x{H}', '-framerate', str(FPS), '-i', '-', '-an', '-vcodec', 'libx264',
           '-crf', '15', '-preset', 'veryfast', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(tmp)]
    frames = 0
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for t in range(q+13):
            frame = draw_frame(example, version, seed, group, t).tobytes()
            delay = 9 if t <= q else 6
            if t in (*cue, *(k+4 for k in cue)):
                delay = 15
            if t in (0, cue[0], cue[-1]+4, q+6):
                delay = 38
            if t in (q, q+12):
                delay = 68
            for _ in range(delay):
                proc.stdin.write(frame)
            frames += delay
        proc.stdin.close()
    if proc.returncode:
        raise RuntimeError('Encoding failed')
    path = DEST / f'{stem}.mp4'
    tmp.replace(path)
    print(path, frames, 'frames', frames/FPS, 'seconds')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', choices=['one', 'dp'], default='dp')
    parser.add_argument('--version', choices=['v5b', 'v5c'], default='v5b')
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--sibling', type=int, choices=[0, 1, 2], default=0)
    parser.add_argument('--preview', action='store_true')
    render(**vars(parser.parse_args()))
