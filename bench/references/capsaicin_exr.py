"""EXR -> PFM for Capsaicin dumps (P0.31).

    python -I capsaicin_exr.py <in.exr> <out.pfm>

Capsaicin's SceneViewer writes the "Color" AOV with tinyexr: PIZ compression, half floats, channels stored as
B, G, R (A, B, G, R with alpha). We read R, G, B by NAME (never by position), as float32. EXR rows run top to
bottom (D3D texture row 0 = top = our image row 0); PFM stores rows bottom to top, so rows are flipped on write.
Needs the pip packages OpenEXR and numpy (the build script installs them into .cache/native/cmake-venv).
"""
import sys

import numpy as np
import OpenEXR


def main(src: str, dst: str) -> None:
    with OpenEXR.File(src) as f:
        ch = f.channels()
        part = f.parts[0]
        h, w = part.height(), part.width()
        if 'RGB' in ch or 'RGBA' in ch:  # the bindings group R, G, B (and A) by name into one array
            px = np.asarray(ch['RGB' if 'RGB' in ch else 'RGBA'].pixels, dtype=np.float32).reshape(h, w, -1)
            planes = [px[..., 0], px[..., 1], px[..., 2]]
        else:
            planes = []
            for name in ('R', 'G', 'B'):
                if name not in ch:
                    raise SystemExit(f'{src}: no channel {name} (has {sorted(ch)})')
                planes.append(np.asarray(ch[name].pixels, dtype=np.float32).reshape(h, w))
    rgb = np.stack(planes, axis=-1)[::-1]  # bottom row first for PFM
    with open(dst, 'wb') as out:
        out.write(f'PF\n{w} {h}\n-1.0\n'.encode('ascii'))
        out.write(np.ascontiguousarray(rgb, dtype='<f4').tobytes())
    print(f'{w}x{h} -> {dst}')


if __name__ == '__main__':
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
