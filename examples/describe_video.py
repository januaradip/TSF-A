#!/usr/bin/env python
"""
Minimal example: SDMD 3x3 and the TSF-A descriptor of one video.

    python examples/describe_video.py path/to/video.avi [--raft]

The video is resized to 240 x 320 and sampled at 25 positions; at each position the forward flows of the
neighbouring frame pairs (j = -2..2) give the temporal-stability confidence
    C = exp(-d / (max(|F|, sigma_f) + eps)),  d = deviation of the warped neighbouring flows from F,
and TSF-A appends the mean of C in each of the 9 grid cells to SDMD (99 + 9 values per position).
The clip descriptor used in the paper is the mean and standard deviation over the 25 positions (216 values).
"""
import argparse, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('video')
    ap.add_argument('--raft', action='store_true', help='RAFT-large flow (GPU recommended) instead of Farneback')
    a = ap.parse_args()
    from tsf_paper import extract as E, motion as M
    bb = M.RAFT() if a.raft else M.Farneback()
    frames = E.read_frames(a.video)
    out = E.clip_features(frames, bb, keys=['sdmd_3x3', 'c_k2_s0.5'])
    if out is None:
        sys.exit('video too short')
    sdmd = out['sdmd_3x3'].astype(np.float32)                     # [25 positions, 99]
    conf = out['c_k2_s0.5'].astype(np.float32)                    # [25 positions, 9] cell-mean confidence
    tsfa = np.concatenate([sdmd, conf], 1)                        # [25, 108] TSF-A per position
    clip = np.concatenate([tsfa.mean(0), tsfa.std(0)])            # [216] clip descriptor (mean + std)
    print(f'{len(frames)} frames; SDMD per position {sdmd.shape}, TSF-A per position {tsfa.shape}, clip descriptor {clip.shape}')
    print('mean confidence per grid cell (rows top to bottom):')
    print(np.round(conf.mean(0).reshape(3, 3), 3))
    np.save(os.path.splitext(os.path.basename(a.video))[0] + '_tsfa.npy', clip)


if __name__ == '__main__':
    main()
