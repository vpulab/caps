"""Check the outcome of tests/self_continue_test.sbatch once its chain has ended.

Expected: link 1 and link 2 were signalled before their time limit, stopped cleanly after an epoch (trainer exit 3)
and saved checkpoint_latest; link 2 resumed exactly at the epoch after the last one completed by link 1; link 3
refused to run (MAX_LINKS=2); no link reported a failure; checkpoint_latest loads and points to the epoch after the
last completed one. Second chain (3-epoch trainer): its only link finished the training and the final validation,
cancelled its queued next link and ran ON_FINISH exactly once.
Usage: python check_self_continue.py <work folder of the test>
"""
import glob
import os
import re
import sys

import torch


def main():
    w = sys.argv[1]
    tf = os.path.join(w, 'test_trainer.txt')
    tt = open(tf).read().strip() if os.path.isfile(tf) else 'nnUNetTrainerMRCT_L1_TumorL1'
    fold = glob.glob(f'{w}/data/synthesis/results/Dataset990_*/{tt}__nnResUNetPlans__3d_fullres/fold_0')
    assert len(fold) == 1, f'results folder not found under {w}/data'
    fold = fold[0]
    links = {}
    for f in glob.glob(f'{w}/logs/caps_train_*.log'):
        txt = open(f).read()
        m = re.search(r'\(link (\d+)\)', txt)
        assert m, f'no link number in {f}'
        links[int(m.group(1))] = txt
    assert sorted(links) == [1, 2, 3], f'links found: {sorted(links)}'
    for i in (1, 2):
        t = links[i]
        assert 'time limit near' in t, f'link {i} was not signalled'
        assert 'stopped before the time limit (exit 3)' in t, f'link {i} did not stop cleanly:\n{t[-1500:]}'
        assert 'next link queued' in t and 'training failed with exit code' not in t, f'link {i}: no next link or a failure'
    assert 'exceeds MAX_LINKS=2' in links[3], 'link 3 did not stop the chain'

    stops = []
    for f in sorted(glob.glob(f'{fold}/training_log_*.txt')):
        txt = open(f).read()
        m = re.search(r'checkpoint_latest saved after epoch (\d+); the next job resumes at epoch (\d+)', txt)
        epochs = [int(e) for e in re.findall(r': Epoch (\d+) *$', txt, flags=re.M)]
        stops.append((epochs, m))
    assert len(stops) == 2 and all(m for _, m in stops), f'expected 2 training logs with a clean stop, got {len(stops)}'
    (ep1, m1), (ep2, m2) = stops
    last1, next1 = int(m1.group(1)), int(m1.group(2))
    assert ep1[0] == 0 and ep1[-1] == last1 and next1 == last1 + 1, (ep1, last1, next1)
    assert ep2[0] == next1, f'link 2 resumed at epoch {ep2[0]}, expected {next1}'
    ck = torch.load(f'{fold}/checkpoint_latest.pth', map_location='cpu', weights_only=False)
    assert ck['current_epoch'] == int(m2.group(2)), (ck['current_epoch'], m2.group(2))
    assert not glob.glob(f'{fold}/*.tmp'), 'temporary checkpoint left behind'
    fin = glob.glob(f'{w}/logs_finish/caps_train_*.log')
    assert len(fin) == 1, f'second chain: expected 1 link log, found {len(fin)} (the queued link should be cancelled)'
    t = open(fin[0]).read()
    for s in ('training finished', 'queued link', 'cancelled', 'training complete: running'):
        assert s in t, f'second chain: "{s}" missing:\n{t[-1500:]}'
    marker = open(f'{w}/on_finish_marker.txt').read().strip().splitlines()
    assert len(marker) == 1 and marker[0].startswith('ON_FINISH ran'), marker
    f3 = glob.glob(f'{w}/data/synthesis/results/Dataset990_*/{tt}_3epochs__nnResUNetPlans__3d_fullres/fold_0')
    assert f3 and os.path.isfile(f'{f3[0]}/checkpoint_final.pth') and os.path.isfile(f'{f3[0]}/validation/summary.json')
    print(f'SELF_CONTINUE_OK: link 1 epochs 0-{last1}, link 2 epochs {ep2[0]}-{ep2[-1]}, '
          f'checkpoint_latest -> epoch {ck["current_epoch"]}, link 3 stopped by MAX_LINKS; '
          f'second chain finished in one link, next link cancelled, ON_FINISH ran once')


if __name__ == '__main__':
    main()
