"""Write a flat zip of predicted masks for a Synapse submission and verify it.

The mask folder must contain exactly <n> files, all <case>.nii.gz (no subfolders, no other files). The zip is written
to a temporary name, re-read (CRC of every entry, entry list equal to the masks) and only then renamed.
Usage: python make_synapse_zip.py <mask folder> <zip path> <expected number of masks>
Exit code 1 on any problem.
"""
import os
import sys
import zipfile


def main():
    folder, zip_path, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
    content = sorted(os.listdir(folder))
    masks = [f for f in content if f.endswith('.nii.gz') and os.path.isfile(os.path.join(folder, f))]
    if len(masks) != n or masks != content:
        print(f'ZIP_FAILED: {folder} holds {len(content)} entries ({len(masks)} masks), expected {n} masks only')
        sys.exit(1)
    tmp = zip_path + '.tmp'
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in masks:
            z.write(os.path.join(folder, f), arcname=f)
    with zipfile.ZipFile(tmp) as z:
        bad = z.testzip()
        if bad is not None or sorted(z.namelist()) != masks:
            print(f'ZIP_FAILED: corrupted entry {bad} or entry list differs from the masks')
            sys.exit(1)
    os.replace(tmp, zip_path)
    print(f'Synapse zip: {zip_path} ({len(masks)} masks, {os.path.getsize(zip_path) / 2 ** 20:.1f} MiB)')


if __name__ == '__main__':
    main()
