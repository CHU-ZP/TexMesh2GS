"""SH0 PLY layout and source hashing."""
import hashlib
import json
from pathlib import Path
import numpy as np

ATTRIBUTES = ['x', 'y', 'z', 'nx', 'ny', 'nz', 'f_dc_0', 'f_dc_1', 'f_dc_2',
              'opacity', 'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3']
DTYPE = np.dtype([(key, '<f4') for key in ATTRIBUTES])
SH_C0 = 0.28209479177387814

def ply_header(count: int) -> bytes:
    return ('ply\nformat binary_little_endian 1.0\n' + f'element vertex {count}\n' +
              ''.join(f'property float {key}\n' for key in ATTRIBUTES) + 'end_header\n').encode('ascii')


def _write_ply_header(path: Path, count: int) -> np.memmap:
    header = ply_header(count)
    with path.open('wb') as stream:
        stream.write(header)
        stream.truncate(len(header) + count * DTYPE.itemsize)
    return np.memmap(path, mode='r+', dtype=DTYPE, offset=len(header), shape=(count,))


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def print_json(value):
    """Keep redirected CLI output valid JSON even on a legacy Windows code page."""
    try:
        print(json.dumps(value, indent=2, ensure_ascii=False))
    except UnicodeEncodeError:
        print(json.dumps(value, indent=2, ensure_ascii=True))
