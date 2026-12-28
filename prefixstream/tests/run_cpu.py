"""Run as a standalone python -B script, never inside a ComfyUI process."""
if __name__ == '__main__':
    import contextlib
    import os
    import sys
    import tempfile
    import unittest
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    sys.path[:0] = [str(root), str(root.parent)]
    sys.modules.update(server=None, folder_paths=None, comfy=None)
    with tempfile.TemporaryDirectory(dir=root) as temp, contextlib.chdir(temp):
        tempfile.tempdir = os.environ['TEMP'] = os.environ['TMP'] = temp
        import torch
        torch.set_num_threads(2)
        suite = unittest.defaultTestLoader.discover(str(root / 'tests'))
        result = unittest.TextTestRunner().run(suite)
    sys.exit(not result.wasSuccessful())
