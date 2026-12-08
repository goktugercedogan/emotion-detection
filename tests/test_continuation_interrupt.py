"""Exercise actual continuation process cleanup without GPU or training data."""
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest


class ContinuationInterruptTest(unittest.TestCase):
    def test_kernel_interrupt_stops_helper_and_training_child(self):
        source = (Path(__file__).resolve().parents[1] / 'analysis/colab_continuation_with_repetitions.py').read_text()
        block = source[source.index('import signal\nworker='):source.index("pipeline.run(['08'])")]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            helper = root / 'fake_helper.py'
            helper.write_text('''import os,subprocess,sys,time
from pathlib import Path
root=Path(__file__).parent
lock=root/'owned.lock'
lock.write_text(str(os.getpid()))
child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(300)'])
(root/'pids').write_text(str(os.getpid())+' '+str(child.pid))
try:
    while True: time.sleep(1)
finally:
    child.wait(timeout=10)
    lock.unlink()
''')
            prefix = ('import os,sys,subprocess\nfrom pathlib import Path\n'
                      f'SOURCE=ROOT=Path({str(root)!r})\nhelper=Path({str(helper)!r})\n')
            controller = subprocess.Popen([sys.executable, '-c', prefix + block],
                                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                          start_new_session=True)
            pids = []
            try:
                deadline = time.monotonic() + 10
                while not (root / 'pids').exists() and time.monotonic() < deadline:
                    time.sleep(.05)
                self.assertTrue((root / 'pids').exists(), 'Helper did not start')
                pids = [int(p) for p in (root / 'pids').read_text().split()]
                self.assertTrue((root / 'owned.lock').exists())
                os.kill(controller.pid, signal.SIGINT)
                self.assertNotEqual(controller.wait(timeout=15), 0)
                self.assertFalse((root / 'owned.lock').exists(), 'Helper did not release its lock')
                for pid in pids:
                    with self.assertRaises(ProcessLookupError):
                        os.kill(pid, 0)
            finally:
                if controller.poll() is None:
                    controller.kill()
                    controller.wait()
                for pid in pids:
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass


if __name__ == '__main__':
    unittest.main()
