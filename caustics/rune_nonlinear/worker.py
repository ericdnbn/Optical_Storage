"""Local executor entrypoint. Portable job folders, no UI or provider dependency."""
import argparse,fcntl,os,traceback
from pathlib import Path
from .run import run
from .io_utils import dump

def main():
    ap=argparse.ArgumentParser();ap.add_argument('run_dir',type=Path);ap.add_argument('--resume',action='store_true');a=ap.parse_args();p=a.run_dir.resolve()
    with (p/'worker.lock').open('a+') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit('Run already active')
        # A single worker at a time for a local execution root.
        with (p.parent/'.executor.lock').open('a+') as g:
            try:fcntl.flock(g,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                dump(p/'worker.json',dict(status='blocked',reason='another native worker is active'));return
            dump(p/'worker.json',dict(status='running',pid=os.getpid()))
            try:
                run(p,resume=a.resume);dump(p/'worker.json',dict(status='finished'))
            except BaseException as e:
                dump(p/'worker.json',dict(status='interrupted' if isinstance(e,KeyboardInterrupt) else 'error',error=str(e)));traceback.print_exc();raise
if __name__=='__main__':main()
