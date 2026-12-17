"""Read-only inventory and explicit quarantine of reviewed generated artifacts.
No recursive delete. Quarantine remains repo-local and consumes disk until a
separate manual deletion of the reviewed quarantine is explicitly chosen.
"""
import argparse,csv,json,os,stat,time,uuid
from pathlib import Path
from .io_utils import sha,dump,load,identity

PROTECTED=('rune_v227','rune_v226','rune_v225','rune_v224','rune_v223','rune_v23','rune_v182','rune_precompensation_v182','rune_direct_illumination_v191','rune_native_runs')
def classify(rel):
    parts=rel.parts;name=rel.name
    if any(x in ('.git','rune_studio_backups','node_modules','.venv') for x in parts):return 'protected_or_skipped'
    if parts[0]=='build' and len(parts)>1 and any(parts[1].startswith(x) for x in PROTECTED):return 'protected_milestone'
    if parts[:2]==('apps','data'):return 'protected_projects'
    if '__pycache__' in parts and name.endswith(('.pyc','.nbc','.nbi')) or name=='.DS_Store':return 'regenerable_cache'
    if parts[0]=='build' and len(parts)>2 and parts[1].startswith('rune_') and rel.suffix in ('.npz','.npy','.png','.log','.csv','.json','.txt','.zip'):return 'review_historical_output'
    if parts[0]=='build':return 'review_build_dependency'
    return 'retain_source_or_unknown'

def walk(root):
    for base,dirs,files in os.walk(root,followlinks=False):
        dirs[:]=[d for d in dirs if d not in ('.git','rune_studio_backups','node_modules','.venv') and not (Path(base)/d).is_symlink()]
        for name in files:
            p=Path(base)/name
            if p.is_symlink() or not p.is_file():continue
            rel=p.relative_to(root);st=p.stat();yield rel,st.st_size,st.st_mtime_ns,classify(rel)

def safe(root,rel):
    q=Path(rel)
    if q.is_absolute() or '..' in q.parts or not q.parts:raise ValueError('Invalid path')
    p=root/q
    if p.resolve()!=p or not p.is_file() or p.is_symlink():raise ValueError('Unsafe/missing path '+rel)
    if classify(q) not in ('regenerable_cache','review_historical_output'):raise ValueError('Protected or non-generated path '+rel)
    return p

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path.cwd());sub=ap.add_subparsers(dest='action',required=True);a=sub.add_parser('inventory');a.add_argument('--out',type=Path,required=True);a=sub.add_parser('plan');a.add_argument('--selected',type=Path,required=True,help='UTF-8 newline-separated relative file paths selected after dependency review');a.add_argument('--out',type=Path,required=True);a=sub.add_parser('quarantine');a.add_argument('--plan',type=Path,required=True);a.add_argument('--confirm',required=True);a.add_argument('--all-runs-stopped',action='store_true');args=ap.parse_args();root=args.root.resolve()
    if not (root/'apps').is_dir() or not (root/'build').is_dir():raise ValueError('Choose caustics directory')
    if args.action=='inventory':
        out=args.out.resolve();out.parent.mkdir(parents=True,exist_ok=True);totals={};classes={}
        with out.open('x',newline='') as f:
            w=csv.writer(f);w.writerow(['relative_path','size_bytes','mtime_ns','classification'])
            for rel,size,mt,cls in walk(root):
                w.writerow([str(rel),size,mt,cls]);key='/'.join(rel.parts[:2] if rel.parts[0]=='build' else rel.parts[:1]);totals[key]=totals.get(key,0)+size;classes[cls]=classes.get(cls,0)+size
        dump(out.with_suffix('.summary.json'),dict(root=str(root),directory_bytes=totals,class_bytes=classes,excluded=['.git','rune_studio_backups','node_modules','.venv'],note='Classification is a review aid, not proof of dependency freedom.'))
        print(out);return
    if args.action=='plan':
        paths=[x.strip() for x in args.selected.read_text().splitlines() if x.strip() and not x.lstrip().startswith('#')];rows=[]
        for rel in dict.fromkeys(paths):
            p=safe(root,rel);rows.append(dict(path=str(p.relative_to(root)),bytes=p.stat().st_size,sha256=sha(p)))
        if not rows:raise ValueError('No files selected')
        spec=dict(root=str(root),files=rows,total_bytes=sum(x['bytes'] for x in rows));spec['confirmation']=identity(spec)[:16];out=args.out.resolve()
        if out.exists():raise FileExistsError(out)
        dump(out,spec);print('Review this plan:',out,'confirmation:',spec['confirmation']);return
    plan=load(args.plan);confirm=plan.pop('confirmation')
    if confirm!=identity(plan)[:16]:raise ValueError('Plan integrity failure')
    if args.confirm!=confirm or str(root)!=plan['root'] or not args.all_runs_stopped:raise ValueError('Explicit matching confirmation and all-runs-stopped required')
    # Verify all selected files before first move. No traversal, protected paths,
    # source files, active or milestone directories. Refuse native worker lock.
    import fcntl
    # Hold both locks through quarantine, preventing a new native run from starting.
    from contextlib import ExitStack
    locks=ExitStack()
    for lock in (root/'build/rune_native_runs/.executor.lock',root/'apps/data/projects/.native_executor.lock'):
        if lock.parent.is_dir():
            f=locks.enter_context(lock.open('a+'))
            try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:locks.close();raise ValueError('Native worker active')
    verified=[]
    for x in plan['files']:
        p=safe(root,x['path'])
        if p.stat().st_size!=x['bytes'] or sha(p)!=x['sha256']:raise ValueError('File changed '+x['path'])
        verified.append((p,x))
    dest=root/'rune_studio_backups'/('quarantine_'+time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6]);dest.mkdir(parents=True)
    dump(dest/'manifest.json',dict(plan,confirmation=confirm));moved=[]
    try:
        for p,x in verified:
            q=dest/'files'/x['path'];q.parent.mkdir(parents=True,exist_ok=True);os.rename(p,q);moved.append(x['path']);dump(dest/'moved.json',moved)
    except BaseException:
        print('Partial quarantine; manifest and moved.json preserved:',dest);raise
    locks.close()
    print('Quarantined (no disk space freed yet):',dest)
if __name__=='__main__':main()
