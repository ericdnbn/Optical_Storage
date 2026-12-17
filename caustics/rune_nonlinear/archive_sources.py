"""Archive current local source lineage, without touching any original files."""
import argparse,os,time,zipfile,json
from pathlib import Path
from .io_utils import sha

EXT={'.py','.sh','.cpp','.cc','.c','.hpp','.h','.cmake','.md','.txt','.json','.toml','.yaml','.yml','.ts','.tsx','.js','.css','.html','.zip','.npz'}
SKIP={'.git','node_modules','__pycache__','rune_studio_backups','.venv','dist','build','.env','data'}
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path.cwd());ap.add_argument('--downloads',type=Path,default=Path.home()/'Downloads');a=ap.parse_args();root=a.root.resolve()
    if not (root/'apps/api/main.py').exists():raise ValueError('Not caustics')
    dst=root/'rune_studio_backups'/('local_source_lineage_'+time.strftime('%Y%m%d_%H%M%S')+'.zip');dst.parent.mkdir(exist_ok=True);entries=[]
    def collect(base,prefix):
        if base.is_file() and not base.is_symlink():entries.append((base,prefix));return
        for d,dirs,files in os.walk(base,followlinks=False):
            dirs[:]=[x for x in dirs if x not in SKIP and not (Path(d)/x).is_symlink()]
            for name in files:
                p=Path(d)/name
                if not p.is_symlink() and (p.suffix.lower() in EXT or name in ('CMakeLists.txt','Makefile','.gitignore')):entries.append((p,prefix+'/'+str(p.relative_to(base))))
    collect(root,'caustics')
    for p in a.downloads.glob('rune_v*'):
        # Only source-looking, lower-case rune_v* names, not large uppercase result ZIPs.
        if p.is_dir() and not p.is_symlink() or p.is_file() and p.suffix in ('.py','.zip'):collect(p,'downloads/'+p.name)
    for p in a.downloads.glob('test_v*.py'):collect(p,'downloads/'+p.name)
    rec=[]
    with zipfile.ZipFile(dst,'x',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p,name in entries:
            h=sha(p);z.write(p,name)
            if sha(p)!=h:raise IOError('Source changed during archive: '+str(p))
            rec.append(dict(path=name,bytes=p.stat().st_size,sha256=h))
        z.writestr('manifest.json',json.dumps(rec,indent=2))
    with zipfile.ZipFile(dst) as z:
        if z.testzip() is not None:raise IOError('Archive verification failed')
    print(dst,'files:',len(rec),'bytes:',dst.stat().st_size)
if __name__=='__main__':main()
