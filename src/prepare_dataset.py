from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from collections import Counter, defaultdict
from io import BytesIO
import random, json, csv, math, re, hashlib, argparse, shutil
from PIL import Image, ImageOps
import yaml

NAMES = ['Hand wash','Do not wash','Machine wash','Machine wash permanent press','Machine wash gentle/delicate','Wash 30 C','Wash 40 C','Wash 50 C','Wash 60 C','Wash 70 C','Wash 95 C','Cold water temperature','Warm water temperature','Hot water temperature','Bleach if needed','Do not bleach','Non-chlorine bleach if needed','Iron / steam','Do not iron','Iron max 110 C','Iron max 180 C','Iron max 200 C','Do not steam','Dry','Do not wring','Do not dry','Dry flat','Dry in shade']
# Values are ORIGINAL lecturer class numbers (1-based), not global YOLO IDs.
MANUAL = {'18323016':[7,16,21,6,20,17], '18323024':[6,16,19,7,22,20,17,1,21],
          '18322017':[15,16,19,27,1,18,20,21,5,4,17,6,7,12]}
ONE_BASED = {'18323008','18323011','18323002','nathan'}
LOCAL_NDJSON={'18323023','18323009','18323014','18323003'}
EXTS={'.jpg','.jpeg','.png','.webp'}
def write_csv(path, rows):
    if not rows: return
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def source_id(name):
    m=re.search(r'183\d{5}',name)
    if m:return m.group()
    if name.startswith('Dataset MLL-'):return 'nathan'
    if name.startswith('Laundry Dataset.'):return '18323022'
    return 'laundry_guide'
def bbox(a):
    a=list(map(float,a))
    if len(a)==4:return a
    if len(a)>=6 and len(a)%2==0:
        x,y=a[::2],a[1::2];return [(min(x)+max(x))/2,(min(y)+max(y))/2,max(x)-min(x),max(y)-min(y)]
    raise ValueError('invalid bbox')
def iou(a,b):
    ax,ay,aw,ah=a;bx,by,bw,bh=b
    inter=max(0,min(ax+aw/2,bx+bw/2)-max(ax-aw/2,bx-bw/2))*max(0,min(ay+ah/2,by+bh/2)-max(ay-ah/2,by-bh/2))
    return inter/max(aw*ah+bw*bh-inter,1e-9)
def prepare(raw,out):
    out.mkdir(parents=True,exist_ok=True)
    for part in ('images','labels'):
        (out/part).mkdir(exist_ok=True)
    rows=[]; issues=[]; mappings=[]; hashes={}
    def issue(group, file, msg):issues.append(dict(source=group,file=file,issue=msg))
    for zp in sorted(raw.glob('*.zip')):
        group=source_id(zp.name)
        with ZipFile(zp) as z:
            files=[x for x in z.namelist() if not x.endswith('/')]
            ims={Path(x).stem:x for x in files if Path(x).suffix.lower() in EXTS and 'bbox' not in Path(x).stem.lower() and 'preview' not in Path(x).stem.lower()}
            texts={Path(x).stem:x for x in files if x.lower().endswith('.txt') and Path(x).stem in ims}
            yn=next((x for x in files if x.endswith('data.yaml')),None)
            nd=sorted([x for x in files if x.endswith('.ndjson')])
            ndrows=[]
            if nd: ndrows=[json.loads(l) for l in z.read(nd[-1]).decode('utf-8-sig',errors='replace').splitlines() if l.strip()]
            meta = ndrows[0].get('class_names',{}) if ndrows else {}
            if group in MANUAL: mp=dict(enumerate(MANUAL[group])); mode='visual audit' if group!='18322017' else 'named YAML + visual audit'
            elif group in ONE_BASED:mp={i:i for i in range(1,29)};mode='original lecturer IDs'
            elif yn:
                names=yaml.safe_load(z.read(yn))['names']; mp={i:int(v) for i,v in enumerate(names)};mode='numeric YAML'
            elif group in LOCAL_NDJSON:mp={int(k):int(v) for k,v in meta.items()};mode='numeric NDJSON'
            else:mp={i:i+1 for i in range(28)};mode='global zero-based' if group!='18323015' else 'ordered named NDJSON'
            for k,v in sorted(mp.items()):mappings.append(dict(source=group,local_id=k,lecturer_id=v,yolo_id=v-1,name=NAMES[v-1],mapping_method=mode))
            ndby={Path(r.get('file','')).stem:r for r in ndrows[1:]}
            for stem,fn in sorted(ims.items()):
                if stem in texts:
                    raw_boxes=[l.replace(',',' ').split() for l in z.read(texts[stem]).decode('utf-8-sig',errors='replace').splitlines() if l.strip()]
                elif stem in ndby:raw_boxes=ndby[stem].get('annotations',{}).get('boxes',[])
                else:issue(group,fn,'unannotated original omitted');continue
                boxes=[];bad=False
                for a in raw_boxes:
                    try:
                        c=mp[int(a[0])]-1
                        x,y,w,h=bbox(a[1:])
                        if w==0 or h==0:issue(group,fn,'zero-area annotation removed');continue
                        if not all(math.isfinite(i) for i in (x,y,w,h)) or not (0<=x<=1 and 0<=y<=1 and 0<w<=1 and 0<h<=1):raise ValueError('out of range')
                        x1,y1=max(0,x-w/2),max(0,y-h/2);x2,y2=min(1,x+w/2),min(1,y+h/2)
                        b=((x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1)
                        if min(b[2:])<=0:raise ValueError('empty box')
                        if len(a)>5:issue(group,fn,'polygon converted to enclosing rectangle')
                        if any(c==oc and iou(b,ob)>.95 for oc,ob in boxes):issue(group,fn,'duplicate box removed');continue
                        boxes.append((c,b))
                    except Exception as e:issue(group,fn,'invalid annotation: '+str(e));bad=True
                if bad or not boxes:issue(group,fn,'image omitted: invalid/empty annotation');continue
                # Near-identical conflicting labels: choose explicit temperature rather than generic wash for known duplicate.
                remove=set()
                for i,(c,b) in enumerate(boxes):
                    for j,(d,e) in enumerate(boxes[:i]):
                        if c!=d and iou(b,e)>.8:
                            if group=='18322017' and {c,d}=={4,11}:
                                remove.add(i if c==4 else j);issue(group,fn,'overlapping generic delicate vs explicit cold: kept cold')
                            else:issue(group,fn,f'conflicting overlap lecturer {c+1}/{d+1}; image omitted');bad=True
                if bad:continue
                boxes=[v for i,v in enumerate(boxes) if i not in remove]
                im=ImageOps.exif_transpose(Image.open(BytesIO(z.read(fn)))).convert('RGB')
                # Exact pixel duplicate, after EXIF orientation.
                key=hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
                if key in hashes:issue(group,fn,'exact duplicate of '+hashes[key]);continue
                name=group+'_'+hashlib.sha1(fn.encode()).hexdigest()[:12]
                hashes[key]=name
                ow,oh=im.size;im.thumbnail((1600,1600),Image.Resampling.LANCZOS)
                im.save(out/'images'/(name+'.jpg'),quality=92)
                (out/'labels'/(name+'.txt')).write_text(''.join(f'{c} '+' '.join(f'{v:.7f}' for v in b)+'\n' for c,b in boxes))
                rows.append(dict(image=name+'.jpg',source=group,archive=zp.name,original=fn,width=im.width,height=im.height,original_width=ow,original_height=oh,boxes=len(boxes),classes=' '.join(map(str,sorted({c for c,b in boxes})))))
    groups=sorted({r['source'] for r in rows}); rng=random.Random(42)
    gc={g:Counter() for g in groups}; gn=Counter()
    for r in rows:
        gn[r['source']]+=1
        for l in (out/'labels'/Path(r['image']).with_suffix('.txt')).read_text().splitlines():gc[r['source']][int(l.split()[0])]+=1
    total=sum(gc.values(),Counter())
    # Search group partitions: 3 held-out sources, then 5 development folds (3-4 sources each).
    best=None
    for _ in range(10000):
        g=groups[:];rng.shuffle(g); parts=[g[:3]]+[g[3+i::5] for i in range(5)]
        counts=[sum((gc[x] for x in part),Counter()) for part in parts]
        score=0
        for c,n in total.items():
            ng=sum(bool(gc[x][c]) for x in groups)
            if counts[0][c] and not sum(k[c] for k in counts[1:]):score+=1000
            if ng>=3 and not counts[0][c]:score+=3
            if ng>=2:
                score+=12*sum(1 for k in counts[1:] if k[c] and not sum(q[c] for q in counts[1:]) - k[c])
            score+=sum(abs(k[c]-n/6)/max(n,1) for k in counts)
        score+=sum(abs(sum(gn[x] for x in p)-len(rows)/6)/len(rows)*12 for p in parts)
        if best is None or score<best[0]:best=(score,parts)
    parts=best[1];assignment={g:i-1 for i,p in enumerate(parts) for g in p}
    for r in rows:r['fold']=assignment[r['source']];r['split']='test' if r['fold']==-1 else 'val' if r['fold']==0 else 'train'
    write_csv(out/'manifest.csv',rows);write_csv(out/'audit_issues.csv',issues);write_csv(out/'source_mapping.csv',mappings)
    write_csv(out/'class_mapping.csv',[dict(lecturer_id=i+1,yolo_id=i,name=n) for i,n in enumerate(NAMES)])
    write_csv(out/'class_counts.csv',[dict(yolo_id=i,lecturer_id=i+1,name=n,boxes=total[i],sources=sum(bool(gc[g][i]) for g in groups),train=sum(gc[g][i] for g in groups if assignment[g]>0),val=sum(gc[g][i] for g in groups if assignment[g]==0),test=sum(gc[g][i] for g in groups if assignment[g]==-1)) for i,n in enumerate(NAMES)])
    summary=dict(images=len(rows),objects=sum(total.values()),sources=len(groups),splits=dict(Counter(r['split'] for r in rows)),folds={str(i):dict(images=sum(r['fold']==i for r in rows),sources=[g for g in groups if assignment[g]==i]) for i in range(-1,5)},observed_classes=len(total),issue_count=len(issues))
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    # YOLO folder layout using file lists that are recalculated in training by absolute path.
    (out/'data.yaml').write_text(yaml.safe_dump(dict(path='.',train='train.txt',val='val.txt',test='test.txt',names=dict(enumerate(NAMES))),sort_keys=False))
    for split in ('train','val','test'):
        (out/(split+'.txt')).write_text(''.join('./images/'+r['image']+'\n' for r in rows if r['split']==split))
    print(json.dumps(summary,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('out',type=Path);a=p.parse_args();prepare(a.raw,a.out)

