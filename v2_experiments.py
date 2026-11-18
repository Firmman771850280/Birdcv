"""Shared B/C/D evaluation, cache replay and optional full reproduction."""
from pathlib import Path
import csv
import hashlib
import json
import time

import cv2
import numpy as np
import torch

from birdcv.data import audit, read_rgb, read_split
from birdcv.deep import DeepDetector, train
from birdcv.hog import HOGDetector, fit
from birdcv.metrics import average_precision, calibrate, operating_points, summarize

METHODS=('HOG + SVM','YOLO11n full','YOLO11n tiles NMS 0.6')
CONDITIONS={'clean':{},'blur_mild':{'kernel':5,'sigma':1.2},
            'blur_strong':{'kernel':11,'sigma':2.5},
            'low_light_mild':{'brightness':.70,'noise_sd':2.5},
            'low_light_strong':{'brightness':.40,'noise_sd':5.0}}


def save_json(path,value):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))


def save_csv(path,rows):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    with Path(path).open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def fingerprint(data,samples,split):
    result=hashlib.sha256()
    for sample in samples:
        for path in [sample.path,Path(data)/'labels'/split/(sample.path.stem+'.txt')]:
            result.update((path.relative_to(data).as_posix()+'\0'+hashlib.sha256(path.read_bytes()).hexdigest()+'\n').encode())
    return result.hexdigest()


def perturb(image,condition,name,seed=9517):
    config=CONDITIONS[condition]
    if 'kernel' in config:
        return cv2.GaussianBlur(image,(config['kernel'],)*2,sigmaX=config['sigma'])
    if 'brightness' in config:
        rng=np.random.default_rng(int.from_bytes(hashlib.sha256(f'{seed}/{name}'.encode()).digest()[:8],'little'))
        return np.clip(config['brightness']*image+rng.normal(0,config['noise_sd'],image.shape),0,255).astype(np.uint8)
    return image


def read_predictions(path,samples,methods=METHODS):
    expected={s.path.name for s in samples};groups={m:{} for m in methods}
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            r=json.loads(line);m,name=r['method'],r['image']
            if m not in groups or name not in expected or name in groups[m]:raise ValueError('Invalid/duplicate cached prediction')
            boxes=np.array(r['boxes_xyxy'],dtype=np.float32).reshape(-1,4);scores=np.array(r['scores'],dtype=np.float32)
            if len(boxes)!=len(scores) or not np.isfinite(boxes).all() or not np.isfinite(scores).all():raise ValueError('Invalid boxes/scores')
            groups[m][name]=(boxes,scores)
    if any(set(group)!=expected for group in groups.values()):raise ValueError('Incomplete prediction coverage')
    return {m:[group[s.path.name] for s in samples] for m,group in groups.items()}


def metric_rows(predictions,samples,thresholds,condition):
    summary=[];per_image=[];curves=[];truth=[s.boxes for s in samples]
    for method,values in predictions.items():
        ap,p,r=average_precision(values,truth);ap75,_,_=average_precision(values,truth,.75)
        counts=operating_points(values,samples,thresholds[method])
        summary.append({'condition':condition,'method':method,'map50':ap,'ap75':ap75,
                        'validation_threshold':thresholds[method] if np.isfinite(thresholds[method]) else None,**summarize(counts)})
        per_image.extend({'condition':condition,'method':method,**row} for row in counts)
        curves.extend({'condition':condition,'method':method,'precision':float(x),'recall':float(y)} for x,y in zip(p,r))
    return summary,per_image,curves


def replay_validation(art,samples,output,thresholds):
    """Check the complete validation evidence before consuming its frozen thresholds."""
    stored=read_csv(Path(art)/'validation/validation.csv')
    methods=tuple(row['method'] for row in stored)
    predictions=read_predictions(Path(art)/'validation/predictions_validation.jsonl',samples,methods)
    calibrated={m:calibrate(p,[s.boxes for s in samples]) for m,p in predictions.items()}
    rows,_,_=metric_rows(predictions,samples,calibrated,'validation')
    for row,old in zip(rows,stored,strict=True):
        for key,value in row.items():
            if key not in ['condition','method'] and value is not None:
                if not np.isclose(value,float(old[key]),atol=1e-8,rtol=1e-6):raise ValueError('Validation evidence mismatch: '+key)
        if row['method'] in thresholds and not np.isclose(calibrated[row['method']],thresholds[row['method']]):
            raise ValueError('Test threshold differs from its validation selection')
    save_csv(Path(output)/'verified_validation.csv',rows)
    print('Recomputed validation AP and F1 thresholds:',len(rows),'configurations.',flush=True)


def replay(art,data,output):
    """Recompute all 15 accuracy rows; retain benchmark times with their provenance."""
    art,output=Path(art),Path(output);output.mkdir(parents=True,exist_ok=True)
    samples=read_split(data,'test');protocol=json.loads((art/'test/test_protocol.json').read_text())
    if fingerprint(data,samples,'test')!=protocol['test_fingerprint']:raise ValueError('Test data differ from the frozen experiment')
    val=read_split(data,'val')
    if fingerprint(data,val,'val')!=protocol['validation_fingerprint']:raise ValueError('Validation data differ from the frozen experiment')
    stored=read_csv(art/'test/test_metrics.csv');all_rows=[];all_curves=[];expected_images={};clean=None
    thresholds={k:(float(v) if v is not None else float('inf')) for k,v in protocol['thresholds'].items()}
    replay_validation(art,val,output,thresholds)
    for condition in CONDITIONS:
        predictions=read_predictions(art/f'test/predictions_{condition}.jsonl',samples)
        rows,images,curves=metric_rows(predictions,samples,thresholds,condition)
        expected_images.update({(r['condition'],r['method'],r['image']):r for r in images})
        for row in rows:
            old=next(r for r in stored if r['condition']==condition and r['method']==row['method'])
            for key,value in row.items():
                if key not in ['method','condition'] and value is not None:
                    if not np.isclose(value,float(old[key]),atol=1e-8,rtol=1e-6):raise ValueError(f'Metric mismatch: {condition}/{row["method"]}/{key}')
            row.update({k:float(old[k]) for k in ['train_seconds','mean_ms','median_ms','p95_ms','inference_seconds']})
            row['timing_source']='Recorded V2 benchmark; not this live machine'
        all_rows.extend(rows);all_curves.extend(curves)
        if condition=='clean':clean=predictions
    # Independently verify operating-point counts and timing aggregation from every image.
    recorded_images=read_csv(art/'test/test_per_image.csv')
    seen=set()
    for record in recorded_images:
        key=(record['condition'],record['method'],record['image'])
        if key in seen or key not in expected_images:raise ValueError('Unexpected/duplicate per-image record')
        seen.add(key)
        for field in ['gt','predicted','tp','fp','fn','small_gt','small_tp']:
            if int(record[field])!=expected_images[key][field]:raise ValueError('Per-image prediction/count disagreement')
    if seen!=set(expected_images):raise ValueError('Incomplete per-image records')
    for row in all_rows:
        group=[r for r in recorded_images if r['method']==row['method'] and r['condition']==row['condition']]
        counts=[{k:int(r[k]) for k in ['gt','predicted','tp','fp','fn','small_gt','small_tp']} for r in group]
        counts_summary=summarize(counts)
        for k,v in counts_summary.items():
            if v is not None and not np.isclose(v,row[k]):raise ValueError('Per-image counts mismatch: '+k)
        durations=np.array([float(r['inference_ms']) for r in group])
        if len(group)!=240:raise ValueError('Wrong number of timing records')
        for k,v in [('mean_ms',durations.mean()),('median_ms',np.median(durations)),('p95_ms',np.quantile(durations,.95)),('inference_seconds',durations.sum()/1000)]:
            if not np.isclose(v,row[k]):raise ValueError('Timing aggregation mismatch')
    save_csv(output/'verified_metrics.csv',all_rows)
    plots(output,all_rows,all_curves)
    print('Recomputed and verified all 15 metric rows and 3,600 per-image timing records.',flush=True)
    return samples,clean,thresholds,protocol


def plots(output,rows,curves):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors=['#718399','#087d77','#d87836']
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.4),layout='constrained')
    for method,color in zip(METHODS,colors):
        curve=[r for r in curves if r['condition']=='clean' and r['method']==method]
        axes[0].plot([r['recall'] for r in curve],[r['precision'] for r in curve],color=color,label=method)
        values=[next(r['map50'] for r in rows if r['method']==method and r['condition']==c) for c in CONDITIONS]
        axes[1].plot(range(5),values,'o-',color=color,label=method)
    axes[0].set(xlabel='Recall',ylabel='Precision',xlim=(0,1),ylim=(0,1.02),title='Clean test: shared 101-point AP50')
    axes[1].set(xlabel='Test condition',ylabel='mAP@0.50',ylim=(0,1),xticks=range(5),xticklabels=['Clean','Mild\nblur','Strong\nblur','Mild\nlow light','Strong\nlow light'],title='Distortions: same frozen checkpoint')
    for ax in axes:ax.grid(axis='y',alpha=.2);ax.legend(fontsize=8,loc='best')
    fig.savefig(Path(output)/'benchmark.png',dpi=170);plt.close(fig)


def live_examples(art,data,output,samples,predictions,thresholds,device,profile):
    from birdcv.visualize import comparison
    output=Path(output)
    counts={m:operating_points(predictions[m],samples,thresholds[m]) for m in METHODS}
    chosen=[];remaining=set(range(len(samples)))
    def choose(name,accept,rank):
        options=[i for i in sorted(remaining) if accept(i)]
        if options:
            index=max(options,key=rank);chosen.append((name,index));remaining.remove(index)
    choose('well_detected_flock',lambda i:counts[METHODS[1]][i]['gt']>=5,
           lambda i:2*counts[METHODS[1]][i]['tp']/max(1,counts[METHODS[1]][i]['gt']+counts[METHODS[1]][i]['predicted']))
    choose('dense_misses',lambda i:counts[METHODS[1]][i]['gt']>=21,lambda i:counts[METHODS[1]][i]['fn'])
    choose('small_bird_gain',lambda i:counts[METHODS[2]][i]['small_tp']>counts[METHODS[1]][i]['small_tp'],lambda i:counts[METHODS[2]][i]['small_tp']-counts[METHODS[1]][i]['small_tp'])
    choose('empty_annotation',lambda i:counts[METHODS[1]][i]['gt']==0,lambda i:sum(counts[m][i]['fp'] for m in METHODS))
    hog=HOGDetector.load(Path(art)/'models/model.npz')
    deep=DeepDetector(Path(art)/'models/best.pt',profile['size'],device,profile['fusion_nms_iou'])
    detectors={METHODS[0]:hog,METHODS[1]:deep.full,METHODS[2]:deep.tiled}
    records=[];files=[]
    for case,index in chosen:
        sample=samples[index];image=read_rgb(sample.path);panels=[]
        for method,detector in detectors.items():
            if device!='cpu' and method!=METHODS[0]:torch.cuda.synchronize()
            start=time.perf_counter();boxes,scores=detector(image)
            if device!='cpu' and method!=METHODS[0]:torch.cuda.synchronize()
            elapsed=time.perf_counter()-start
            keep=scores>=thresholds[method]
            panels.append((method,boxes[keep],scores[keep]))
            point=summarize(operating_points([(boxes,scores)],[sample],thresholds[method]))
            records.append({'case':case,'image':sample.path.name,'method':method,**point,'live_seconds':elapsed})
        file=f'live_{sample.path.stem}.png'
        comparison(image,sample.boxes,panels).save(output/file)
        files.append(file)
    save_csv(output/'live_predictions.csv',records)
    print('LIVE_DEMO_COMPLETE',len(chosen),'images; device=',device,flush=True)
    return files


def full_reproduction(data,art,work,profile,device):
    """Refit both models; all thresholds are recomputed from this run's validation predictions."""
    import random
    from types import SimpleNamespace
    from assets import download
    art,work=Path(art),Path(work);(art/'models').mkdir(parents=True)
    start=time.perf_counter();hog,info=fit(read_split(data,'train'),profile['seed'],profile['hard_images'])
    info.update(seconds=time.perf_counter()-start,seed=profile['seed'],train_images=1369,device='cpu',threads=5)
    np.savez(art/'models/model.npz',weights=hog.weights,bias=hog.bias)
    save_json(art/'training/hog.json',info)
    initial=download('https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt',work/'downloads/yolo11n.pt','0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1')
    args=SimpleNamespace(data=Path(data),output=art/'training/yolo',weights=initial,device=device,threads=5,epochs=profile['epochs'],size=profile['size'],batch=profile['batch'],freeze=None,seed=profile['yolo_seed'],training_overrides=profile['training_overrides'])
    train(args)
    import shutil
    shutil.copy2(art/'training/yolo/fit/weights/best.pt',art/'models/best.pt')
    yinfo=json.loads((art/'training/yolo/training.json').read_text())
    deep=DeepDetector(art/'models/best.pt',profile['size'],device,profile['fusion_nms_iou'])
    detectors={METHODS[0]:hog,METHODS[1]:deep.full,METHODS[2]:deep.tiled}
    val=read_split(data,'val');truths=[s.boxes for s in val];vp={m:[] for m in METHODS}
    for sample in val:
        image=read_rgb(sample.path)
        for m,d in detectors.items():vp[m].append(d(image))
    thresholds={m:calibrate(p,truths) for m,p in vp.items()}
    validation,_,_=metric_rows(vp,val,thresholds,'validation');save_csv(art/'validation/validation.csv',validation)
    save_csv(art/'validation/hog_validation.csv',[r for r in validation if r['method']==METHODS[0]])
    with (art/'validation/predictions_validation.jsonl').open('w',encoding='utf-8') as stream:
        for method,values in vp.items():
            for sample,(boxes,scores) in zip(val,values,strict=True):
                stream.write(json.dumps({'method':method,'image':sample.path.name,'boxes_xyxy':boxes.tolist(),'scores':scores.tolist()},separators=(',',':'))+'\n')
    samples=read_split(data,'test');training={METHODS[0]:info['seconds'],METHODS[1]:yinfo['seconds'],METHODS[2]:yinfo['seconds']}
    summary=[];all_images=[];rng=random.Random(profile['seed'])
    test_dir=art/'test';test_dir.mkdir()
    for condition in CONDITIONS:
        warm=perturb(read_rgb(samples[0].path),condition,samples[0].path.name)
        for d in detectors.values():d(warm);d(warm)
        torch.set_num_threads(5);cv2.setNumThreads(1)
        predictions={m:[] for m in METHODS};times={m:[] for m in METHODS}
        with (test_dir/f'predictions_{condition}.jsonl').open('w',encoding='utf-8') as stream:
            for index,sample in enumerate(samples,1):
                image=perturb(read_rgb(sample.path),condition,sample.path.name)
                for m in rng.sample(list(METHODS),len(METHODS)):
                    if device!='cpu' and m!=METHODS[0]:torch.cuda.synchronize()
                    start=time.perf_counter();boxes,scores=detectors[m](image)
                    if device!='cpu' and m!=METHODS[0]:torch.cuda.synchronize()
                    times[m].append((time.perf_counter()-start)*1000);predictions[m].append((boxes,scores))
                    stream.write(json.dumps({'method':m,'image':sample.path.name,'boxes_xyxy':boxes.tolist(),'scores':scores.tolist()},separators=(',',':'))+'\n')
                if index%60==0:print(condition,index,'/240',flush=True)
        rows,images,_=metric_rows(predictions,samples,thresholds,condition)
        for row in rows:
            durations=np.array(times[row['method']]);row.update(train_seconds=training[row['method']],mean_ms=float(durations.mean()),median_ms=float(np.median(durations)),p95_ms=float(np.quantile(durations,.95)),inference_seconds=float(durations.sum()/1000))
        for index,row in enumerate(images):row['inference_ms']=times[row['method']][index%len(samples)]
        summary.extend(rows);all_images.extend(images)
    save_csv(test_dir/'test_metrics.csv',summary);save_csv(test_dir/'test_per_image.csv',all_images)
    import platform,importlib.metadata
    protocol={'status':'complete','thresholds':{m:(v if np.isfinite(v) else None) for m,v in thresholds.items()},'test_fingerprint':fingerprint(data,samples,'test'),'validation_fingerprint':fingerprint(data,val,'val'),
              'device':str(device),'gpu':torch.cuda.get_device_name(0) if device!='cpu' else None,'platform':platform.platform(),
              'versions':{m:importlib.metadata.version(m) for m in ['torch','torchvision','numpy','opencv-python','ultralytics']},
              'training_seconds':training,'conditions':CONDITIONS,'dataset_audit':audit(data),'selection':'V2 frozen inference settings; operating thresholds calibrated on this new fit only.'}
    save_json(test_dir/'test_protocol.json',protocol);save_json(art/'experiment.json',{'profile':profile,'benchmark':protocol,'origin':'Fresh full reproduction; no previous predictions reused.'})
    return art
