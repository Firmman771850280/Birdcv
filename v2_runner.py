"""Private worker for the integrated, self-contained notebook."""
from pathlib import Path
import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import time


def export_bundle(art,destination,profile,code_signature):
    """Export fitted models and numerical evidence; figures/data are regenerated."""
    import zipfile
    from v2_experiments import save_json
    art,destination=Path(art),Path(destination)
    allowed=[]
    for file in sorted(art.rglob('*')):
        if not file.is_file():continue
        rel=file.relative_to(art)
        if rel.name=='manifest.json':continue
        if rel.parts[0]=='models' and file.suffix in {'.pt','.npz'}:allowed.append(file)
        elif file.suffix in {'.json','.jsonl','.csv','.yaml'} and 'fit' not in rel.parts:allowed.append(file)
    manifest={'schema':2,'signature':code_signature,'profile':profile,
              'files':{f.relative_to(art).as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in allowed},
              'notes':['Frozen fitted models and numeric predictions only.','Raw images/labels are acquired from the assigned dataset.','Benchmark provenance retains the actual generator and hardware versions.']}
    save_json(art/'manifest.json',manifest)
    destination.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(destination,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for file in [art/'manifest.json',*allowed]:archive.write(file,file.relative_to(art).as_posix())
    return {'file':destination.name,'sha256':hashlib.sha256(destination.read_bytes()).hexdigest(),'bytes':destination.stat().st_size,'signature':code_signature}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',type=Path,required=True)
    args=parser.parse_args();config=json.loads(args.config.read_text(encoding='utf-8'))
    root,work=Path(config['root']).resolve(),Path(config['work']).resolve()
    work.mkdir(parents=True,exist_ok=True)
    os.environ.update(YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false',YOLO_CONFIG_DIR=str(work/'config'),MPLCONFIGDIR=str(work/'matplotlib'))
    import cv2,torch
    from assets import find_dataset
    from v2_assets import obtain,signature,verify
    from v2_experiments import audit,full_reproduction,live_examples,replay,save_json
    cv2.setNumThreads(1);torch.set_num_threads(5)
    profile=config['profile'];code_signature=signature(work,profile)
    if any(profile[k]!=value for k,value in [('size',512),('source_nms_iou',.5),('fusion_nms_iou',.6),('tile_fraction',.63)]):
        raise ValueError('The integrated inference protocol fixes size=512, source NMS=0.50, fusion NMS=0.60 and tile fraction=0.63.')
    device='0' if config['prefer_gpu'] and config['worker_device']=='0' and torch.cuda.is_available() else 'cpu'
    print('Live device:',device,flush=True)
    if config['retrain']:
        data=find_dataset(root,work)
        art=work/f'fresh_experiment_{time.time_ns()}'
        full_reproduction(data,art,work,profile,device)
        record=export_bundle(art,art/'retrained_models_and_results.zip',profile,code_signature)
        save_json(art/'export_info.json',record)
        print('Fresh models and results exported separately. The published demo cache was not overwritten.',flush=True)
    else:
        art=obtain(root,work,config['artifact_sha256'],code_signature,config.get('artifact_url',''))
        data=find_dataset(root,work)
    verify(art,code_signature)
    audit_record=audit(data);save_json(work/'dataset_audit.json',audit_record)
    print('Dataset audit passed:',json.dumps(audit_record['splits']),flush=True)
    output=work/'display'/f'run_{time.time_ns()}';output.mkdir(parents=True)
    samples,predictions,thresholds,protocol=replay(art,data,output)
    files=live_examples(art,data,output,samples,predictions,thresholds,device,profile)
    summary={'status':'complete','artifact_directory':str(art),'display_directory':output.relative_to(work).as_posix(),
             'figures':files,'retrained':bool(config['retrain']),'fusion_nms_iou':profile['fusion_nms_iou'],
             'live_device':device,'live_hardware':torch.cuda.get_device_name(0) if device!='cpu' else platform.processor(),
             'live_versions':{p:importlib.metadata.version(p) for p in ['numpy','torch','torchvision','opencv-python','ultralytics']},
             'recorded_benchmark':protocol,'signature':code_signature,'verified_metric_rows':15}
    save_json(work/'last_result.json',summary)
    print('V2_RUN_ALL_COMPLETE: 15 verified metric rows and',len(files),'fresh inference examples.',flush=True)


if __name__=='__main__':main()
