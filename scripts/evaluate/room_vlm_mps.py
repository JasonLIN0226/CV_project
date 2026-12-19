"""Causal, stateless, offline SmolVLM baseline on the Mac's MPS device."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
import transformers
from transformers import AutoProcessor, AutoModelForImageTextToText

REVISION = '7b375e1b73b11138ff12fe22c8f2822d8fe03467'
MODEL = 'HuggingFaceTB/SmolVLM2-500M-Video-Instruct'
PROMPT = """You are a memory controller. A robot will restore the original {state} of a requested fixture after a reset. The command will be one of {commands}. Remember visual evidence from before the reset.
Top row left to right: saved view A, saved view B, incoming view C. Their visited sites are {prior}.
Bottom row left to right: four recent views still available. Their visited sites are {recent}. X means transit.
Requested site: {goal}.
Delete exactly one of A, B, C to leave the two most useful views. Reply only with the letter of the view to DELETE."""
TASKS = {'open':('open or closed state','open or close'), 'switch':('on or off state','turn on or turn off')}


def render(frames, view, clock, memory, task, goal):
    assert len(frames) == len(view) == clock+1
    assert len(memory) == 2 and memory[0] < memory[1] < clock-4
    assert goal is None or (clock==14 and goal in range(3))
    ids = [*memory, clock-4, *range(clock-3,clock+1)]
    sites = ['X' if view[i] == -1 else str(view[i]//2+1) for i in ids]
    image = Image.new('RGB',(512,512),(240,240,240))
    for j,ix in enumerate(ids):
        xy = (64+j*128,106) if j<3 else ((j-3)*128,274)
        image.paste(Image.fromarray(frames[ix]).resize((128,128)),xy)
    state, commands = TASKS[task]
    return image, PROMPT.format(state=state,commands=commands,prior=', '.join(sites[:3]),
        recent=', '.join(sites[3:]),goal='unknown' if goal is None else goal+1)


def infer(model, proc, choices, batch):
    imgs, texts = zip(*batch)
    texts = [proc.apply_chat_template([dict(role='user',content=[
        dict(type='image'),dict(type='text',text=text)])],add_generation_prompt=True,tokenize=False)
        for text in texts]
    tokens = proc(text=texts,images=[[img] for img in imgs],padding=True,return_tensors='pt')
    length = tokens.attention_mask.sum(1).tolist()
    assert (tokens.input_ids==model.config.image_token_id).sum(1).tolist() == [64]*len(texts)
    ids = tokens.to('mps',dtype=torch.float16)
    scores = model(**ids, use_cache=False,logits_to_keep=1).logits[:,-1,choices].float().cpu()
    if not torch.isfinite(scores).all():
        raise FloatingPointError('nonfinite logits')
    return scores.argmax(-1).tolist(), length


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=Path('runs/roadmap_20261212/vlm'))
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--blind-last',action='store_true',
                   help='Finish each shared trajectory without seeing the final request')
    args=p.parse_args()
    cache = Path.home()/'.cache/huggingface/hub'/('models--'+MODEL.replace('/','--'))/'snapshots'/REVISION
    data = args.out/'observations.npz'
    fingerprint = hashlib.sha256(data.read_bytes()).hexdigest()
    assert fingerprint == json.loads((args.out/'export.json').read_text())['sha256']
    pack = np.load(data)
    start=time.perf_counter()
    proc = AutoProcessor.from_pretrained(cache,local_files_only=True)
    proc.tokenizer.padding_side='left'
    proc.image_processor.do_image_splitting=False
    proc.image_processor.size={'longest_edge':512}
    choices = [proc.tokenizer.encode(s,add_special_tokens=False) for s in 'ABC']
    assert list(map(len,choices)) == [1,1,1]
    choices = [ids[0] for ids in choices]
    model=AutoModelForImageTextToText.from_pretrained(cache,dtype=torch.float16,attn_implementation='eager',
                                                     local_files_only=True).to('mps').eval()
    torch.mps.synchronize()
    load=time.perf_counter()-start
    for task in TASKS:
        frames,views = pack[task+'_rgb'],pack[task+'_view']
        original=args.out/f'{task}-actions.json'
        path=args.out/f'{task}-blind.json' if args.blind_last else original
        if not args.smoke and path.exists():
            raise FileExistsError(path)
        rows=np.arange(720)
        memory=np.tile([0,1],(720,1))
        results=dict(task=task,model=MODEL,revision=REVISION,export=fingerprint,torch=torch.__version__,
            transformers=transformers.__version__,prompt=PROMPT,substitutions={k:list(v) for k,v in TASKS.items()},choices=choices,
            device='mps',precision='float16',load_s=load,clocks=[],actions=[],batches=[],marginal_api_usd=0)
        if args.blind_last:
            old = json.loads(original.read_text())
            for key in ('model','revision','export','torch','transformers','prompt','substitutions','choices',
                        'device','precision','task'):
                assert old[key] == results[key], key
            assert old['clocks']==list(range(6,15))
            results.update(reused=hashlib.sha256(original.read_bytes()).hexdigest(),
                           batches=[b for b in old['batches'] if b['clock']<14])
        results['goal_at_final_write']=not args.blind_last
        for clock in range(6,15):
            reveal=clock==14 and not args.blind_last
            which=rows if reveal else rows[::3]
            reuse=args.blind_last and clock<14
            acts=[]
            for j in range(0,0 if reuse else len(which),args.batch):
                start=time.perf_counter()
                batch=[render(frames[i//3,:clock+1],views[i//3,:clock+1],clock,memory[i],task,
                              int(i%3) if reveal else None) for i in which[j:j+args.batch]]
                action,length=infer(model,proc,choices,batch)
                elapsed=time.perf_counter()-start
                if args.smoke:
                    print('Finite single-token decisions',len(action),'length',length,'seconds',elapsed)
                    single,_ = infer(model,proc,choices,batch[:1])
                    assert single == action[:1]
                    return
                results['batches'].append(dict(clock=clock,tokens=length,seconds=elapsed))
                acts.extend(action)
            drops=np.array(old['actions'][clock-6]) if reuse else np.array(acts) if reveal else np.repeat(acts,3)
            if not reveal:
                for off in (1,2):
                    np.testing.assert_array_equal(drops[::3],drops[off::3])
            pool=np.column_stack([memory,np.full(720,clock-4)])
            memory=pool[np.arange(3)[None,:]!=drops[:,None]].reshape(-1,2)
            results['clocks'].append(clock)
            results['actions'].append(drops.tolist())
            print(task,clock,len(which),'decisions',len(results['batches']),'batches',
                  round(sum(row['seconds'] for row in results['batches']),2),'s',flush=True)
        path.write_text(json.dumps(results,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
