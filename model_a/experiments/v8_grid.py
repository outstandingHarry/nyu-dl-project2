STYLE = 'grid'
"""Training only. Format worked answers for the existing train.csv rows."""
import csv
import json
import re
import time
from pathlib import Path

def target(expression, label):
    values = list(map(int, re.findall(r'\d+', expression)))
    x, y = values[:2]
    lines = []
    if len(values) == 2 and '*' in expression:
        a, b = x - x % 10, x % 10
        lines = [f'{x} = {a} + {b}', f'{a} * {y} = {a*y}',
                 f'{b} * {y} = {b*y}', f'{a*y} + {b*y} = {label}']
    elif len(values) == 3:
        z = values[2]
        if expression.startswith('('):
            lines = [f'{x} - {y} = {x-y}', f'{x-y} * {z} = {label}']
        elif '+' in expression:
            lines = [f'{y} * {z} = {y*z}', f'{x} + {y*z} = {label}']
        else:
            a,b = x - x % 10, x % 10
            c,d = y - y % 10, y % 10
            lines = [f'{a} * {c} = {a*c}', f'{b} * {c} = {b*c}',
                     f'{a*c} + {b*c} = {x*c}', f'{a} * {d} = {a*d}',
                     f'{b} * {d} = {b*d}', f'{a*d} + {b*d} = {x*d}',
                     f'{x*c} + {x*d} = {x*y}', f'{x*y} - {z} = {label}']
    lines = [line.replace(' ', '') for line in lines]
    return '\n'.join(lines + [f'FINAL: {label}'])

def train():
    import torch
    from transformers import set_seed
    from torch.nn import functional as F
    from peft import LoraConfig, get_peft_model
    from baseline import load_base
    from reward import messages
    set_seed(42)
    base,tok,bf16 = load_base()
    model = get_peft_model(base,LoraConfig(task_type='CAUSAL_LM',r=8,lora_alpha=16,
        target_modules=['q_proj','v_proj'],bias='none',lora_dropout=0.0))
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    count = sum(p.numel() for p in params)
    assert count == 540672
    print('Trainable parameters:',count)
    model.config.use_cache=False
    model.train()
    rows = list(csv.DictReader(open('../train.csv')))
    assert len(rows)==1800 and all(r['id'].startswith('train_') for r in rows)
    data=[]
    for row in rows:
        prompt=tok.apply_chat_template(messages(row['expression']),tokenize=True,add_generation_prompt=True)
        answer=tok.encode(target(row['expression'],row['answer']),add_special_tokens=False)+[tok.eos_token_id]
        assert len(answer)<=128, (row['id'],len(answer))
        text = target(row['expression'], row['answer'])
        weights = [0.0]*len(prompt) + [1.0]*len(answer)
        if re.fullmatch(r'\d+ \* \d+ - \d+',row['expression']):
            start_line = text.rfind('\n',0,text.rfind('\n')) + 1
            end_line = text.rfind('\n')
            offsets = tok(text, add_special_tokens=False, return_offsets_mapping=True)['offset_mapping']
            for i,(a,b) in enumerate(offsets):
                if a < end_line and b > start_line:
                    weights[len(prompt)+i]=3.0
            assert 3.0 in weights
        data.append((prompt+answer,[-100]*len(prompt)+answer,weights))
    opt=torch.optim.AdamW(params,lr=5e-5,weight_decay=0.0)
    scaler=torch.amp.GradScaler('cuda',enabled=not bf16)
    start=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    losses=[]
    for epoch in (1,2):
        order=torch.randperm(len(data)).tolist()
        order.sort(key=lambda j: len(data[j][0]) // 24)
        chunks=[order[i:i+8] for i in range(0,len(order),8)]
        order=[j for k in torch.randperm(len(chunks)).tolist() for j in chunks[k]]
        for i in range(0,len(data),8):
            batch=[data[k] for k in order[i:i+8]]
            width=max(len(x) for x,_,_ in batch)
            ids=torch.tensor([x+[tok.pad_token_id]*(width-len(x)) for x,_,_ in batch],device='cuda')
            labels=torch.tensor([y+[-100]*(width-len(y)) for _,y,_ in batch],device='cuda')
            mask=torch.tensor([[1]*len(x)+[0]*(width-len(x)) for x,_,_ in batch],device='cuda')
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16 if bf16 else torch.float16):
                logits=model(input_ids=ids,attention_mask=mask).logits
                weights=torch.tensor([w+[0.0]*(width-len(w)) for _,_,w in batch],device='cuda')
                valid=labels[:,1:] != -100
                token_loss=F.cross_entropy(logits[:,:-1][valid],labels[:,1:][valid],reduction='none')
                selected=weights[:,1:][valid]
                loss=(token_loss*selected).sum()/selected.sum()
                del logits
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite loss')
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params,1.0)
            scaler.step(opt)
            scaler.update()
            losses.append(loss.item())
            if len(losses)%45==0:
                print('Step',len(losses),'loss',round(sum(losses[-45:])/45,5),flush=True)
        folder=Path('sft'+str(epoch))
        model.save_pretrained(folder/'adapter')
        stats=dict(seconds=time.monotonic()-start,gpu=torch.cuda.get_device_name(),
                   trainable_parameters=count,seed=42,epoch=epoch,loss=losses,
                   peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
        (folder/'stats.json').write_text(json.dumps(stats))
if __name__=='__main__':
    train()
