# Developed with OpenAI Codex. Parser from NYU ECE-GY 7123 starter kit.
import torch, pandas as pd, time, shutil, sys, random
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, set_seed
from peft import LoraConfig, get_peft_model, PeftModel
from reward import parse_answer, INVALID
from pathlib import Path
import torch.nn.functional as F

set_seed(7123)
start=time.time()
print(torch.cuda.get_device_name(),torch.__version__)
name='Qwen/Qwen2.5-0.5B-Instruct'
dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
tok=AutoTokenizer.from_pretrained(name,padding_side='left')
base=AutoModelForCausalLM.from_pretrained(name,torch_dtype=dtype).cuda()
def inputs(rows):
    prompts=[tok.apply_chat_template([dict(role='user',content=f'Calculate {x} using standard order of operations. Show each operation on a separate line. For two-digit multipliers split tens and ones. End with FINAL: followed by the integer result.')],tokenize=False,add_generation_prompt=True) for x in rows.expression]
    return tok(prompts,padding=True,add_special_tokens=False,return_tensors='pt').to('cuda')

@torch.no_grad()
def generate(rows,g=1):
    x=inputs(rows)
    cfg=GenerationConfig(do_sample=g>1,num_return_sequences=g,max_new_tokens=88,
        pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id,top_k=0 if g>1 else 50)
    ids=model.eval().generate(**x,generation_config=cfg)
    y=ids[:,x.input_ids.size(1):]
    return ids,y,tok.batch_decode(y,skip_special_tokens=True)

def predict(rows):
    texts=[]
    for i in range(0,len(rows),64):
        texts.extend(generate(rows.iloc[i:i+64])[2])
    return rows.assign(output=texts,prediction=list(map(parse_answer,texts)))

def submit():
    test=pd.read_csv('test.csv')
    sample=pd.read_csv('sample_submission.csv')
    assert len(test)==600 and test.id.is_unique and test.id.equals(sample.id)
    result=predict(test)
    result.to_csv('test_outputs.csv',index=False)
    sample['answer']=result.prediction
    assert sample.columns.tolist()==['id','answer'] and sample.answer.ne(INVALID).any()
    sample.to_csv('submission.csv',index=False)
    assert pd.read_csv('submission.csv').equals(sample)
    print('Verified',len(sample),'rows, invalid:',sample.answer.eq(INVALID).sum())

if '--infer' in sys.argv:
    model=PeftModel.from_pretrained(base,'adapter')
    submit()
    sys.exit()

import re
def worked(row):
    # Only annotated training rows. No inference calls and no new examples.
    assert row.id.startswith('train_')
    x=row.expression
    nums=list(map(int,re.findall(r'\d+',x)))
    ans=int(row.answer)
    if len(nums)==2:
        trace=f'{x} = {ans}'
    else:
        a,b,c=nums
        if '(' in x:
            t=a-b
            trace=f'{a} - {b} = {t}\n{t} * {c} = {ans}'
            assert t*c==ans
        elif '+' in x:
            t=b*c
            trace=f'{b} * {c} = {t}\n{a} + {t} = {ans}'
            assert a+t==ans
        else:
            h,l=divmod(b,10)
            p,q=a*h,a*l
            t=p*10+q
            trace=f'{a} * {h} = {p}\n{a} * {l} = {q}\n{p}0 + {q} = {t}\n{t} - {c} = {ans}'
            assert t-c==ans
    return trace+f'\nFINAL: {ans}'

train=pd.read_csv('train.csv')
val=pd.read_csv('validation.csv')
scores=[]
def evaluate(stage):
    result=predict(val)
    correct=result.answer.eq(result.prediction)
    metrics=dict(stage=stage,overall=correct.mean(),**correct.groupby(result.difficulty).mean().to_dict())
    print(metrics,round(time.time()-start),'seconds',flush=True)
    scores.append(metrics)
    pd.DataFrame(scores).to_csv('scores.csv',index=False)
    result.to_csv(stage+'.csv',index=False)
    return metrics['overall']

model=base
evaluate('base')
model=get_peft_model(base,LoraConfig(task_type='CAUSAL_LM',r=10,lora_alpha=20,
    target_modules=['q_proj','k_proj','v_proj'],lora_dropout=0.0))
params=[p for p in model.parameters() if p.requires_grad]
count=sum(p.numel() for p in params)
print('Trainable',count)
assert count<=1000000

def logps(ids,y):
    mask=ids.ne(tok.pad_token_id).long()
    pos=(mask.cumsum(-1)-1).clamp_min(0)
    z=model(input_ids=ids,attention_mask=mask,position_ids=pos,use_cache=False,
            logits_to_keep=y.size(1)+1).logits[:,:-1].float()
    return -F.cross_entropy(z.flatten(0,1),y.reshape(-1),reduction='none').view_as(y)

def update(loss):
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
    opt.step()

opt=torch.optim.AdamW(params,lr=0.0001)
best=-1
for epoch in range(6):
    data=train.sample(frac=1,random_state=epoch)
    model.train()
    for i in range(0,len(data),32):
        rows=data.iloc[i:i+32]
        x=inputs(rows).input_ids
        targets=[tok.encode(worked(row),add_special_tokens=False)+[tok.eos_token_id] for row in rows.itertuples()]
        y=torch.nn.utils.rnn.pad_sequence([torch.tensor(t) for t in targets],batch_first=True,padding_value=tok.pad_token_id).cuda()
        mask=y.ne(tok.pad_token_id)
        update(-(logps(torch.cat([x,y],1),y)*mask).sum()/mask.sum())
    score=evaluate('sft'+str(epoch+1))
    if score>best:
        best=score
        model.save_pretrained('warm')
        state=[p.detach().clone() for p in params]
with torch.no_grad():
    for p,s in zip(params,state): p.copy_(s)
opt=torch.optim.AdamW(params,lr=4e-6)
history=[]
best_rl=-1
G=4
def reward(a,b):
    if a==INVALID: return 0.
    if a==b: return 1.
    u,v=str(a)[::-1],str(b)[::-1]
    return .03+.17*sum(i==j for i,j in zip(u,v))/max(len(u),len(v))

# Two clipped GRPO updates per rollout. No KL term. Fixed length denominator.
for step in range(1,121):
    rows=train.sample(8,weights=train.difficulty.map(dict(easy=1,medium=2,hard=6)),random_state=7123+step)
    ids,y,texts=generate(rows,G)
    r=torch.tensor([reward(parse_answer(t),a) for t,a in zip(texts,rows.answer.repeat(G))],device='cuda').view(-1,G)
    sd=r.std(1,keepdim=True,unbiased=False)
    adv=((r-r.mean(1,keepdim=True))/(sd+1e-5)).reshape(-1,1)
    mask=y.ne(tok.pad_token_id)
    history.append(dict(step=step,reward=r.mean().item(),exact=r.eq(1).float().mean().item(),active=sd.gt(1e-6).float().mean().item()))
    if sd.max()>1e-6:
        for j in range(2):
            lp=logps(ids,y)
            if j==0: old=lp.detach()
            ratio=(lp-old).clamp(-10,10).exp()
            update(-(torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv)*mask).sum(1).mean()/48)
    if step%20==0:
        print(step,pd.DataFrame(history[-20:]).mean().to_dict(),flush=True)
        pd.DataFrame(history).to_csv('history.csv',index=False)
    if step%30==0:
        score=evaluate('grpo'+str(step))
        if score>best_rl:
            best_rl=score
            model.save_pretrained('adapter')
print('GRPO delta',best_rl-best)

