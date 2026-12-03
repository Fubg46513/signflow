import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parent.parent))
import json, torch, torch.nn as nn, random, numpy as np
from pathlib import Path
from signflow.ctc import GlossBank, PoseCTC, CslDataset, collate, ctc_greedy_decode, BLANK
CSL=Path('data/csl'); plan=json.loads((CSL/'plan_v40.json').read_text(encoding='utf-8'))
bank=GlossBank(plan['vocab'], plan['other'])
posed={f.stem for f in (CSL/'pose').glob('*.npz')}
pool=[r for r in plan['train'] if r['id'] in posed and len(r['gloss'])>=4]
random.seed(0); random.shuffle(pool); items=pool[:64]
ds=CslDataset(items, CSL/'pose', bank, training=True, max_frames=400)
dl=torch.utils.data.DataLoader(ds,batch_size=16,shuffle=True,collate_fn=collate)
EPOCHS=90
for lr,onecycle in ((2e-3,True),(2e-3,False),(5e-4,False)):
    torch.manual_seed(0)
    model=PoseCTC(bank.num_classes, hidden=192, layers=3, dilations=(1,2,4), rnn_layers=2)
    opt=torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sch=(torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=lr,total_steps=EPOCHS*len(dl),pct_start=0.25)
         if onecycle else None)
    ctc=nn.CTCLoss(blank=BLANK,zero_infinity=True)
    print(f'--- lr={lr} onecycle={onecycle} lrnn=2 ---',flush=True)
    for ep in range(1,EPOCHS+1):
        model.train()
        for x,y,xlen,ylen in dl:
            logp=model(x).log_softmax(-1).transpose(0,1)
            loss=ctc(logp,y,xlen,ylen); opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),5.0); opt.step()
            if sch: sch.step()
        if ep%15==0:
            model.eval(); tot=err=0; hl=[]
            with torch.no_grad():
                for x,y,xlen,ylen in dl:
                    lg=model(x); k=0
                    for b in range(x.shape[0]):
                        n=int(ylen[b]); ref=[bank.word_of(int(c)) for c in y[k:k+n]]; k+=n
                        p=torch.softmax(lg[b,:int(xlen[b])],-1).numpy()
                        hyp=[w['gloss'] for w in ctc_greedy_decode(p,bank,15.0)]
                        tot+=len(ref); err+=sum(1 for a,c2 in zip(ref,hyp) if a!=c2); hl.append(f'{len(hyp)}/{len(ref)}')
            print(f'  ep{ep:3d} loss {loss.item():.3f} 词错 {err}/{tot} 输出/参考 ' + ' '.join(hl[:5]),flush=True)
