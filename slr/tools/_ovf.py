import sys
from pathlib import Path as _P
sys.path.insert(0,str(_P(__file__).resolve().parent.parent))
import json, torch, torch.nn as nn, random, numpy as np, sys
from pathlib import Path
from signflow.ctc import GlossBank, PoseCTC, CslDataset, collate, ctc_greedy_decode, BLANK
CSL=Path('data/csl'); plan=json.loads((CSL/'plan_v40.json').read_text(encoding='utf-8'))
bank=GlossBank(plan['vocab'], plan['other'])
posed={f.stem for f in (CSL/'pose').glob('*.npz')}
pool=[r for r in plan['train'] if r['id'] in posed and len(r['gloss'])>=4]
random.seed(0); random.shuffle(pool); items=pool[:64]
print('长句64，平均标签 %.2f 帧 %.0f'%(np.mean([len(r['gloss']) for r in items]), np.mean([r['n_frames'] for r in items])), flush=True)
for aug in (False, True):
    ds=CslDataset(items, CSL/'pose', bank, training=aug, max_frames=400)
    dl=torch.utils.data.DataLoader(ds,batch_size=8,shuffle=True,collate_fn=collate)
    torch.manual_seed(0)
    model=PoseCTC(bank.num_classes, hidden=192, layers=3, dilations=(1,2,4))
    opt=torch.optim.AdamW(model.parameters(),lr=3e-3,weight_decay=0)
    ctc=nn.CTCLoss(blank=BLANK,zero_infinity=True)
    print(f'--- 增强={aug} ---', flush=True)
    nb=0
    for ep in range(60):
        for x,y,xlen,ylen in dl:
            logp=model(x).log_softmax(-1).transpose(0,1)
            loss=ctc(logp,y,xlen,ylen); opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),5.0); opt.step(); nb+=1
        if ep%10==9:
            model.eval(); tot=err=0; hl=[]
            with torch.no_grad():
                for x,y,xlen,ylen in dl:
                    lg=model(x); k=0
                    for b in range(x.shape[0]):
                        n=int(ylen[b]); ref=[bank.word_of(int(c)) for c in y[k:k+n]]; k+=n
                        p=torch.softmax(lg[b,:int(xlen[b])],-1).numpy()
                        hyp=[w['gloss'] for w in ctc_greedy_decode(p,bank,15.0)]
                        tot+=len(ref); err+=sum(1 for a,c2 in zip(ref,hyp) if a!=c2); hl.append(f'{len(hyp)}/{len(ref)}')
            model.train()
            print(f'  step{nb:4d} loss {loss.item():.3f} 词错 {err}/{tot} 输出/参考 ' + ' '.join(hl[:6]), flush=True)
