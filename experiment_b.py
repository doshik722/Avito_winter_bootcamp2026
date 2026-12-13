"""Fine-tune a copy of each selected model per vertical, then compare fixed and mixed votes."""
from functools import partial
from pathlib import Path
import math

import numpy as np
import pandas as pd

import experiment_bd as bd
from experiment_bd import ec, rc, rr, mt, NONE

PAIRS = {v: ("b5","r3") if v == "Goods" else ("a6","r2") for v in rc.VERTICALS}


def variants(v):
    return ["B1","B2","B3"] if v == "Services" else ["B1","B2"]


def specialize(model, variant):
    if variant == "B2":
        model.encoder.embeddings.requires_grad_(False)
        layers = model.encoder.encoder.layer
        if len(layers) != 12:
            raise ValueError("Для B2 ожидаются 12 блоков RuBERT")
        for block in layers[:8]:
            block.requires_grad_(False)
    return model


def best(records, name):
    if name.startswith("r"):
        records = rr.choose(records, "parser_top5" if name=="r3" else "parser_top1")
    return rc.as_best(records)


def training(st, vertical, name, variant):
    if name not in PAIRS[vertical] or variant not in variants(vertical):
        raise ValueError((vertical,name,variant))
    dest = st.b/vertical/name
    folder = dest/variant
    if (folder/"done.json").is_file():
        print("Уже готово",folder)
        return
    work = st.tmp/"B"/vertical/name/variant
    cfg = st.config(name)
    cfg.update(lr=3e-6, epochs=3, stop_after=3, vertical=vertical, origin=name,
               variant=variant, price_weight=2.0 if variant=="B3" else 1.0)
    mode = cfg["mode"]
    rows = {s:[r for r in data if r["vertical"]==vertical] for s,data in st.rows.items()}
    tok,model = st.source_model(name)
    specialize(model,variant)
    batch = {s:bd.inputs(st,name,tok,items,st.top[s],s=="train") for s,items in rows.items()}
    print(vertical,name,variant,"· обучаемых параметров",sum(p.numel() for p in model.parameters() if p.requires_grad))
    folder.mkdir(exist_ok=True,parents=True)
    ref = dest/"original"
    ref.mkdir(exist_ok=True)
    def predict(net,s):
        return ec.predict(net,mode,batch[s],rows[s],st.bs)
    for s in ("val","test"):
        path = ref/f"{s}_00.jsonl.gz"
        if not path.exists():
            ec.save_records(path,predict(model.to(st.device),s),rows[s])
    loss = partial(rr.group_loss if name.startswith("r") else mt.objectives,price_weight=cfg["price_weight"])
    def evaluate(net):
        records = predict(net,"val")
        b = best(records,name)
        scores = []
        for fit,held,_ in st.folds:
            scores.extend(rc.make_predictions([r for r in held if r["vertical"]==vertical],b,rc.tune_thresholds(fit,b)))
        m = rc.score_stepik(rows["val"],scores).per_vertical[vertical]
        return dict(F1=m.f1,P=m.p,T=m.t,C=m.c),records
    def save(net,report,records):
        e = report["epoch"]
        bd.save_pt(work/f"epoch_{e:02}.pt",net)
        ec.save_records(folder/f"val_{e:02}.jsonl.gz",records,rows["val"])
        ec.save_records(folder/f"test_{e:02}.jsonl.gz",predict(net,"test"),rows["test"])
    result = rc.fit(lambda:model,batch["train"],loss,evaluate,tok,work,cfg,on_epoch=save)
    bd.frame_save(folder/"history.csv",result)
    ec.write_json(folder/"done.json",cfg)


def run_vertical(st, v):
    st.initialize("B")
    for variant in variants(v):
        for name in PAIRS[v]:
            st.attempt(f"{v}/{name}/{variant}",training,st,v,name,variant)


def read_options(st,v,s):
    options = []
    for name in PAIRS[v]:
        scores = {}
        for variant in ["original",*variants(v)]:
            folder = st.b/v/name/variant
            if variant=="original":
                if not (folder/f"{s}_00.jsonl.gz").exists():
                    continue
                epochs = (0,)
            elif (folder/"done.json").exists():
                epochs = (1,2,3)
            else:
                continue
            for epoch in epochs:
                values = ec.read_epoch(st.b/v/name,variant,epoch,s)
                ec.index(values, {r["chat_id"]:r for r in st.rows[s] if r["vertical"]==v})
                label = f"{name}.{variant}.{epoch}"
                scores[label] = best(values,name)
        options.append(scores)
    return options


def methods(a,b):
    # The first vote reproduces the original pair when epoch zero is present.
    return ([(i,j) for i in a for j in b] + [(i,None) for i in a] + [(None,j) for j in b])


def apply(rows,a,b,thresholds,fallback):
    preds = {}
    for name, scores in {**a,**b}.items():
        preds[name] = {r["chat_id"]: (text if score>=thresholds[name] else NONE)
                       for r in rows for text,score in [scores.get(r["chat_id"],(NONE,-math.inf))]}
    for i,j in methods(a,b):
        if i and j:
            yield {k:x if x==preds[j][k] else fallback[k] for k,x in preds[i].items()}
        else:
            yield preds[i or j]


def counts(rows,answers):
    p = sum(answers[r["chat_id"]]!=NONE for r in rows)
    t = sum(r["target"]!=NONE for r in rows)
    c = sum(r["target"]!=NONE and answers[r["chat_id"]]==r["target"] for r in rows)
    return dict(P=p,T=t,C=c,F1=2*c/max(1,p+t))


def thresholds(fit,v,a,b):
    return {key:rc.tune_thresholds(fit,sc)[v] for key,sc in {**a,**b}.items()}


def bootstrap(rows,answers,control,n=10000):
    gold = np.array([r["target"] for r in rows],dtype=object)
    def flags(x):
        values = np.array([x[r["chat_id"]] for r in rows],dtype=object)
        return (values!=NONE).astype(int), ((values==gold)&(values!=NONE)).astype(int)
    rng = np.random.default_rng(42)
    a,c = flags(answers)
    b,d = flags(control)
    t = (gold!=NONE).astype(int)
    samples = []
    for i in range(0,n,250):
        ids = rng.integers(len(rows),size=(min(250,n-i),len(rows)))
        def score(p,ok):
            return 2*ok[ids].sum(1)/np.maximum(1,(p+t)[ids].sum(1))
        samples.extend(score(a,c)-score(b,d))
    lo,hi = np.quantile(samples,[0.025,0.975])
    return dict(delta_low=lo,delta_high=hi)


def compare(st,v):
    a,b = read_options(st,v,"val")
    pairs = methods(a,b)
    if not pairs:
        raise ValueError(f"{v} · нет готовых результатов B")
    val = [r for r in st.rows["val"] if r["vertical"]==v]
    test = [r for r in st.rows["test"] if r["vertical"]==v]
    held_out = [{} for _ in pairs]
    auto, selections = {}, []
    for fold,(fit,held,fallback) in enumerate(st.folds):
        fit = [r for r in fit if r["vertical"]==v]
        cuts = thresholds(fit,v,a,b)
        predicted = list(apply(val,a,b,cuts,fallback))
        winner = max(range(len(pairs)),key=lambda i:counts(fit,predicted[i])["F1"])
        selections.append(dict(fold=fold,first=pairs[winner][0],second=pairs[winner][1]))
        for r in held:
            if r["vertical"]==v:
                k = r["chat_id"]
                auto[k] = predicted[winner][k]
                for m,ans in zip(held_out,predicted,strict=True):
                    m[k] = ans[k]
    control = st.control["val"]
    def summary(i,j,ans):
        return dict(vertical=v,first=i,second=j,**counts(val,ans),
                    fixed=sum(ans[r["chat_id"]]==r["target"]!=control[r["chat_id"]] for r in val),
                    spoiled=sum(ans[r["chat_id"]]!=r["target"]==control[r["chat_id"]] for r in val))
    table = pd.DataFrame([summary(i,j,ans) for (i,j),ans in zip(pairs,held_out,strict=True)])
    chosen = int(table.F1.idxmax())
    cuts = thresholds(val,v,a,b)
    at,bt = read_options(st,v,"test")
    if methods(at,bt)!=pairs:
        raise ValueError("Разные модели для val и test")
    tests = list(apply(test,at,bt,cuts,st.second))
    folder = st.b/v
    bd.frame_save(folder/"comparison.csv",table)
    bd.frame_save(folder/"selected_folds.csv",pd.DataFrame(selections))
    ec.write_json(folder/"thresholds.json",{k:(t if math.isfinite(t) else None) for k,t in cuts.items()})
    for s,items,answers in [("val",val,held_out),("test",test,tests)]:
        data = {"chat_id":[r["chat_id"] for r in items]}
        data.update({str(i):[ans[k] for k in data["chat_id"]] for i,ans in enumerate(answers)})
        if s=="val":
            data["auto"] = [auto[k] for k in data["chat_id"]]
        bd.frame_save(folder/f"{s}_answers.csv",pd.DataFrame(data))
    comparison = pd.DataFrame([summary("reference",None,control),
                               dict(**summary("auto",None,auto),**bootstrap(val,auto,control)),
                               dict(**summary(*pairs[chosen],held_out[chosen]),
                                    **bootstrap(val,held_out[chosen],control))])
    bd.frame_save(folder/"summary.csv",comparison)
    print(v,"· контроль, выбор внутри фолдов и лучший фиксированный вариант")
    print(comparison.round(5).to_string(index=False))
    return table.nlargest(8,"F1")


def finish(st):
    frames = [pd.read_csv(st.b/v/"summary.csv") for v in PAIRS if (st.b/v/"summary.csv").exists()]
    if frames:
        summary = pd.concat(frames)
        bd.frame_save(st.b/"summary.csv",summary)
        if len(frames)==4:
            print("Макро-F1 · контроль, выбор внутри фолдов, лучшие по val",
                  np.mean([d.F1.to_numpy() for d in frames],axis=0).round(5))
    print("Сбои",st.errors,"· веса до закрытия сессии",st.tmp/"B")
    return bd.archive(st.b,"B_results",lambda p:True)


def check_cpu(st):
    """Evaluate one new checkpoint on a few examples on CPU without disturbing GPU state."""
    for v,names in PAIRS.items():
        for name in names:
            path = st.tmp/"B"/v/name/"B1"/"epoch_01.pt"
            if not path.is_file():
                continue
            tok,model = bd.restore_pt(path.parent,path,"cpu")
            rows = [r for r in st.rows["val"] if r["vertical"]==v][:3]
            batch = bd.inputs(st,name,tok,rows,st.top["val"],False)
            pred = ec.predict(model,bd.MODES[name][0],batch,rows,2)
            ec.verify_spans(rows,pred)
            print("Загрузка весов и предсказание на CPU проверены",path)
            return
    print("Для проверки CPU нужна готовая эпоха B1")


def answer(st, choices, output):
    """Choose one comparison.csv row index per vertical, or keep the current control."""
    from experiment_d import answer_table
    if set(choices)!=set(PAIRS):
        raise ValueError("Укажи индекс строки для каждой вертикали или control")
    pred = {}
    for v,i in choices.items():
        items = [r for r in st.rows["test"] if r["vertical"]==v]
        if i=="control":
            pred.update({r["chat_id"]:st.control["test"][r["chat_id"]] for r in items})
        else:
            df = pd.read_csv(st.b/v/"test_answers.csv",dtype=str,keep_default_na=False)
            values = dict(zip(df.chat_id,df[str(i)],strict=True))
            ec.index(items,values)
            pred.update(values)
    if Path(output).exists():
        raise FileExistsError(output)
    bd.frame_save(Path(output),answer_table(st.rows["test"],pred,{})[["chat_id","target_price"]])
    print(output,len(pred))
