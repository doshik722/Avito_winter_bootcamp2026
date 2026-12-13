"""Evaluate F on the original dialogs. Never synthesize a string or use a test label."""
from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

import experiment_bd as bd
import experiment_c as ec
import experiment_e as e
import experiment_e3 as e3
import experiment_f as f
import experiment_goods_realty as gr
import rubert_common as rc
import submission_02 as step
from metric import NO_PRICE as NONE, VERTICALS, VerticalScore


def load_outputs(st, paths):
    outputs = {}
    for part in f.PARTS:
        path = Path((paths or {}).get(part) or st.dest/f"F_{part}_results.zip")
        if not path.exists():
            if (paths or {}).get(part):
                raise FileNotFoundError(path)
            print("Пока нет", path.name)
            continue
        with zipfile.ZipFile(path) as z:
            meta = json.loads(z.read("manifest.json"))
            if meta["part"] != part or meta["signature"] != st.signature:
                raise ValueError(f"Другая серия или входы {path}")
            print(part, "· получено",meta["done"],"· отсутствуют",meta["missing"])
            for name in meta["done"]:
                if name in outputs or name.split("_")[0] not in f.PARTS[part]:
                    raise ValueError(name)
                raw = json.loads(gzip.decompress(z.read(name+".json.gz")))
                outputs[name] = f.validate(st,raw,name)
    return outputs


def best_price(indices, values):
    pairs = sorted(zip(indices,values,strict=True),key=lambda p:-p[1])
    if not pairs:
        raise ValueError("Нет кандидатов")
    return pairs[0][0],pairs[0][1]-(pairs[1][1] if len(pairs)>1 else 0.)


def correct(row, values):
    """Score the best feasible edit against KEEP and the other feasible edits."""
    a, scores = values
    if len(a)!=4 or len(scores)!=len(row["pool"])-1:
        raise ValueError(row["chat_id"])
    old = row["base"]
    valid = [(j,s) for j,s in enumerate(scores,1) if j!=old]
    edits = [(0,a[2])] if old else []
    if valid:
        j,s = max(valid,key=lambda p:p[1])
        log_prob = -math.log(sum(math.exp(x-s) for _,x in valid))
        edits.append((j,a[3 if old else 1]+log_prob))
    if not edits:
        return None
    j,score = max(edits,key=lambda p:p[1])
    return j, score-max([a[0]]+[s for k,s in edits if k!=j])


def decode(row, name, values):
    old = row["base"]
    if name.startswith(("F21_", "F22_")):
        result = correct(row,values)
        if result is not None:
            yield name, result
    elif name.startswith("F1_") and values:
        if not old or any(p[0]!=old for p in values):
            raise ValueError("Неверная первая цена F1")
        eligible = [(b,y-max(x,z)) for a,b,x,y,z in values if y>z]
        if eligible:
            yield name, max(eligible,key=lambda p:p[1])
    elif name=="F20" and values:
        if old:
            raise ValueError("F2.0 применим только к NONE")
        for i,stage in enumerate(("F20_general","F20_special"),1):
            best = max(values,key=lambda v:v[i])
            yield stage,(best[0],best[i])
    elif name=="F3" and values:
        q = row["votes"][5]
        if q==old:
            raise ValueError("Нет расхождения с Qwen")
        sign = 1 if q else -1
        for tag in ("normal","hard"):
            x,y = (sign*z for z in values[tag])
            yield "F3_"+tag,(q,x)
            yield "F3_"+tag+"_avg",(q,(x+y)/2)
            if min(x,y)>0:
                yield "F3_"+tag+"_agree",(q,min(x,y))
        yield "F3_role",(q,sign*values["role"])
        indices, scores = values["multi"]
        j,margin = best_price(indices,scores)
        if j!=old:
            yield "F3_multi",(j,margin)


def score(keys, gold, base, changes):
    p=t=c=0
    for k in keys:
        v = changes.get(k, base[k])
        p += v!=NONE
        t += gold[k]!=NONE
        c += v==gold[k]!=NONE
    return VerticalScore(p,t,c)


def interval(keys, gold, base, changes, n=10000, seed=42):
    counts = Counter()
    for k in keys:
        a,b,y = base[k],changes.get(k,base[k]),gold[k]
        counts[int(y!=NONE),int(a!=NONE),int(a==y!=NONE),int(b!=NONE),int(b==y!=NONE)] += 1
    matrix = np.array(list(counts))
    probs = np.array(list(counts.values()))/len(keys)
    t,p,c,q,d = (np.random.default_rng(seed).multinomial(len(keys),probs,n)@matrix).T
    return np.quantile(2*d/np.maximum(t+q,1)-2*c/np.maximum(t+p,1),[.025,.975])


class Analysis:
    def __init__(self, st, paths=None, *, include_e=True):
        self.st = st
        self.base = {k:r["pool"][r["base"]] for k,r in st.index.items()}
        self.gold = {r["chat_id"]:r["target"] for r in st.rows["val"]}
        self.keys = {s:{v:[r["chat_id"] for r in st.rows[s] if r["vertical"]==v]
                        for v in VERTICALS} for s in ("val","test")}
        self.fixed = {"control":{}, "rules":{k:r["pool"][r["rule"]] for k,r in st.index.items()
                                             if r["base"]!=r["rule"]}}
        self.methods = defaultdict(dict)
        self.history = []
        self.calibration = []
        self.outputs = load_outputs(st,paths)
        for tag,result in self.outputs.items():
            self.history.append(dict(name=tag,**result["meta"]))
            for k,raw in result["scores"].items():
                row = st.index[k]
                for name,(j,margin) in decode(row,tag,raw):
                    if not math.isfinite(margin) or not 0<=j<len(row["pool"]) or j==row["base"]:
                        raise ValueError((name,k,j,margin))
                    self.methods[name][k] = (row["pool"][j],margin)
        for epoch in range(1,8):
            a,b = f"F21_{epoch}",f"F22_{epoch}"
            if a in self.outputs and b in self.outputs:
                agree = {k:(price,min(m,self.methods[b][k][1])) for k,(price,m) in self.methods[a].items()
                         if k in self.methods[b] and price==self.methods[b][k][0]}
                self.methods[f"both_{epoch}"] = agree
        if include_e:
            self.add_e()
        self.names = list(self.fixed) + list(self.methods)
        for name in list(self.methods):
            if name.startswith(("F21_", "F22_","both_")):
                for i,act in enumerate(f.ACTIONS[1:],1):
                    label = name+"."+act
                    self.methods[label] = {k:p for k,p in self.methods[name].items()
                                           if f.action(self.base[k],p[0])==i}
                    self.names.append(label)
        self._cache = {}

    def add_e(self):
        folder = self.st.root/"rubert_runs/experiment_E_01"
        if not all((folder/f"{p}_results.zip").is_file() for p in ("E1","E2")):
            print("Нет обоих архивов E, сравнение ограничено F")
            return
        study = e.Study(self.st.root)
        for s in ("val","test"):
            if any(r["base"]!=self.base[r["chat_id"]] for r in study.rows[s]):
                raise ValueError("Контроль Services отличается от E")
        old = e3.Analysis(study)
        for method in e3.METHODS:
            self.fixed[method] = {**old.changes(method,"val"), **old.changes(method,"test")}

    def decisions(self, name, v, seed=42):
        """Sparse changes. Thresholds for held validation dialogs use only the other folds."""
        key = (name,v,seed)
        if key in self._cache:
            return self._cache[key]
        if name not in self.names:
            raise ValueError(f"Неизвестный или недоступный метод {name}")
        keys = self.keys["val"][v]
        test = self.keys["test"][v]
        if name in self.fixed:
            ans = {k:self.fixed[name][k] for k in keys+test if k in self.fixed[name]}
        else:
            proposals = self.methods[name]
            ans = {}
            def apply(fit,held,fold):
                fit_gold = {k:self.gold[k] for k in fit}
                cuts = gr.optimize(fit_gold,self.base,proposals,True)
                if seed==42:
                    self.calibration.append(dict(method=name,vertical=v,fold=fold,**cuts))
                for k in held:
                    if k in proposals:
                        value,margin = proposals[k]
                        if margin >= cuts[gr.action(self.base[k],value)]:
                            ans[k] = value
            for i,held in enumerate(self.parts(seed)[v]):
                apply([k for k in keys if k not in held],held,i)
            apply(keys,test,"test")
        self._cache[key]=ans
        return ans

    def parts(self,seed):
        key=("folds",seed)
        if key not in self._cache:
            split = {v:[] for v in VERTICALS}
            for _,held in rc.folds(self.st.rows["val"],seed):
                for v in VERTICALS:
                    split[v].append({r["chat_id"] for r in held if r["vertical"]==v})
            self._cache[key]=split
        return self._cache[key]

    def cascade(self, methods, v, seed=42):
        if isinstance(methods,str):
            methods=[methods]
        if not isinstance(methods,list) or not methods:
            raise ValueError(f"Нужен список методов или control для {v}")
        # Each component saw the same original answer. Never feed an edited answer to a stale score.
        new = {}
        for method in methods:
            for k,value in self.decisions(method,v,seed).items():
                new.setdefault(k,value)
        return new

    def describe(self, v, name, changes):
        keys = self.keys["val"][v]
        changed = [k for k in keys if k in changes]
        before = score(keys,self.gold,self.base,{})
        now = score(keys,self.gold,self.base,changes)
        lo,hi = interval(keys,self.gold,self.base,changes) if changed else (0.,0.)
        acts = Counter(f.ACTIONS[f.action(self.base[k],changes[k])] for k in changed)
        return dict(vertical=v,method=name,P=now.p,T=now.t,C=now.c,F1=now.f1,delta=now.f1-before.f1,
                    fixed=sum(changes[k]==self.gold[k] for k in changed),
                    spoiled=sum(self.base[k]==self.gold[k] for k in changed),
                    **{a:acts[a] for a in f.ACTIONS[1:]},low=lo,high=hi,
                    test_changes=sum(k in changes for k in self.keys["test"][v]))

    def report(self):
        records=[]
        for v in VERTICALS:
            for name in self.names:
                if name.startswith("E") and v!="Services":
                    continue
                changes = self.decisions(name,v)
                records.append(self.describe(v,name,changes))
        table = pd.DataFrame(records)
        bd.frame_save(self.st.dest/"comparison.csv",table)
        if self.calibration:
            bd.frame_save(self.st.dest/"thresholds.csv",pd.DataFrame(self.calibration))
        if self.history:
            bd.frame_save(self.st.dest/"history.csv",pd.DataFrame(self.history))
        return table

    def review(self, plan, seed=42):
        if set(plan)!=set(VERTICALS):
            raise ValueError("Нужно явно указать четыре вертикали")
        rows,details = [],[]
        for v,methods in plan.items():
            changes = self.cascade(methods,v,seed)
            rows.append(self.describe(v,str(methods),changes))
            for k,t in changes.items():
                target = self.gold.get(k)
                details.append(dict(chat_id=k,vertical=v,split=self.st.index[k]["split"],
                                    old=self.base[k],new=t,target=target,
                                    action=f.ACTIONS[f.action(self.base[k],t)]))
        return pd.DataFrame(rows),pd.DataFrame(details)

    def answer(self, plan):
        report,details = self.review(plan)
        changes = {r["chat_id"]:r["new"] for r in details.to_dict("records") if r["split"]=="test"}
        test = self.st.rows["test"]
        original = {i:step.checked_answers(test,rc.read_rows(self.st.root/f"submission_0{i}_result/answer.csv"))
                    for i in (3,5)}
        for r in test:
            k = r["chat_id"]
            if self.base[k]!=original[3 if r["vertical"]=="Services" else 5][k]:
                raise ValueError("Исторический контроль изменился")
        ans = [dict(chat_id=r["chat_id"],target_price=changes.get(r["chat_id"],self.base[r["chat_id"]])) for r in test]
        target = self.st.root/"submission_06_result"
        if (target/"answer.csv").exists() and rc.read_rows(target/"answer.csv")!=ans:
            raise FileExistsError("Сохранена другая шестая отправка")
        step.write_submission(target,test,ans,self.base)
        ec.write_json(target/"plan_F.json",plan)
        return report
