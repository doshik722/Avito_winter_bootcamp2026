"""Candidate-level CatBoost stacking. All learned train signals here are out of fold."""
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

import baseline
import catboost_ranker as cr
import submission_features as sf
import experiment_bd as bd
from experiment_bd import ec, rc, NONE
from experiment_b import counts, bootstrap

CORE = ("u3","p6")
EXTRA = ("r2","b5","k5","qwen")
ABLATIONS = {"full": (), "no_qwen": ("qwen",), "no_rr": ("r2",),
             "no_both_contrast": ("b5","k5"), "initial": ("r2","b5","k5")}
WORDS = [f"{side}_{i}" for side in ("left","right") for i in range(1,6)]
CATEGORICAL = ["vertical","format","currency",*WORDS]
META = {"chat_id","text","label"}
NAN = float("nan")


def signals(items, field="score", choice=None):
    """Collapse identical prices first so repeats never create a zero gap."""
    values = {}
    for c in items:
        text,x = c["candidate"],float(c[field])
        if not math.isfinite(x):
            raise ValueError("Нечисловая оценка")
        if text != NONE:
            values[text] = max(values.get(text,-math.inf),x)
    order = sorted(values,key=values.get,reverse=True)
    top = order[0] if order else None
    diff = values[top]-values[order[1]] if len(order)>1 else NAN
    if choice is None:
        choice = top if top and values[top]>=0 else NONE
    return dict(values=values, ranks={k:i+1 for i,k in enumerate(order)},best=values.get(top,NAN),
                gap=diff, choice=choice)


def model_features(info, text, prefix):
    score = info["values"].get(text,NAN)
    rank = info["ranks"].get(text,0)
    other = info["gap"] if rank==1 else score-info["best"]
    return {f"{prefix}_{name}":value for name,value in dict(
        score=score, rank=rank, gap=info["gap"], vs_rival=other, max_score=info["best"],
        chosen=int(text==info["choice"]), abstain=int(info["choice"]==NONE)).items()}


def fill_context(messages, text, where, parser, values):
    if not where:
        return {**dict.fromkeys(WORDS,""),"format":"<NONE>","currency":""}
    i,a,b = where
    msg = messages[i]["text"]
    if messages[i]["side"] or not 0<=a<b<=len(msg) or msg[a:b]!=text:
        raise ValueError("Фрагмент не совпадает с исходной репликой покупателя")
    left,right = sf.context_fragments(msg,a,b)
    prev = next((x["text"] for x in reversed(messages[:i]) if x["side"]),"")
    parsed,strength = parser.get(where,(None,0))
    if parsed is None:
        parsed = next((x for x in baseline._candidates(text,0) if x.start==0 and x.end==len(text)),None)
    context = left+" "+right
    value = float(parsed.value) if parsed else NAN
    return dict(**sf.positional_words(msg,a,b),
                format=cr._DIGIT.sub("#",text.casefold()),currency=(parsed.currency or "") if parsed else "",
                value_log=math.log1p(min(value,1e15)), higher=sum(x>value for x in values) if parsed else NAN,
                position=i/max(1,len(messages)-1),within_turn=a/max(1,len(msg)),msg_len=len(msg),
                question=int("?" in msg), strength=strength,
                offer=int(bool(baseline._OFFER.search(context))),budget=int(bool(baseline._BUDGET.search(left))),
                rejection=int(bool(baseline._REJECT.search(context))),
                quote=int(bool(baseline._QUOTE.search(left) or sf.SERVICE_REFERENCE.search(context))),
                extra_charge=int(bool(baseline._OTHER_LEFT.search(left) or baseline._OTHER_RIGHT.match(right))),
                unit=int(bool(baseline._NON_MONEY.match(right) or sf.SERVICE_NONPRICE_UNIT.match(right))),
                seller_technical=int(bool(sf.SERVICE_TECHNICAL_QUESTION.search(prev))),
                seller_price=int(bool(baseline._PRICE_TOPIC.search(prev))))


def chat_rows(row, top, models):
    """Same candidate pool for all ablations. Omitted models cannot affect its composition."""
    key = row["chat_id"]
    messages = json.loads(row["payload"])
    parsed = baseline.analyze_dialog(messages)
    parser = {(c.message_index,c.start,c.end):(c,t) for c,t in
              zip(parsed.candidates,parsed.offer_strengths,strict=True)}
    values = set(float(c.value) for c in parsed.candidates)
    locations = defaultdict(list)
    def remember(text,where):
        if text and text!=NONE and where not in locations[text]:
            locations[text].append(where)
    for c in top:
        remember(c["candidate"], (c["message_index"],c["start"],c["end"]))
    for loc,(p,_) in parser.items():
        remember(p.text,loc)
    results = {"qa":signals(top,"margin")}
    for name in ("u3","b5","k5"):
        if name not in models:
            continue
        model = models[name]
        turns = model.get("turns",[])
        best = next((x for x in turns if x["message_index"]==model.get("pred_turn")),None)
        choice = (best["candidate"] if best and best["score"]>=0 else NONE) if name=="u3" else None
        results[name] = signals(turns,choice=choice)
        if name=="u3":
            for c in (best,model if "candidate" in model else None):
                if c:
                    remember(c["candidate"], (c["message_index"],c["start"],c["end"]))
    if "r2" in models:
        results["r2"] = signals(models["r2"]["options"])
    q = models.get("qwen",{}).get("choice")
    if q is not None and q!=NONE and q not in locations:
        raise ValueError(f"{key} · ответ Qwen не совпадает с кандидатами парсера")
    gold = row.get("target")
    data = []
    for text in [*locations,NONE]:
        places = locations.get(text,[])
        # Preference for an exact parser location for price features, then the best QA mention.
        where = max(places, key=lambda x:(parser.get(x,(None,-1))[1],-places.index(x)), default=None)
        rec = dict(chat_id=key,vertical=row["vertical"],text=text,label=int(gold==text),
                   is_none=int(text==NONE),turn_count=len(messages),num_prices=len(locations),
                   repeats=len(places),parser_hit=int(any(p in parser for p in places)),
                   rule_chosen=int(text==parsed.target_price),p6_score=models["p6"]["presence_score"])
        rec.update(fill_context(messages,text,where,parser,values))
        for name,info in results.items():
            rec.update(model_features(info,text,name))
        for name in ("u3","b5"):
            if name in models:
                m = models[name]
                rec[name+"_in_turn"] = int(any(i==m.get("pred_turn") for i,_,_ in places))
                rec[name+"_turn"] = m.get("turn_score",NAN)
                rec[name+"_local"] = max((m.get("turn_scores",{}).get(str(i),-math.inf)
                                           for i,_,_ in places),default=-math.inf)
                if rec[name+"_local"]==-math.inf:
                    rec[name+"_local"] = NAN
        if "b5" in models:
            rec["b5_presence"] = models["b5"]["presence_score"]
        if q is not None:
            rec["qwen_chosen"] = int(q==text)
            rec["qwen_abstain"] = int(q==NONE)
        data.append(rec)
    return data


def candidate_table(rows, top, model_records, split):
    by_name = {name: ec.verify_spans(rows, records) for name, records in model_records.items()}

    def generate():
        for r in tqdm(rows,desc=f"Признаки {split}"):
            k = r["chat_id"]
            items = chat_rows(r,top[k],{n:v[k] for n,v in by_name.items()})
            if split=="train" and not any(x["label"] for x in items):
                continue  # unreachable positive is never trained as NONE
            yield from items
    df = pd.DataFrame.from_records(generate())
    for col in df.columns:
        if col not in META and col not in CATEGORICAL:
            df[col] = df[col].astype("float32")
    if df.duplicated(["chat_id","text"]).any():
        raise ValueError("Повтор ответа в чате")
    if split=="train" and not (df.groupby("chat_id").label.sum()==1).all():
        raise ValueError("Ошибка разметки кандидатов")
    print(split,"· диалогов",df.chat_id.nunique(),"из",len(rows),"· строк",len(df))
    return df


def prepare(st, split, active):
    model_records = {}
    for name in active:
        path = st.d/name
        if bd.json_read(path/"done.json")["signature"]!=st.signature:
            raise ValueError(f"Другая выгрузка {name}")
        model_records[name] = bd.read_gz(path/f"{split}.jsonl.gz")
    return candidate_table(st.rows[split], st.top[split], model_records, split)


def config_list(active):
    result = {}
    for label, drop in ABLATIONS.items():
        use = tuple(m for m in active if m not in drop)
        if use in result.values():
            continue
        if set(active)!=set(CORE+EXTRA):
            label = "partial_"+"_".join(use)
        result[label] = use
    return result


def features(df,use):
    # Reconstruction of agreement counts after each removal to prevent hidden dependencies.
    omitted = tuple(n+"_" for n in EXTRA if n not in use)
    columns = [n for n in df if n not in META and not n.startswith(omitted)]
    out = df[columns].copy()
    votes = [n+"_chosen" for n in ("qa",*use) if n+"_chosen" in out]
    out["support"] = out[votes].sum(axis=1)
    return out


def rank(df,logits):
    """Threshold the best non-null logit relative to the explicit NONE logit."""
    if len(logits)!=len(df) or not np.isfinite(logits).all():
        raise ValueError("Неверные оценки CatBoost")
    null,best = {},{}
    for k,t,x in zip(df.chat_id,df.text,logits,strict=True):
        if t==NONE:
            null[k]=float(x)
        elif k not in best or x>best[k][1]:
            best[k]=(t,float(x))
    if len(null)!=df.chat_id.nunique():
        raise ValueError("В каждом чате нужен NONE")
    return {k:(t,x-null[k]) for k,(t,x) in best.items()}


def evaluate(st, val, test):
    rows = st.rows["val"]
    held = {}
    for fit,part,_ in st.folds:
        cuts = rc.tune_thresholds(fit,val)
        held.update((r["chat_id"],r["target_price"]) for r in rc.make_predictions(part,val,cuts))
    cuts = rc.tune_thresholds(rows,val)
    final = {r["chat_id"]:r["target_price"] for r in rc.make_predictions(st.rows["test"],test,cuts)}
    return held,final,cuts


def compare(st,held,method):
    control = st.control["val"]
    for v in rc.VERTICALS:
        items = [r for r in st.rows["val"] if r["vertical"]==v]
        score = counts(items,held)
        yield dict(method=method,vertical=v,**score,delta=score["F1"]-counts(items,control)["F1"],
                   fixed=sum(held[r["chat_id"]]==r["target"]!=control[r["chat_id"]] for r in items),
                   spoiled=sum(held[r["chat_id"]]!=r["target"]==control[r["chat_id"]] for r in items),
                   **bootstrap(items,held,control,5000))


def answer_table(rows,prices,scored):
    ec.index(rows,prices)
    records = []
    for r in rows:
        k = r["chat_id"]
        ans = prices[k]
        if not ans or (ans!=NONE and not any(not m["side"] and ans in m["text"]
                                             for m in json.loads(r["payload"]))):
            raise ValueError(f"Ответ вне реплики покупателя {k}")
        cand,conf = scored.get(k,(NONE,None))
        records.append(dict(chat_id=k,target_price=ans,candidate=cand,margin=conf))
    return pd.DataFrame(records)


def model_scores(net, x):
    # CPU inference also verifies that the exported GPU model is portable.
    return np.asarray(net.predict(x, prediction_type="RawFormulaVal",task_type="CPU")).reshape(-1)


def fit_one(train,x,path,device,iterations):
    from catboost import CatBoostClassifier
    dev = rc.get_device(device)
    cfg = dict(iterations=iterations,depth=6,learning_rate=0.07,random_seed=42,loss_function="Logloss",
               cat_features=CATEGORICAL,verbose=False,allow_writing_files=False,thread_count=4)
    if dev.type=="cuda":
        cfg.update(task_type="GPU",devices=str(dev.index),gpu_ram_part=0.65)
    else:
        cfg.update(task_type="CPU")
    net = CatBoostClassifier(**cfg)
    weights = 1.0/train.groupby("chat_id",sort=False).chat_id.transform("size")
    net.fit(x,train.label,sample_weight=(weights/weights.mean()).to_numpy())
    tmp = path.with_suffix(".tmp")
    net.save_model(str(tmp),format="cbm")
    check = CatBoostClassifier()
    check.load_model(str(tmp),format="cbm")
    sample = x.head(16)
    np.testing.assert_allclose(model_scores(net,sample),model_scores(check,sample),rtol=1e-5,atol=1e-6)
    tmp.replace(path)
    return check


def run_method(st,frames,features_by_split,folder,scheme,device,iterations,replay=False):
    from catboost import CatBoostClassifier
    scores = {"val":{},"test":{}}
    groups = ["all"] if scheme=="shared" else list(rc.VERTICALS)
    for v in groups:
        def select(s):
            df = frames[s]
            take = slice(None) if v=="all" else df.vertical==v
            return df.loc[take],features_by_split[s].loc[take]
        path = folder / f"{v}.cbm"
        if path.is_file():
            net = CatBoostClassifier()
            net.load_model(str(path))
        else:
            if replay:
                raise FileNotFoundError(path)
            df,x = select("train")
            print("CatBoost",folder.name,v,len(x),"строк",flush=True)
            net = fit_one(df,x,path,device,iterations)
        for s in scores:
            df,x = select(s)
            scores[s].update(rank(df,model_scores(net,x)))
        del net
    return scores


def stack(st, device=None, iterations=400, *, replay=False):
    st.initialize("D")
    device = device or st.device
    active = tuple(n for n in CORE+EXTRA if (st.d/n/"done.json").is_file())
    if not set(CORE)<=set(active):
        raise FileNotFoundError("Для CatBoost нужны u3 и p6. Повтори их секции после исправления ошибки.")
    if set(active)!=set(CORE+EXTRA):
        print("Неполный состав · сейчас исключены",set(CORE+EXTRA)-set(active))
    dest = st.d/"catboost"/("_".join(active)+f"_{iterations}")
    dest.mkdir(exist_ok=True,parents=True)
    splits = ["val","test"] if replay else ["train","val","test"]
    frames = {s:prepare(st,s,active) for s in splits}
    results = list(compare(st,st.control["val"],"control"))
    for label,use in config_list(active).items():
        xs = {s:features(frame,use) for s,frame in frames.items()}
        for s in xs:
            xs[s] = xs[s][list(xs["val"].columns)]
        for scheme in ("shared","separate"):
            method = label+"_"+scheme
            folder = dest/method
            folder.mkdir(exist_ok=True)
            scores = run_method(st,frames,xs,folder,scheme,device,iterations,replay)
            held,test,cuts = evaluate(st,**scores)
            report = list(compare(st,held,method))
            results.extend(report)
            for s,pred in (("val",held),("test",test)):
                bd.frame_save(folder/f"{s}_predictions.csv",answer_table(st.rows[s],pred,scores[s]))
            ec.write_json(folder/"settings.json",dict(models=use,scheme=scheme,iterations=iterations,
                          columns=list(xs["val"].columns), thresholds={v:t if math.isfinite(t) else None
                                                                   for v,t in cuts.items()}))
            bd.frame_save(dest/"metrics.csv",pd.DataFrame(results))
            print(method,"· macro-F1",round(np.mean([m["F1"] for m in report]),5))
        del xs
    report = pd.DataFrame(results)
    table = report.pivot(index="method",columns="vertical",values="F1")[list(rc.VERTICALS)]
    table["macro_F1"] = table.mean(axis=1)
    table = table.sort_values("macro_F1",ascending=False,kind="stable")
    bd.frame_save(dest/"comparison.csv",table.reset_index())
    print("Сравнение и модели",dest)
    return dest,table,report


def run(st,device=None,iterations=400,*,replay=False):
    """Only fall back to CPU on a GPU backend failure, keeping completed .cbm files."""
    from catboost import CatBoostError
    try:
        return stack(st,device,iterations,replay=replay)
    except CatBoostError as exc:
        if replay or rc.get_device(device or st.device).type=="cpu":
            raise
        print("Ошибка CatBoost на GPU, пробуем CPU",exc)
    return stack(st,"cpu",iterations)


def export(st):
    def include(p):
        return not p.name.startswith("oof_") and p.parts[0]!="inner"
    return bd.archive(st.d,"D_results",include)


def answer(st,folder,choices,output):
    if set(choices)!=set(rc.VERTICALS):
        raise ValueError("Укажи метод каждой вертикали")
    saved = {}
    for method in set(choices.values())-{"control"}:
        if not method or Path(method).name!=method or method in {".",".."}:
            raise ValueError(method)
        rows = rc.read_rows(Path(folder)/method/"test_predictions.csv")
        ec.index(rows,ec.index(st.rows["test"]))
        saved[method] = {r["chat_id"]:r["target_price"] for r in rows}
    saved["control"] = st.control["test"]
    pred = {r["chat_id"]:saved[choices[r["vertical"]]][r["chat_id"]] for r in st.rows["test"]}
    if Path(output).exists():
        raise FileExistsError(output)
    table = answer_table(st.rows["test"],pred,{})[["chat_id","target_price"]]
    bd.frame_save(Path(output),table)
    print(output,len(table))
