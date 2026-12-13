"""Run B/D stages from the project root without Jupyter."""
import argparse
from pathlib import Path
import experiment_bd as bd
import experiment_b as b
import experiment_d as d


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("check","train-b","predict-b","oof","qwen","train-d","predict-d","answer-b","answer-d"))
    parser.add_argument("--root",type=Path,default=Path("."))
    parser.add_argument("--series",default="01")
    parser.add_argument("--device",choices=bd.DEVICES,default="auto")
    parser.add_argument("--vertical",choices=bd.rc.VERTICALS)
    parser.add_argument("--weights",type=Path)
    parser.add_argument("--jobs",nargs="+",choices=("inner","u3","p6","k5","r2","b5"),default=["inner","u3","p6","k5","r2","b5"])
    parser.add_argument("--qa-dir",type=Path)
    parser.add_argument("--qwen-dir",type=Path)
    parser.add_argument("--online",action="store_true")
    parser.add_argument("--iterations",type=int,default=400)
    parser.add_argument("--folder",type=Path)
    parser.add_argument("--choices",type=Path,help="JSON map of each vertical to a B row index or D method")
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    st = bd.Study(args.root,args.device,args.series,offline=not args.online,qa_dir=args.qa_dir)
    if args.action=="check":
        st.status(bd.MODES)
    elif args.action=="train-b":
        for v in ([args.vertical] if args.vertical else bd.rc.VERTICALS):
            b.run_vertical(st,v)
            print(b.compare(st,v))
        b.finish(st)
    elif args.action=="predict-b":
        if not (args.output and args.weights):
            parser.error("--weights epoch_XX.pt --output test.jsonl.gz")
        cfg = bd.json_read(args.weights.parent/"settings.json")
        tok,net = bd.restore_pt(args.weights.parent,args.weights,st.device)
        rows = [r for r in st.rows["test"] if r["vertical"]==cfg["vertical"]]
        batch = bd.inputs(st,cfg["origin"],tok,rows,st.top["test"],False)
        bd.ec.save_records(args.output,bd.ec.predict(net,cfg["mode"],batch,rows,st.bs),rows)
    elif args.action=="oof":
        for name in args.jobs:
            bd.oof(st,name)
    elif args.action=="qwen":
        import experiment_d_qwen
        experiment_d_qwen.run(st,args.qwen_dir,args.online)
    elif args.action in {"train-d","predict-d"}:
        print(d.run(st,iterations=args.iterations,replay=args.action=="predict-d")[1])
    else:
        if not args.choices:
            parser.error("--choices required")
        choices = bd.json_read(args.choices)
        target = args.output or Path("answer.csv")
        if args.action=="answer-b":
            b.answer(st,choices,target)
        else:
            if not args.folder:
                parser.error("--folder required")
            d.answer(st,args.folder,choices,target)
    if st.errors:
        raise RuntimeError(st.errors)


if __name__=="__main__":
    main()
