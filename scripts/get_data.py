from datasets import load_dataset
import json, os
for name, cfg, out in [("uoft-cs/cifar10", None, "datasets/cifar10"),
                       ("openai/gsm8k", "main", "datasets/gsm8k"),
                       ("tatsu-lab/alpaca", None, "datasets/alpaca")]:
    ds = load_dataset(name, cfg) if cfg else load_dataset(name)
    ds.save_to_disk(out)
    print(name, ds)
    os.makedirs(out+"/samples", exist_ok=True)
    ex = ds["train"].select(range(3))
    recs = [{k:(v if k!="img" else f"<PIL image {v.size}>") for k,v in r.items()} for r in ex]
    json.dump(recs, open(out+"/samples/samples.json","w"), indent=2, default=str)
