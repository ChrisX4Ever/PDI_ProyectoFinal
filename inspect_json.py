import json
from pathlib import Path

train_json = Path("data/ds2_dense/deepscores_train.json")
with open(train_json, "r", encoding="utf-8") as f:
    data = json.load(f)

print("Claves principales del JSON:", list(data.keys()))

raw_anns = data.get("annotations") or data.get("anns")
anns_iter = raw_anns.values() if isinstance(raw_anns, dict) else raw_anns

raw_cats = data["categories"]
if isinstance(raw_cats, dict):
    id_to_name = {str(k): v["name"] for k, v in raw_cats.items()}
else:
    id_to_name = {str(c["id"]): c["name"] for c in raw_cats}

counts = {}
for ann in anns_iter:
    cid = ann.get("cat_id", ann.get("category_id"))
    if isinstance(cid, list):
        cid = cid[0]
    if cid is not None:
        name = id_to_name.get(str(cid), f"unknown_{cid}")
        counts[name] = counts.get(name, 0) + 1

print(f"\nTotal de imágenes: {len(data['images'])}")
print(f"Total de anotaciones: {sum(counts.values())}")
print("\nTop 25 clases en deepscores_train.json:")
for name, c in sorted(counts.items(), key=lambda x: x[1], reverse=True)[:25]:
    print(f"  {name:32s}: {c}")