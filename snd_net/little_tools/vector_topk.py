import re, torch, torch.nn.functional as F
txt = open("docs/game_rules/EFFECTS_AND_KEYWORDS.md", encoding="utf-8").read()
kw_line = [l for l in txt.splitlines() if "治疗" in l and "顺劈" in l][0]
names = re.findall(r"`([^`]+)`", kw_line)

ckpt = torch.load("/home/thecatist/data/QQ Files/snd_net_u1500.pt", map_location="cpu", weights_only=True)
sd = ckpt["model"]
if "eff_enc.kw_res_emb.weight" in sd and isinstance(ckpt.get("cfg"), dict):
    from snd_net.model import ModelConfig, SNDEntityTransformer
    raw_cfg = dict(ckpt["cfg"])
    if isinstance(raw_cfg.get("kw_specs"), list):
        raw_cfg["kw_specs"] = tuple(tuple(int(x) for x in r) for r in raw_cfg["kw_specs"])
    m = SNDEntityTransformer(ModelConfig(**raw_cfg))
    m.load_state_dict(sd, strict=True)
    W = m.eff_enc.kw_table().detach()[1:1+len(names)]
else:
    W = sd["eff_enc.kw_emb.weight"][1:1+len(names)]
Wn = F.normalize(W, dim=-1)
sim = Wn @ Wn.T

for target in ["四次使用", "超越使用", "超越生长", "死亡","如三"]:
    idx = names.index(target)
    vals, idxs = torch.topk(sim[idx], k=6)
    top = [(names[j], round(float(v), 3)) for j, v in zip(idxs.tolist(), vals.tolist()) if j != idx][:5]
    print(f"{target}: {top}")