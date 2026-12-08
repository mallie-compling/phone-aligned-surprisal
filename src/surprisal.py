"""Per-token surprisal of every clip under each prediction head.

--model trained: pretrained AuriStream 1B (LibriLight).
--model random:  the same architecture with randomly initialised weights.
Writes results/<model>/surprisal.npz: one (tokens x heads) float16 matrix per clip, key
"<condition>/<sentence_id>". Row t holds the surprisal of token t; head k predicts it from tokens up to t - k.
"""
import argparse

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoConfig, AutoModel

from audio import read_wav
from config import (DATA, MODEL_REPO, MODEL_REVISION, MODELS, RANDOM_INIT_SEED, RESULTS, SR, TOKENIZER_REPO,
                    TOKENIZER_REVISION)


def device(name: str) -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load(model: str, dev: str):
    cfg = AutoConfig.from_pretrained(MODEL_REPO, revision=MODEL_REVISION, trust_remote_code=True)
    cfg.tie_word_embeddings = False
    if model == "trained":
        lm = AutoModel.from_pretrained(MODEL_REPO, revision=MODEL_REVISION, config=cfg, trust_remote_code=True,
                                       torch_dtype=torch.float32)
    else:
        torch.manual_seed(RANDOM_INIT_SEED)
        lm = AutoModel.from_config(cfg, trust_remote_code=True, torch_dtype=torch.float32)
    tok = AutoModel.from_pretrained(TOKENIZER_REPO, revision=TOKENIZER_REVISION, trust_remote_code=True,
                                    torch_dtype=torch.float32)
    return lm.to(dev).eval(), tok.to(dev).eval()


@torch.no_grad()
def surprisal_matrix(lm, tok, wav: np.ndarray, dev: str) -> np.ndarray:
    ids = tok(torch.from_numpy(wav).to(dev), sample_rate=SR, pad=True, return_tensors="pt").input_values
    ids = ids.long().reshape(1, -1).to(dev)
    out = lm(ids[:, :-1], tgt=ids[:, 1:], output_logits=True, return_dict=True)
    logits = out.logits if hasattr(out, "logits") else out["logits"]
    if torch.is_tensor(logits):
        logits = [logits]
    T = ids.size(1)
    M = np.full((T, len(logits)), np.nan, dtype=np.float32)
    for k, head in enumerate(logits):
        target = ids[0, 1 + k:]
        n = min(head.size(1), target.size(0))
        s = torch.nn.functional.cross_entropy(head[0, :n].float(), target[:n], reduction="none")
        M[1 + k:1 + k + n, k] = s.cpu().numpy()
    return M


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, required=True)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = device(args.device)
    lm, tok = load(args.model, dev)
    clips = pd.read_csv(DATA / "clips.csv", dtype={"sentence_id": str})
    out = {}
    for r in tqdm(clips.itertuples(index=False), total=len(clips), desc=args.model):
        M = surprisal_matrix(lm, tok, read_wav(DATA / "clips" / r.condition / f"{r.sentence_id}.wav"), dev)
        if not np.isfinite(M[1:, 0]).all():
            raise RuntimeError(f"non-finite surprisal in {r.condition}/{r.sentence_id}")
        out[f"{r.condition}/{r.sentence_id}"] = M.astype(np.float16)
    path = RESULTS / args.model / "surprisal.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)
    print(f"{len(out)} clips -> {path}")


if __name__ == "__main__":
    main()
