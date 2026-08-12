"""
Ad-hoc comparison tool: given raw signature images NOT part of this project's
pipeline - new scans, phone photos, anything - runs them through the exact same B4
cleaning (sigproc.preprocess()) and the fine-tuned Stage C model, and reports a
similarity score. Use this to spot-check the model on signatures it has never seen
and report real numbers, separate from the formal evaluate_signatures.py run.

IMPORTANT: preprocessing here is real, not skipped. A raw phone photo or scan of a
signature goes through the exact same red-removal/deskew/trim/resize pipeline used
everywhere else in this project. Comparing un-cleaned images against a model trained
on cleaned ones gives meaningless scores - this is the same "enrolment and
verification must use identical cleaning" rule from sigproc.py's own docstring.

Two modes:

  Single pair:
    python compare_signatures.py sig1.jpg sig2.jpg

  A folder of people - one subfolder per person, 2+ images each:
    python compare_signatures.py test_signatures/
      test_signatures/
        Alice/  a1.jpg  a2.jpg
        Bob/    b1.png  b2.png
    Reports every same-person pair and every different-person pair, plus a
    PASS/FLAG call against the reference threshold below.

The reference threshold (0.180) is the EER threshold found by evaluate_signatures.py
on the fine-tuned checkpoint against the held-out test split - NOT a calibrated
production threshold. Setting a real threshold against an agreed risk budget is
Stage D's job (not yet built) - treat PASS/FLAG here as illustrative, not a
verdict to act on.

Run:  python compare_signatures.py sig1.jpg sig2.jpg
      python compare_signatures.py path/to/folder/
      python compare_signatures.py path/to/folder/ --checkpoint checkpoint_pretrain_cedar_bhsig260.pth
"""

import argparse
import itertools
from pathlib import Path

import torch

import finetune_signatures as ft
import sigproc

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
DEFAULT_CHECKPOINT = Path(__file__).parent / "checkpoint_finetuned_signatures.pth"
REFERENCE_THRESHOLD = 0.180  # see module docstring - a reference point, not a
                              # calibrated production threshold


def load_model(checkpoint_path):
    model = ft.EmbeddingNet(ft.EMBEDDING_DIM, pretrained_imagenet=False).to(ft.DEVICE)
    ckpt = torch.load(checkpoint_path, map_location=ft.DEVICE, weights_only=False)
    model.load_state_dict(ckpt["backbone_state_dict"], strict=True)
    model.eval()
    return model, ckpt


@torch.no_grad()
def embed_image(model, path):
    bgr = sigproc.load_bgr(path)
    canvas, meta = sigproc.preprocess(bgr)
    tensor = ft.to_tensor(canvas).unsqueeze(0).to(ft.DEVICE)
    return model(tensor)[0], meta


def similarity(emb_a, emb_b):
    return (emb_a * emb_b).sum().item()


def verdict(sim):
    return "PASS (>= ref. threshold)" if sim >= REFERENCE_THRESHOLD else "FLAG (< ref. threshold)"


def discover_people(root):
    people = {}
    for d in sorted(root.iterdir()):
        if not d.is_dir():
            continue
        imgs = sorted(p for p in d.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        if imgs:
            people[d.name] = imgs
    return people


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+",
                     help="two image files, OR one folder of per-person subfolders")
    ap.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    args = ap.parse_args()

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise SystemExit(f"Missing checkpoint {ckpt_path}.")
    model, ckpt = load_model(ckpt_path)
    print(f"model: {ckpt_path.name}  (val_gap {ckpt.get('val_gap', float('nan')):.3f})")
    print(f"reference threshold: {REFERENCE_THRESHOLD} "
          f"(Stage C evaluation EER point - not a calibrated production threshold)\n")

    paths = [Path(p) for p in args.paths]

    # ---- single-pair mode ----
    if len(paths) == 2 and all(p.is_file() for p in paths):
        emb_a, _ = embed_image(model, paths[0])
        emb_b, _ = embed_image(model, paths[1])
        sim = similarity(emb_a, emb_b)
        print(f"{paths[0].name}  vs  {paths[1].name}")
        print(f"similarity: {sim:.3f}   {verdict(sim)}")
        return

    # ---- folder-of-people mode ----
    if len(paths) == 1 and paths[0].is_dir():
        people = discover_people(paths[0])
        if len(people) < 2:
            raise SystemExit(
                f"Found {len(people)} person folder(s) under {paths[0]} - need at least 2 "
                f"(one subfolder per person, e.g. {paths[0]}/Alice/, {paths[0]}/Bob/)."
            )
        print(f"people found: {len(people)}")
        for name, imgs in people.items():
            print(f"  {name}: {len(imgs)} image(s)")
        print()

        embeddings = {name: [(img, embed_image(model, img)[0]) for img in imgs]
                      for name, imgs in people.items()}

        same_sims, diff_sims = [], []

        print("----- SAME PERSON -----")
        for name, embs in embeddings.items():
            if len(embs) < 2:
                continue
            for (path_a, emb_a), (path_b, emb_b) in itertools.combinations(embs, 2):
                sim = similarity(emb_a, emb_b)
                same_sims.append(sim)
                print(f"  {name}: {path_a.name} vs {path_b.name}  ->  {sim:.3f}   {verdict(sim)}")

        print("\n----- DIFFERENT PEOPLE -----")
        for (name_a, embs_a), (name_b, embs_b) in itertools.combinations(embeddings.items(), 2):
            for path_a, emb_a in embs_a:
                for path_b, emb_b in embs_b:
                    sim = similarity(emb_a, emb_b)
                    diff_sims.append(sim)
                    print(f"  {name_a}/{path_a.name} vs {name_b}/{path_b.name}  "
                          f"->  {sim:.3f}   {verdict(sim)}")

        if same_sims:
            print(f"\nsame-person similarity     : mean={sum(same_sims) / len(same_sims):.3f}  "
                  f"min={min(same_sims):.3f}  max={max(same_sims):.3f}  n={len(same_sims)}")
        if diff_sims:
            print(f"different-people similarity: mean={sum(diff_sims) / len(diff_sims):.3f}  "
                  f"min={min(diff_sims):.3f}  max={max(diff_sims):.3f}  n={len(diff_sims)}")
        return

    raise SystemExit(
        "Usage:\n"
        "  python compare_signatures.py sig1.jpg sig2.jpg              (single pair)\n"
        "  python compare_signatures.py path/to/folder/                (folder of per-person subfolders)"
    )


if __name__ == "__main__":
    main()
