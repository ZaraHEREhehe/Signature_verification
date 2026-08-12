"""
Evaluate embedding similarity on the TEST split - held out, never touched until now.
Val was already used in Step 3 to pick the best fine-tuned checkpoint, so reporting
numbers from val would be optimistically biased (we picked the epoch BECAUSE it did
well there). Test has never been involved in choosing anything, so this is the first
honest look at how well either checkpoint generalises.

Compares the raw CEDAR+BHSig260-pretrained checkpoint against the locally fine-tuned
one, side by side, on the same 155 held-out test writers - this directly answers
whether Step 3 helped, using the one split that couldn't have been gamed by either
training run.

======================================================================================
READ BEFORE REPORTING THIS ANYWHERE: our data has ZERO forged signatures (plan section
1). Every "different-writer" number below compares a genuine signature against
ANOTHER REAL PERSON'S genuine signature - a random impostor, not a skilled forgery.
The plan is explicit (section 12) that this is "the flattering number" and that
skilled-forgery error rates typically run 3-5x higher. Do not present the numbers
below as forgery-detection accuracy - they measure something real (can the model tell
different people apart) but not the thing that actually protects against fraud.
======================================================================================

Run:  python evaluate_signatures.py
      python evaluate_signatures.py --checkpoint checkpoint_finetuned_signatures.pth
"""

import argparse
from pathlib import Path

import numpy as np
import torch

import finetune_signatures as ft

BASE_DIR = Path(__file__).parent
PRETRAIN_CKPT = BASE_DIR / "checkpoint_pretrain_cedar_bhsig260.pth"
FINETUNED_CKPT = BASE_DIR / "checkpoint_finetuned_signatures.pth"


def load_model(checkpoint_path):
    model = ft.EmbeddingNet(ft.EMBEDDING_DIM, pretrained_imagenet=False).to(ft.DEVICE)
    ckpt = torch.load(checkpoint_path, map_location=ft.DEVICE, weights_only=False)
    model.load_state_dict(ckpt["backbone_state_dict"], strict=True)
    model.eval()
    return model, ckpt


def embed_writer_pairs(model, writers, batch_size=64):
    """A, B = embeddings of every test writer's first/second genuine crop."""
    names = sorted(writers)
    a_paths = [writers[w][0] for w in names]
    b_paths = [writers[w][1] for w in names]

    def embed_all(paths):
        out = []
        for i in range(0, len(paths), batch_size):
            batch = torch.stack([ft.to_tensor(ft.load_gray(p)) for p in paths[i:i + batch_size]])
            out.append(model(batch.to(ft.DEVICE)))
        return torch.cat(out)

    with torch.no_grad():
        A, B = embed_all(a_paths), embed_all(b_paths)
    return A, B, names


def genuine_and_impostor_similarities(A, B):
    """genuine: each writer's own pair (N values, N = test writers).
    impostor: every writer's first crop against every OTHER writer's first crop
    (N*(N-1) values) - a random-impostor comparison, NOT a forgery comparison."""
    genuine = (A * B).sum(dim=1).cpu().numpy()
    sim_matrix = (A @ A.t()).cpu().numpy()
    n = A.shape[0]
    impostor = sim_matrix[~np.eye(n, dtype=bool)]
    return genuine, impostor


def equal_error_rate(genuine, impostor):
    """Threshold where False Reject Rate (genuine pairs scored below threshold)
    equals False Accept Rate (impostor pairs scored at/above threshold). Scanned
    exactly over the observed score values, not approximated."""
    thresholds = np.unique(np.concatenate([genuine, impostor]))
    best = None
    for t in thresholds:
        frr = (genuine < t).mean()
        far = (impostor >= t).mean()
        gap = abs(frr - far)
        if best is None or gap < best[0]:
            best = (gap, t, far, frr)
    _, t, far, frr = best
    return t, (far + frr) / 2, far, frr


def wilson_ci(k, n, z=1.96):
    """95% Wilson score interval for a proportion k/n - more reliable than the normal
    approximation at small n. Our genuine-pair count (~155) is exactly the kind of
    small sample the plan warns needs an interval, not a bare percentage (section 9:
    'a 5% error rate carries roughly +-2%')."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z ** 2 / n
    center = (p + z ** 2 / (2 * n)) / denom
    margin = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def report(label, model, writers):
    A, B, names = embed_writer_pairs(model, writers)
    genuine, impostor = genuine_and_impostor_similarities(A, B)
    t, eer, far, frr = equal_error_rate(genuine, impostor)

    n_genuine = len(genuine)
    n_frr_errors = int(round(frr * n_genuine))
    frr_lo, frr_hi = wilson_ci(n_frr_errors, n_genuine)
    n_impostor = len(impostor)
    n_far_errors = int(round(far * n_impostor))
    far_lo, far_hi = wilson_ci(n_far_errors, n_impostor)

    print(f"\n===== {label} =====")
    print(f"test writers: {len(names)}  |  genuine pairs: {n_genuine}  |  "
          f"impostor pairs: {n_impostor}")
    print(f"genuine similarity   : mean={genuine.mean():.3f}  std={genuine.std():.3f}  "
          f"p5={np.percentile(genuine, 5):.3f}  median={np.median(genuine):.3f}  "
          f"p95={np.percentile(genuine, 95):.3f}")
    print(f"impostor similarity  : mean={impostor.mean():.3f}  std={impostor.std():.3f}  "
          f"p5={np.percentile(impostor, 5):.3f}  median={np.median(impostor):.3f}  "
          f"p95={np.percentile(impostor, 95):.3f}")
    print(f"threshold (at EER)   : {t:.3f}")
    print(f"EER                  : {eer:.1%}")
    print(f"  false reject rate  : {frr:.1%}  ({n_frr_errors}/{n_genuine})  "
          f"95% CI [{frr_lo:.1%}, {frr_hi:.1%}]")
    print(f"  false accept rate  : {far:.1%}  ({n_far_errors}/{n_impostor})  "
          f"95% CI [{far_lo:.1%}, {far_hi:.1%}]")
    print("  (false accept rate here is against RANDOM IMPOSTORS, not skilled "
          "forgeries - see module docstring)")

    return {
        "label": label, "genuine": genuine, "impostor": impostor,
        "threshold": t, "eer": eer, "far": far, "frr": frr,
        "n_genuine": n_genuine, "n_impostor": n_impostor,
        "frr_ci": (frr_lo, frr_hi), "far_ci": (far_lo, far_hi),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=None,
                     help="evaluate only this checkpoint, instead of both side by side")
    args = ap.parse_args()

    test_writers = ft.load_writers("test")
    print(f"test writers (>=2 OK crops): {len(test_writers)}")

    if args.checkpoint:
        model, ckpt = load_model(Path(args.checkpoint))
        report(Path(args.checkpoint).name, model, test_writers)
        return

    results = []
    for label, path in [("PRETRAINED ONLY (CEDAR+BHSig260, no local fine-tuning)", PRETRAIN_CKPT),
                         ("FINE-TUNED (Step 3, local data)", FINETUNED_CKPT)]:
        if not path.exists():
            print(f"\nskipping {label}: {path.name} not found")
            continue
        model, ckpt = load_model(path)
        results.append(report(label, model, test_writers))

    if len(results) == 2:
        pre, fine = results
        print("\n===== SUMMARY: did Step 3 fine-tuning help, on held-out test data =====")
        print(f"EER  pretrained-only: {pre['eer']:.1%}   fine-tuned: {fine['eer']:.1%}   "
              f"({'improved' if fine['eer'] < pre['eer'] else 'did not improve'})")
        print(f"genuine mean similarity  pretrained-only: {pre['genuine'].mean():.3f}   "
              f"fine-tuned: {fine['genuine'].mean():.3f}")
        print(f"impostor mean similarity pretrained-only: {pre['impostor'].mean():.3f}   "
              f"fine-tuned: {fine['impostor'].mean():.3f}")


if __name__ == "__main__":
    main()
