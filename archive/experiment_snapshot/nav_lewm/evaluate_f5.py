"""Full held-out evaluation and within-model action intervention for F5.

The shuffled control permutes whole action histories globally, independently
of the image clips.  It is a diagnostic, not an estimate of policy success.
"""
import argparse
import json
import os
from pathlib import Path

import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from utils import get_column_normalizer, get_img_preprocessor


def dataset(path, keys, frameskip: int):
    return swm.data.load_dataset(
        path, format="hdf5", num_steps=4, frameskip=frameskip,
        keys_to_load=keys, keys_to_cache=["action"], transform=None,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--representation", choices=("continuous", "discrete"), default="continuous")
    parser.add_argument(
        "--data-root", type=Path,
        default=Path("/scratch/xf810/lewm_data/interndata_v05mini_7scene_lewm_hdf5"),
    )
    parser.add_argument("--dataset-stem", default=None, help="HDF5 stem, e.g. nav_waypoint5")
    parser.add_argument("--model-prefix", default="lewm_vlnce7_f5")
    parser.add_argument("--frameskip", type=int, default=5)
    args = parser.parse_args()
    root = args.data_root
    data_file = args.dataset_stem or f"nav_{args.representation}"
    if args.frameskip < 1:
        parser.error("--frameskip must be positive")
    train = dataset(str(root / f"{data_file}_train.h5"), ["action"], args.frameskip)
    val = dataset(str(root / f"{data_file}_val.h5"), ["pixels", "action"], args.frameskip)
    shuffled = dataset(str(root / f"{data_file}_val.h5"), ["action"], args.frameskip)
    transforms = [get_img_preprocessor(source="pixels", target="pixels", img_size=224)]
    if args.representation == "continuous":
        norm = get_column_normalizer(train, "action", "action")
        transforms.append(norm)
        shuffled.transform = norm
    val.transform = spt.data.transforms.Compose(*transforms)
    assert len(val) == len(shuffled) and len(val) > 1
    generator = torch.Generator().manual_seed(42)
    perm = torch.randperm(len(val), generator=generator).tolist()
    matched = sum(i == j for i, j in enumerate(perm))
    loader = torch.utils.data.DataLoader(val, batch_size=32, num_workers=4, pin_memory=True)
    shuffled_loader = torch.utils.data.DataLoader(
        shuffled, batch_size=32, sampler=perm, num_workers=2, pin_memory=True
    )
    result = {"seed": args.seed, "representation": args.representation, "dataset_stem": data_file,
              "frameskip": args.frameskip,
              "model_prefix": args.model_prefix, "total_validation_clips": len(val),
              "shuffle_seed": 42, "permutation_fixed_points": matched, "models": {}}
    conditions = ("continuous", "no_action") if args.representation == "continuous" else ("discrete",)
    for condition in conditions:
        model_path = f"{args.model_prefix}_{condition}_s{args.seed}/weights_epoch_10.pt"
        model = swm.wm.utils.load_pretrained(model_path).cuda().eval()
        sums = {"matched": 0.0, "shuffled": 0.0, "zero": 0.0,
                "matched_vs_shuffled_prediction": 0.0}
        elements = samples = 0
        with torch.inference_mode():
            for index, (batch, other) in enumerate(zip(loader, shuffled_loader)):
                if args.max_batches and index >= args.max_batches:
                    break
                batch = {k: v.cuda(non_blocking=True) for k, v in batch.items()}
                batch["action"] = torch.nan_to_num(batch["action"], 0.0)
                alt_action = torch.nan_to_num(other["action"].cuda(non_blocking=True), 0.0)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    encoded = model.encode(batch)
                    emb, action = encoded["emb"], encoded["act_emb"]
                    target = emb[:, 1:]
                    if condition == "no_action":
                        action = torch.zeros_like(action)
                    pred = model.predict(emb[:, :3], action[:, :3])
                    if condition != "no_action":
                        alt = model.action_encoder(alt_action)
                        pred_shuffled = model.predict(emb[:, :3], alt[:, :3])
                        pred_zero = model.predict(emb[:, :3], torch.zeros_like(action[:, :3]))
                    else:
                        pred_shuffled = pred_zero = pred
                target, pred = target.float(), pred.float()
                sums["matched"] += (pred - target).square().sum().item()
                sums["shuffled"] += (pred_shuffled.float() - target).square().sum().item()
                sums["zero"] += (pred_zero.float() - target).square().sum().item()
                sums["matched_vs_shuffled_prediction"] += (pred - pred_shuffled.float()).square().sum().item()
                elements += target.numel()
                samples += target.size(0)
        if not elements:
            raise RuntimeError("No validation samples were evaluated")
        result["models"][condition] = {"samples": samples, "elements": elements,
                                      "mse": {k: v / elements for k, v in sums.items()}}
        del model
        torch.cuda.empty_cache()
    result["smoke"] = bool(args.max_batches)
    result["slurm_job_id"] = os.environ.get("SLURM_JOB_ID")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
