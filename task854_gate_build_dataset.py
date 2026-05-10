import argparse
import json
import os

from build_task63_dataset import pick_device
from task800_pipeline import load_simulator
from task850_dataset import load_dual_teacher_payload
from task851_selector_pipeline import load_checkpoint as load_selector_checkpoint
from task852_gate_dataset import save_gate_dataset_payload
from task854_gate_dataset import build_hard_pruned_gate_dataset_from_selector


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Build hard-pruned gate distill dataset")
    parser.add_argument("--simulator-path", required=True)
    parser.add_argument("--dual-teacher-path", required=True)
    parser.add_argument("--selector-checkpoint-path", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--summary-json", default="")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--pos-sample-weight", type=float, default=4.0)
    parser.add_argument("--neg-sample-weight", type=float, default=1.0)
    parser.add_argument("--gain-scale", type=float, default=50.0)
    parser.add_argument("--margin-scale", type=float, default=10.0)
    parser.add_argument("--top1-prob-scale", type=float, default=10.0)
    parser.add_argument("--pos-adv-min", type=float, default=0.01)
    parser.add_argument("--pos-prob-min", type=float, default=0.55)
    parser.add_argument("--pos-margin-min", type=float, default=0.01)
    parser.add_argument("--pos-entropy-max", type=float, default=0.75)
    parser.add_argument("--neg-adv-max", type=float, default=0.0)
    args = parser.parse_args()

    device = pick_device(args.device)
    sim_payload = load_simulator(args.simulator_path)
    dual_teacher_payload = load_dual_teacher_payload(args.dual_teacher_path)
    selector_ckpt, selector_model = load_selector_checkpoint(args.selector_checkpoint_path, device=device)
    payload = build_hard_pruned_gate_dataset_from_selector(
        sim_payload,
        dual_teacher_payload,
        selector_model=selector_model,
        selector_scaler=selector_ckpt["scaler"],
        action_values_deg=selector_ckpt["selector_action_values_deg"],
        action_ids_nonhold=dual_teacher_payload["selector_action_ids_nonhold"],
        pos_sample_weight=args.pos_sample_weight,
        neg_sample_weight=args.neg_sample_weight,
        gain_scale=args.gain_scale,
        margin_scale=args.margin_scale,
        top1_prob_scale=args.top1_prob_scale,
        pos_adv_min=args.pos_adv_min,
        pos_prob_min=args.pos_prob_min,
        pos_margin_min=args.pos_margin_min,
        pos_entropy_max=args.pos_entropy_max,
        neg_adv_max=args.neg_adv_max,
        device=device,
    )
    payload["meta"]["selector_checkpoint_path"] = str(args.selector_checkpoint_path)
    ensure_dir(os.path.dirname(args.output_path))
    save_gate_dataset_payload(args.output_path, payload)
    summary = {
        "output_path": args.output_path,
        "dataset_mode": payload["meta"]["dataset_mode"],
        "input_dim": int(payload["meta"]["input_dim"]),
        "num_train_samples": int(len(payload["train_samples"])),
        "num_val_samples": int(len(payload["val_samples"])),
        "train_summary": payload["train_summary"],
        "val_summary": payload["val_summary"],
    }
    if args.summary_json:
        ensure_dir(os.path.dirname(args.summary_json))
        with open(args.summary_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
