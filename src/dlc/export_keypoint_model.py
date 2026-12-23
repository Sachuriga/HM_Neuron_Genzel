"""Turn DeepLabCut 3 (PyTorch) keypoint models into files the tracker can run without DeepLabCut.

Run this once per new model, in the Python environment that has DeepLabCut:

    python src/dlc/export_keypoint_model.py <out_folder> <train_folder> [<train_folder> ...]

Each <train_folder> holds pytorch_config.yaml and snapshot-best-*.pt. The out folder gets one
file per model (torch.export, .pt2) and keypoints.json (points, frame size, files). Give several models
and the tracker lets them vote. To use another model later, export it to a new folder and set
KEYPOINT_MODEL_PATH in hm_tracker_paths.txt to that folder; nothing else changes.
"""
import argparse
import glob
import json
import os
import re

import torch
import yaml

POINTS = ("snout leftear rightear midbrain neck leftshoulder rightshoulder upperback midbody "
          "lefthip righthip lowerback tailbase").split()


class Keypoints(torch.nn.Module):
    """Pictures (n, 3, S, S), RGB, 0..1 -> points (n, k, 2) in picture pixels and certainty (n, k).

    The same arithmetic as DeepLabCut's single-animal predictor: highest cell of each heatmap,
    then the learned offset inside that cell."""

    def __init__(self, model, stride, std, n_points):
        super().__init__()
        self.model, self.stride, self.std, self.k = model, float(stride), float(std), n_points
        self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer("scale", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))

    def forward(self, x):
        o = self.model((x - self.mean) / self.scale)["bodypart"]
        hm, lr = o["heatmap"][:, :self.k], o["locref"][:, :2 * self.k]
        n, _, h, w = hm.shape
        v, j = hm.flatten(2).max(2)
        cell = torch.stack([j % w, torch.div(j, w, rounding_mode="floor")], -1).to(x.dtype)
        off = lr.reshape(n, self.k, 2, h * w).gather(3, j[:, :, None, None].expand(-1, -1, 2, 1))[..., 0]
        return cell * self.stride + self.stride / 2 + off * self.std, v.clamp(0, 1)


def load(folder):
    from deeplabcut.pose_estimation_pytorch.config import read_config_as_dict
    from deeplabcut.pose_estimation_pytorch.models import PoseModel
    cfg = read_config_as_dict(os.path.join(folder, "pytorch_config.yaml"))
    best = max(glob.glob(os.path.join(folder, "snapshot-best-*.pt")),
               key=lambda p: int(re.findall(r"\d+", os.path.basename(p))[-1]))
    model = PoseModel.build(cfg["model"])
    model.load_state_dict(torch.load(best, map_location="cpu", weights_only=False)["model"])
    head = cfg["model"]["heads"]["bodypart"]["predictor"]
    if head.get("apply_sigmoid", False):
        raise SystemExit("this export does not support predictors with apply_sigmoid")
    return Keypoints(model.eval(), model.get_stride("bodypart"), head.get("locref_std", 7.2801), len(POINTS)).eval(), best


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("out")
    a.add_argument("train_folders", nargs="+")
    a.add_argument("--size", type=int, default=256, help="side of the pictures the model was trained on")
    a.add_argument("--window", type=float, default=106, help="side of the cut-out in camera pixels")
    a.add_argument("--votes", type=int, default=1, help="how many of the models vote in step 4 (KEYPOINT_MODELS overrides it)")
    args = a.parse_args()
    os.makedirs(args.out, exist_ok=True)
    files = []
    for folder in args.train_folders:
        net, best = load(folder)
        # torch.export, not TorchScript: the scripted HRNet needs minutes to warm up
        x = torch.rand(4, 3, args.size, args.size)
        with torch.no_grad():
            ep = torch.export.export(net, (x,), strict=False,
                                     dynamic_shapes={"x": {0: torch.export.Dim("n", min=1, max=1024)}})
            m = ep.module()
            y = torch.rand(5, 3, args.size, args.size)
            d = max(float((p - q).abs().max()) for p, q in zip(net(y), m(y)))
        name = os.path.basename(os.path.normpath(folder)) + ".pt2"
        torch.export.save(ep, os.path.join(args.out, name))
        files.append(name)
        print(f"{name}: from {best}; largest difference to the original {d:.2e}")
    with open(os.path.join(args.out, "keypoints.json"), "w") as h:
        json.dump(dict(points=POINTS, size=args.size, window=args.window, files=files, votes=args.votes,
                       normalize_brightness=True, source=[os.path.abspath(f) for f in args.train_folders]), h, indent=1)


if __name__ == "__main__":
    main()
