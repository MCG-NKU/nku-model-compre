#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Evaluate COD / SOD metrics on predicted masks:
  MAE, E-measure, S-measure, Weighted F-measure, max F-measure

This uses py_sod_metrics (same as your existing metric script).
"""
from __future__ import annotations

import os
import re
import argparse

import cv2
from tqdm import tqdm
from py_sod_metrics import MAE, Emeasure, Smeasure, WeightedFmeasure, Fmeasure

PRED_EXTS = [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]


def find_pred(pred_dir: str, gt_filename: str):
    base = os.path.splitext(gt_filename)[0]
    for ext in PRED_EXTS:
        cand = os.path.join(pred_dir, base + ext)
        if os.path.exists(cand):
            return cand
    direct = os.path.join(pred_dir, gt_filename)
    if os.path.exists(direct):
        return direct
    return None


def extract_model_name_from_path(pred_dir: str) -> str:
    """从pred_dir路径中提取模型名字"""
    patterns = [
        r"(CFRN_\w+_w\d+a\d+)",  # CFRN_xxx_wXaX
        r"(CFRN_\w+)",          # CFRN_xxx
        r"(w\d+a\d+)",          # wXaX
    ]

    norm_path = os.path.normpath(pred_dir)
    path_parts = norm_path.split(os.sep)

    for pattern in patterns:
        match = re.search(pattern, norm_path)
        if match:
            return match.group(1)

    search_parts = path_parts[-3:]
    for part in search_parts:
        for pattern in patterns:
            match = re.search(pattern, part)
            if match:
                return match.group(1)

    return "unname"


def parse_args():
    p = argparse.ArgumentParser("Eval COD metrics")
    p.add_argument("--gt_dir", type=str, required=True, help="GT directory (grayscale)")
    p.add_argument("--pred_dir", type=str, required=True, help="Pred directory (grayscale)")
    p.add_argument("--save_txt", type=str, default=None, help="append results to txt")
    return p.parse_args()


def main():
    opt = parse_args()
    gt_dir = opt.gt_dir
    pred_dir = opt.pred_dir
    assert os.path.isdir(gt_dir), gt_dir
    assert os.path.isdir(pred_dir), pred_dir

    gt_list = sorted(os.listdir(gt_dir))

    WFM = WeightedFmeasure()
    SM = Smeasure()
    EM = Emeasure()
    M = MAE()
    FM = Fmeasure()  # for max F-measure

    valid = 0

    model_name = extract_model_name_from_path(pred_dir)
    print(f"Evaluating model: {model_name}")

    for gt_name in tqdm(gt_list, desc="Eval", total=len(gt_list)):
        gt_path = os.path.join(gt_dir, gt_name)
        pred_path = find_pred(pred_dir, gt_name)
        if pred_path is None:
            continue

        gt = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
        pred = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)
        if gt is None or pred is None:
            continue

        if pred.shape != gt.shape:
            pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR)

        WFM.step(pred=pred, gt=gt)
        SM.step(pred=pred, gt=gt)
        EM.step(pred=pred, gt=gt)
        M.step(pred=pred, gt=gt)
        FM.step(pred=pred, gt=gt)
        valid += 1

    sm = float(SM.get_results()["sm"])
    wfm = float(WFM.get_results()["wfm"])
    mean_em = float(EM.get_results()["em"]["curve"].mean())
    mae = float(M.get_results()["mae"])

    # max F-measure: take maximum over the F-measure curve
    fm_res = FM.get_results()["fm"]
    # py_sod_metrics commonly returns {"curve": np.ndarray, "adp": float}
    if isinstance(fm_res, dict) and "curve" in fm_res:
        max_fm = float(fm_res["curve"].max())
    else:
        # fallback if structure differs
        try:
            max_fm = float(fm_res.max())
        except Exception:
            max_fm = float("nan")

    results = {
        "NumSamples": valid,
        "Smeasure": sm,
        "wFmeasure": wfm,
        "maxFmeasure": max_fm,
        "meanEm": mean_em,
        "MAE": mae,
    }
    print(results)

    if opt.save_txt is not None:
        os.makedirs(os.path.dirname(opt.save_txt), exist_ok=True)
        with open(opt.save_txt, "a", encoding="utf-8") as f:
            # f.write(f"Model: {model_name}\n")
            f.write(f"PredDir: {pred_dir}\n")
            f.write(
                f"Metrics: S-measure={results['Smeasure']:.4f}, "
                f"wF-measure={results['wFmeasure']:.4f}, "
                f"meanEm={results['meanEm']:.4f}, "
                f"maxFm={results['maxFmeasure']:.4f}, "
                f"MAE={results['MAE']:.4f}\n"
            )
            # f.write(f"NumSamples: {results['NumSamples']}\n")
            f.write("-" * 50 + "\n")


if __name__ == "__main__":
    main()
