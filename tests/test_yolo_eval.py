"""Unit tests for YOLO driving evaluation class-ID mapping, metrics, and guardrails."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
for _p in (str(REPO_ROOT), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval_yolo_drive import (  # noqa: E402
    CANONICAL_CLASSES,
    IOU_THRESHOLDS,
    build_model_to_canonical_map,
    compute_ap_101,
    compute_iou_matrix,
    compute_operational_metrics,
    compute_standard_map_metrics,
    main as eval_main,
    match_predictions_to_gt_multi_iou,
)


class TestYoloEvalTool(unittest.TestCase):
    """Verify class-ID remapping invariance, metric separation, and split guardrails."""

    def test_class_mapping_coco_vs_finetuned_vs_shuffled(self) -> None:
        coco_names = {
            0: "person",
            1: "bicycle",
            2: "car",
            3: "motorcycle",
            4: "airplane",
            5: "bus",
            6: "train",
            7: "truck",
            9: "traffic light",
        }
        ft_names = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 4: "bus", 5: "truck"}
        shuffled_bdd_names = {10: "truck", 20: "bike", 30: "motor", 40: "bus", 50: "car", 60: "person"}

        m_coco = build_model_to_canonical_map(coco_names)
        m_ft = build_model_to_canonical_map(ft_names)
        m_shuf = build_model_to_canonical_map(shuffled_bdd_names)

        self.assertEqual(m_coco, {0: 0, 1: 1, 2: 2, 3: 3, 5: 4, 7: 5})
        self.assertEqual(m_ft, {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5})
        self.assertEqual(m_shuf, {60: 0, 20: 1, 50: 2, 30: 3, 40: 4, 10: 5})

        # Missing required class must raise ValueError
        with self.assertRaises(ValueError):
            build_model_to_canonical_map({0: "person", 1: "car"})

    def test_identical_metrics_across_different_model_class_ids(self) -> None:
        # Ground truth in canonical IDs: person(0), bus(4), truck(5)
        gts = [
            {
                "boxes": np.array(
                    [[10, 10, 50, 90], [100, 100, 300, 220], [400, 100, 550, 200]],
                    dtype=np.float32,
                ),
                "cls": np.array([0, 4, 5], dtype=np.int64),
            }
        ]
        # Identical predicted boxes emitted by COCO model (cls 0, 5, 7 + extra low-conf car 2)
        # vs fine-tuned model (cls 0, 4, 5 + extra low-conf car 2)
        coco_map = build_model_to_canonical_map(
            {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
        )
        ft_map = build_model_to_canonical_map(
            {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 4: "bus", 5: "truck"}
        )

        boxes = np.array(
            [
                [10, 10, 50, 90],      # exact person
                [102, 100, 298, 220],  # high-IoU bus
                [400, 100, 550, 200],  # exact truck
                [600, 100, 680, 150],  # low-conf FP car (0.20 -> excluded at op conf=0.4)
            ],
            dtype=np.float32,
        )
        scores = np.array([0.92, 0.85, 0.78, 0.20], dtype=np.float32)

        coco_raw_cls = np.array([0, 5, 7, 2], dtype=np.int64)
        ft_raw_cls = np.array([0, 4, 5, 2], dtype=np.int64)

        preds_coco = [{"boxes": boxes, "scores": scores, "cls": np.array([coco_map[int(c)] for c in coco_raw_cls])}]
        preds_ft = [{"boxes": boxes, "scores": scores, "cls": np.array([ft_map[int(c)] for c in ft_raw_cls])}]

        map_coco = compute_standard_map_metrics(preds_coco, gts)
        map_ft = compute_standard_map_metrics(preds_ft, gts)
        self.assertEqual(map_coco, map_ft)
        self.assertEqual(map_coco["mAP50"], 1.0)
        self.assertGreater(map_coco["mAP50_95"], 0.95)

        # Operational conf >= 0.4 filters out the 0.20 car FP
        op_coco_preds = [{"boxes": boxes[:3], "scores": scores[:3], "cls": preds_coco[0]["cls"][:3]}]
        op_ft_preds = [{"boxes": boxes[:3], "scores": scores[:3], "cls": preds_ft[0]["cls"][:3]}]
        op_coco = compute_operational_metrics(op_coco_preds, gts)
        op_ft = compute_operational_metrics(op_ft_preds, gts)
        self.assertEqual(op_coco, op_ft)
        self.assertEqual(op_coco["micro"]["tp"], 3)
        self.assertEqual(op_coco["micro"]["fp"], 0)
        self.assertEqual(op_coco["micro"]["fn"], 0)
        self.assertEqual(op_coco["micro"]["precision"], 1.0)
        self.assertEqual(op_coco["micro"]["recall"], 1.0)

    def test_rider_diagnostic_counts_unmapped_rider_overlap(self) -> None:
        gts = [{"boxes": np.zeros((0, 4), dtype=np.float32), "cls": np.zeros((0,), dtype=np.int64)}]
        preds = [
            {
                "boxes": np.array([[100, 100, 150, 200]], dtype=np.float32),
                "scores": np.array([0.80], dtype=np.float32),
                "cls": np.array([0], dtype=np.int64),  # person
            }
        ]
        riders = [np.array([[102, 100, 148, 200]], dtype=np.float32)]
        res = compute_operational_metrics(preds, gts, per_image_rider_boxes=riders)
        self.assertEqual(res["micro"]["fp"], 1)
        self.assertEqual(res["diagnostics"]["person_fp_matching_unmapped_rider"], 1)

    def test_final_test_split_guardrail(self) -> None:
        with self.assertRaises(SystemExit) as ctx:
            eval_main(
                [
                    "--weights",
                    "yolo11n.pt",
                    "--dataset-root",
                    "nonexistent",
                    "--split",
                    "test",
                    "--out",
                    "out.json",
                ]
            )
        self.assertIn("allow-final-test", str(ctx.exception))

    def test_cross_check_against_ultralytics_official_ap_and_matching(self) -> None:
        """Cross-check greedy IoU matching and 101-pt AP against Ultralytics official metrics."""
        try:
            import torch
            from ultralytics.utils.metrics import _match_iou, ap_per_class
        except ImportError:
            self.skipTest("ultralytics/torch not installed in this Python environment")

        # Two images with:
        # - duplicate predictions on the same GT (second must be FP)
        # - missed GT (max_recall < 1.0, catches linear tail inflation bug)
        # - pure FP prediction
        # - partial IoU (~0.68: matches IoU 0.50..0.65, misses 0.70..0.95)
        # - multiple classes (person=0, car=2, truck=5)
        gts = [
            {
                "boxes": np.array(
                    [
                        [10, 10, 50, 90],    # person GT 0 (matched twice -> 1 TP, 1 FP)
                        [100, 10, 140, 90],  # person GT 1 (missed -> max_recall = 0.5)
                        [200, 100, 300, 200],  # car GT 0 (partial IoU ~0.68)
                    ],
                    dtype=np.float32,
                ),
                "cls": np.array([0, 0, 2], dtype=np.int64),
            },
            {
                "boxes": np.array(
                    [
                        [20, 20, 120, 120],   # car GT 1 (exact match)
                        [300, 50, 450, 180],  # truck GT 0 (exact match)
                        [500, 50, 620, 180],  # truck GT 1 (missed -> max_recall = 0.5)
                    ],
                    dtype=np.float32,
                ),
                "cls": np.array([2, 5, 5], dtype=np.int64),
            },
        ]

        # Partial IoU box for [200, 100, 300, 200] (area 10000):
        # [210, 110, 310, 210] -> inter = 90*90 = 8100, union = 20000 - 8100 = 11900, IoU = 0.68067
        preds = [
            {
                "boxes": np.array(
                    [
                        [10, 10, 50, 90],      # person TP (high score)
                        [11, 11, 51, 91],      # person duplicate on GT 0 -> FP
                        [210, 110, 310, 210],  # car partial IoU ~0.6807
                        [400, 200, 460, 260],  # car pure FP
                    ],
                    dtype=np.float32,
                ),
                "scores": np.array([0.95, 0.85, 0.80, 0.60], dtype=np.float32),
                "cls": np.array([0, 0, 2, 2], dtype=np.int64),
            },
            {
                "boxes": np.array(
                    [
                        [20, 20, 120, 120],    # car exact TP
                        [300, 50, 450, 180],   # truck exact TP
                        [50, 200, 120, 280],   # person pure FP
                    ],
                    dtype=np.float32,
                ),
                "scores": np.array([0.90, 0.70, 0.40], dtype=np.float32),
                "cls": np.array([2, 5, 0], dtype=np.int64),
            },
        ]

        # 1. Verify per-image matching against Ultralytics _match_iou
        all_tp_u, all_conf_u, all_pcls_u, all_tcls_u = [], [], [], []
        for pred, gt in zip(preds, gts):
            our_tp = match_predictions_to_gt_multi_iou(
                pred["boxes"], pred["scores"], pred["cls"], gt["boxes"], gt["cls"]
            )
            order = np.argsort(-pred["scores"], kind="mergesort")
            p_boxes_s = pred["boxes"][order]
            p_cls_s = pred["cls"][order]
            # _match_iou expects class-masked iou shape (N_gt, N_pred) with preds sorted desc by score
            same_cls = (gt["cls"][:, None] == p_cls_s[None, :]).astype(np.float32)
            iou_mat = compute_iou_matrix(gt["boxes"], p_boxes_s) * same_cls
            u_tp_sorted = _match_iou(iou_mat, IOU_THRESHOLDS)
            # Map back to original order
            u_tp = np.zeros_like(u_tp_sorted)
            u_tp[order] = u_tp_sorted
            np.testing.assert_array_equal(our_tp, u_tp)

            all_tp_u.append(u_tp)
            all_conf_u.append(pred["scores"])
            all_pcls_u.append(pred["cls"])
            all_tcls_u.append(gt["cls"])

        # 2. Verify AP50 and AP50-95 per class against Ultralytics ap_per_class
        _, _, _, _, _, ap_u, ap_class_u, *_ = ap_per_class(
            np.concatenate(all_tp_u, axis=0),
            np.concatenate(all_conf_u, axis=0),
            np.concatenate(all_pcls_u, axis=0),
            np.concatenate(all_tcls_u, axis=0),
            plot=False,
        )
        # Recompute unrounded our APs using compute_ap_101 to verify within 1e-6
        tp_all = np.concatenate(all_tp_u, axis=0)
        conf_all = np.concatenate(all_conf_u, axis=0)
        pcls_all = np.concatenate(all_pcls_u, axis=0)
        tcls_all = np.concatenate(all_tcls_u, axis=0)
        order = np.argsort(-conf_all, kind="mergesort")
        tp_all = tp_all[order]
        pcls_all = pcls_all[order]

        for idx, cid in enumerate(ap_class_u):
            n_gt = int(np.sum(tcls_all == cid))
            tp_c = tp_all[pcls_all == cid].astype(np.float64)
            tpc = np.cumsum(tp_c, axis=0)
            fpc = np.cumsum(1.0 - tp_c, axis=0)
            rec = tpc / (n_gt + 1e-16)
            prec = tpc / np.maximum(tpc + fpc, 1e-16)
            our_aps = np.array([compute_ap_101(rec[:, t], prec[:, t]) for t in range(len(IOU_THRESHOLDS))])
            np.testing.assert_allclose(our_aps, ap_u[idx], atol=1e-6, rtol=0.0)

        # 3. Also verify compute_standard_map_metrics rounded output matches Ultralytics mean
        our_summary = compute_standard_map_metrics(preds, gts)
        self.assertAlmostEqual(our_summary["mAP50"], round(float(ap_u[:, 0].mean()), 4), places=6)
        self.assertAlmostEqual(our_summary["mAP50_95"], round(float(ap_u.mean()), 4), places=6)


if __name__ == "__main__":
    unittest.main()
