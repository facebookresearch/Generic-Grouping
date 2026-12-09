#!/usr/bin/env python3

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for the class-agnostic Mask R-CNN config.

The config under test is fully declarative (nested dicts, no functions), so
these tests assert cross-field invariants that must hold for downstream
consumers (detector builder, data pipelines, optimizer, evaluator). Each test
derives both sides of the comparison from the config itself: a passing test
means the config is internally consistent, and changing one side without the
other fails loudly instead of breaking training or evaluation silently.
"""

import importlib.util
import unittest
from os.path import abspath, dirname, join
from typing import Any, Dict, Iterator, List

# The BUCK target packages the config module next to this file, preserving
# their repo-relative layout, so the config is always a sibling directory up.
CONFIG_PATH = join(dirname(dirname(abspath(__file__))), "class_agn_mask_rcnn.py")


def _load_config_module() -> Any:
    spec = importlib.util.spec_from_file_location("class_agn_mask_rcnn", CONFIG_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cfg = _load_config_module()


def _iter_pipeline_steps(pipeline: List[Dict[str, Any]]) -> Iterator[Dict[str, Any]]:
    """Yield every step of a pipeline, descending into nested transforms."""
    for step in pipeline:
        yield step
        nested = step.get("transforms")
        if isinstance(nested, list):
            yield from _iter_pipeline_steps(nested)


class ClassAgnMaskRcnnConfigTest(unittest.TestCase):
    def test_feature_pyramid_levels_agree_across_backbone_neck_and_rpn(
        self,
    ) -> None:
        model = cfg.model
        backbone = model["backbone"]
        neck = model["neck"]
        rpn_head = model["rpn_head"]
        # Every backbone stage handed to the neck needs a matching input
        # channel, otherwise the FPN forward pass fails on shape mismatch.
        self.assertEqual(len(backbone["out_indices"]), len(neck["in_channels"]))
        # Every FPN output level needs an anchor stride, otherwise some RPN
        # levels silently reuse or miss anchors.
        self.assertEqual(neck["num_outs"], len(rpn_head["anchor_generator"]["strides"]))
        # The RPN head consumes neck features directly, so its input width
        # must equal the neck output width.
        self.assertEqual(rpn_head["in_channels"], neck["out_channels"])

    def test_class_agnostic_contract_holds_for_heads_and_datasets(self) -> None:
        roi_head = cfg.model["roi_head"]
        bbox_head = roi_head["bbox_head"]
        mask_head = roi_head["mask_head"]
        # The whole point of this config is a single foreground class: bbox
        # and mask heads must agree on it, or open-vocabulary evaluation (all
        # labels remapped to one) breaks for one head but not the other.
        self.assertEqual(bbox_head["num_classes"], mask_head["num_classes"])
        self.assertEqual(mask_head["num_classes"], 1)
        # Every data split must actually run in class-agnostic mode.
        for split in ("train", "val", "test"):
            self.assertTrue(cfg.data[split]["is_class_agnostic"])

    def test_roi_geometry_matches_head_expectations(self) -> None:
        roi_head = cfg.model["roi_head"]
        bbox_extractor = roi_head["bbox_roi_extractor"]
        mask_extractor = roi_head["mask_roi_extractor"]
        # The bbox head flattens RoI features of exactly the extractor output
        # size; a mismatch breaks the shared fully-connected layers.
        self.assertEqual(
            roi_head["bbox_head"]["roi_feat_size"],
            bbox_extractor["roi_layer"]["output_size"],
        )
        # The mask head upsamples RoI features back to mask_size, so mask_size
        # must be a strict integer multiple of the extractor output.
        mask_output = mask_extractor["roi_layer"]["output_size"]
        mask_size = cfg.model["train_cfg"]["rcnn"]["mask_size"]
        self.assertEqual(mask_size % mask_output, 0)
        self.assertGreater(mask_size // mask_output, 1)

    def test_normalization_is_consistent_across_all_pipelines(self) -> None:
        pipelines = [
            cfg.train_pipeline,
            cfg.test_pipeline,
            cfg.data["train"]["pipeline"],
            cfg.data["val"]["pipeline"],
            cfg.data["test"]["pipeline"],
        ]
        normalizers = [
            step
            for pipeline in pipelines
            for step in _iter_pipeline_steps(pipeline)
            if step.get("type") == "Normalize"
        ]
        # Every pipeline must carry exactly one Normalize step, or the model
        # sees differently scaled inputs between splits.
        self.assertEqual(len(normalizers), len(pipelines))
        for norm in normalizers:
            self.assertEqual(norm["mean"], cfg.img_norm_cfg["mean"])
            self.assertEqual(norm["std"], cfg.img_norm_cfg["std"])
            self.assertEqual(norm["to_rgb"], cfg.img_norm_cfg["to_rgb"])

    def test_training_assignment_and_schedule_are_viable(self) -> None:
        train_cfg = cfg.model["train_cfg"]
        for stage in ("rpn", "rcnn"):
            assigner = train_cfg[stage]["assigner"]
            sampler = train_cfg[stage]["sampler"]
            # Inverted thresholds would assign nothing as positive and
            # silently train on background only.
            self.assertGreaterEqual(assigner["pos_iou_thr"], assigner["neg_iou_thr"])
            self.assertLessEqual(assigner["min_pos_iou"], assigner["pos_iou_thr"])
            # The sampler must budget at least one expected positive per image.
            self.assertGreater(sampler["pos_fraction"], 0)
            self.assertLessEqual(sampler["pos_fraction"], 1)
            self.assertGreaterEqual(sampler["num"] * sampler["pos_fraction"], 1)
        # LR milestones past the last epoch never fire, silently disabling
        # the step decay the schedule was designed around.
        for milestone in cfg.lr_config["step"]:
            self.assertLess(milestone, cfg.total_epochs)

    def test_data_splits_use_data_root_with_matching_supervision(self) -> None:
        for split in ("train", "val", "test"):
            entry = cfg.data[split]
            # Dataset type and file layout must follow the shared root, or a
            # split silently points at the wrong annotations.
            self.assertEqual(entry["type"], cfg.dataset_type)
            self.assertTrue(entry["ann_file"].startswith(cfg.data_root))
            self.assertTrue(entry["img_prefix"].startswith(cfg.data_root))
        train_steps = list(_iter_pipeline_steps(cfg.data["train"]["pipeline"]))
        by_type: Dict[str, List[Dict[str, Any]]] = {}
        for step in train_steps:
            by_type.setdefault(step["type"], []).append(step)
        # Mask training needs masks loaded and collected end to end.
        self.assertTrue(
            any(step.get("with_mask") for step in by_type["LoadAnnotations"])
        )
        collect_keys = by_type["Collect"][-1]["keys"]
        for key in ("img", "gt_bboxes", "gt_labels", "gt_masks"):
            self.assertIn(key, collect_keys)
        # Inference splits must carry images and no supervision keys.
        for split in ("val", "test"):
            steps = list(_iter_pipeline_steps(cfg.data[split]["pipeline"]))
            collects = [step for step in steps if step["type"] == "Collect"]
            self.assertTrue(collects)
            for collected in collects:
                self.assertIn("img", collected["keys"])
                self.assertEqual(
                    [key for key in collected["keys"] if key.startswith("gt_")],
                    [],
                )
