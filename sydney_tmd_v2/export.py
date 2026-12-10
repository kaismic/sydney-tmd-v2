"""Export the fitted feature-to-prediction pipelines used for evaluation."""
from __future__ import annotations

import json

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from xgboost import XGBClassifier

from .core import atomic_write


OPSETS = {"": 17, "ai.onnx.ml": 3}


def _xgboost_graph(classifier, width):
    learner = json.loads(classifier.get_booster().save_raw(raw_format="json"))["learner"]
    ensemble = learner["gradient_booster"]["model"]
    class_count = len(classifier.classes_)
    binary = class_count == 2
    base_score = np.atleast_1d(json.loads(learner["learner_model_param"]["base_score"]))
    if binary:
        # The saved binary intercept is a probability. Trees contribute to its logit.
        base_score = np.log(base_score / (1.0 - base_score))
    else:
        base_score = np.broadcast_to(base_score, (class_count,))

    attributes = {name: [] for name in (
        "nodes_treeids", "nodes_nodeids", "nodes_featureids", "nodes_modes", "nodes_values",
        "nodes_truenodeids", "nodes_falsenodeids", "nodes_missing_value_tracks_true",
        "target_treeids", "target_nodeids", "target_ids", "target_weights",
    )}
    for tree_id, (tree, target) in enumerate(zip(ensemble["trees"], ensemble["tree_info"], strict=True)):
        for node_id, left in enumerate(tree["left_children"]):
            leaf = left == -1
            # For numeric XGBoost trees split_conditions holds both thresholds and leaf weights.
            value = float(tree["split_conditions"][node_id])
            attributes["nodes_treeids"].append(tree_id)
            attributes["nodes_nodeids"].append(node_id)
            attributes["nodes_featureids"].append(0 if leaf else tree["split_indices"][node_id])
            attributes["nodes_modes"].append("LEAF" if leaf else "BRANCH_LT")
            attributes["nodes_values"].append(0.0 if leaf else value)
            attributes["nodes_truenodeids"].append(0 if leaf else left)
            attributes["nodes_falsenodeids"].append(0 if leaf else tree["right_children"][node_id])
            attributes["nodes_missing_value_tracks_true"].append(int(tree["default_left"][node_id]))
            if leaf:
                attributes["target_treeids"].append(tree_id)
                attributes["target_nodeids"].append(node_id)
                attributes["target_ids"].append(target)
                attributes["target_weights"].append(value)

    # Keep the margins so the graph controls probability transforms and label ties.
    nodes = [helper.make_node(
        "TreeEnsembleRegressor", ["prepared"], ["margin"], domain="ai.onnx.ml",
        n_targets=1 if binary else class_count, base_values=base_score.tolist(), **attributes,
    )]
    initializers = []
    if binary:
        initializers = [numpy_helper.from_array(np.array(1, dtype=np.float32), "one"),
                        numpy_helper.from_array(np.array(0.5, dtype=np.float32), "half"),
                        numpy_helper.from_array(np.array([1], dtype=np.int64), "class_axis")]
        nodes.extend([
            helper.make_node("Sigmoid", ["margin"], ["positive"]),
            helper.make_node("Sub", ["one", "positive"], ["negative"]),
            helper.make_node("Concat", ["negative", "positive"], ["probabilities"], axis=1),
            helper.make_node("Greater", ["positive", "half"], ["positive_label"]),
            helper.make_node("Squeeze", ["positive_label", "class_axis"], ["flat_label"]),
            helper.make_node("Cast", ["flat_label"], ["label"], to=TensorProto.INT64),
        ])
    else:
        nodes.extend([
            helper.make_node("Softmax", ["margin"], ["probabilities"], axis=1),
            helper.make_node("ArgMax", ["probabilities"], ["label"], axis=1, keepdims=0),
        ])
    graph = helper.make_graph(
        nodes, "Sydney XGBoost",
        [helper.make_tensor_value_info("prepared", TensorProto.FLOAT, [None, width])],
        [helper.make_tensor_value_info("label", TensorProto.INT64, [None]),
         helper.make_tensor_value_info("probabilities", TensorProto.FLOAT, [None, class_count])],
        initializers,
    )
    return helper.make_model_gen_version(
        graph, opset_imports=[helper.make_opsetid(domain, version) for domain, version in OPSETS.items()],
    )


def _prepend_imputer(graph, imputer, kept, indicators):
    # Indicators use the original inputs, including columns dropped by median imputation.
    graph.initializer.extend([
        numpy_helper.from_array(kept, "imputer_kept"),
        numpy_helper.from_array(imputer.statistics_[kept].astype(np.float32), "imputer_medians"),
    ])
    nodes = [
        helper.make_node("IsNaN", ["features"], ["imputer_missing"]),
        helper.make_node("Gather", ["features", "imputer_kept"], ["imputer_values"], axis=1),
        helper.make_node("Gather", ["imputer_missing", "imputer_kept"], ["imputer_kept_missing"], axis=1),
        helper.make_node("Where", ["imputer_kept_missing", "imputer_medians", "imputer_values"],
                         ["imputer_values_filled" if len(indicators) else "prepared"]),
    ]
    if len(indicators):
        graph.initializer.append(numpy_helper.from_array(indicators, "imputer_indicator_columns"))
        nodes.extend([
            helper.make_node("Gather", ["imputer_missing", "imputer_indicator_columns"], ["imputer_flags"], axis=1),
            helper.make_node("Cast", ["imputer_flags"], ["imputer_float_flags"], to=TensorProto.FLOAT),
            helper.make_node("Concat", ["imputer_values_filled", "imputer_float_flags"], ["prepared"], axis=1),
        ])
    nodes.extend(graph.node)
    del graph.node[:]
    graph.node.extend(nodes)
    graph.input[0].CopyFrom(helper.make_tensor_value_info(
        "features", TensorProto.FLOAT, [None, imputer.n_features_in_],
    ))


def export_model(pipeline, path, config, window):
    imputer, classifier = pipeline.named_steps["imputer"], pipeline.named_steps["model"]
    kept = np.flatnonzero(~np.isnan(imputer.statistics_)).astype(np.int64)
    indicators = imputer.indicator_.features_.astype(np.int64)
    width = len(kept) + len(indicators)
    if isinstance(classifier, XGBClassifier):
        exported = _xgboost_graph(classifier, width)
    else:
        exported = convert_sklearn(
            classifier, initial_types=[("prepared", FloatTensorType([None, width]))],
            options={"zipmap": False}, target_opset=OPSETS,
        )
        # The classifier alone can use only ai.onnx.ml operators.
        standard_opset = next((opset for opset in exported.opset_import if opset.domain == ""), None)
        if standard_opset is None:
            exported.opset_import.append(helper.make_opsetid("", OPSETS[""]))
        else:
            standard_opset.version = OPSETS[""]
    _prepend_imputer(exported.graph, imputer, kept, indicators)
    helper.set_model_props(exported, {
        "feature_names": json.dumps(config["feature_names"]),
        "labels": json.dumps(config["labels"], sort_keys=True),
        "window_seconds": str(window),
    })
    onnx.checker.check_model(exported)
    atomic_write(path, lambda temp: temp.write_bytes(exported.SerializeToString()))
