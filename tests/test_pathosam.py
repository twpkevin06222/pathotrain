import numpy as np
import pytest
import torch

from pathotrain.pathosam import box, center_click, corrective_click
from pathotrain.pathosam.eval import ClickMetrics
from pathotrain.pathosam.model import InteractiveSam
from pathotrain.pathosam.task import InteractiveTask, _boxes, _dice, _sample


def _square(y0, y1, x0, x1, size=32):
    mask = np.zeros((size, size), bool)
    mask[y0:y1, x0:x1] = True
    return mask


def test_box_is_exclusive_and_jitter_stays_within_bounds():
    mask = _square(4, 14, 8, 28)  # 20 wide, 10 high
    assert box(mask).tolist() == [8, 4, 28, 14]
    rng = np.random.default_rng(0)
    for _ in range(100):
        x0, y0, x1, y1 = box(mask, 0.1, rng)
        assert abs(x0 - 8) <= 2 and abs(x1 - 28) <= 2 and abs(y0 - 4) <= 1 and abs(y1 - 14) <= 1
    edge = box(_square(0, 5, 0, 5), 0.5, np.random.default_rng(1))
    assert edge.min() >= 0 and edge.max() <= 32  # clipped to the tile


def test_center_click_is_the_deepest_pixel_and_tile_edges_count_as_boundary():
    assert center_click(_square(10, 21, 4, 15)) == (9.0, 15.0)
    x, _ = center_click(_square(0, 32, 0, 3))  # a strip along the left edge
    assert x == 1.0


def test_corrective_click_goes_to_the_deeper_error():
    true = _square(4, 24, 4, 24)
    missed = true.copy()
    missed[4:24, 14:24] = False  # half missed, nothing extra
    assert corrective_click(true, missed)[2] == 1
    extra = true | _square(4, 24, 24, 32)  # a deep extra region, nothing missed
    x, _, label = corrective_click(true, extra)
    assert label == 0 and x >= 24
    small_miss = true.copy()
    small_miss[4, 4] = False  # a 1 px miss beside a deep extra: the extra wins
    assert corrective_click(true, small_miss | _square(4, 24, 24, 32))[2] == 0
    assert corrective_click(true, true) is None


def test_click_metrics_count_clicks_and_failures():
    curves = np.array(
        [
            [0.80, 0.86, 0.91],  # 85% at click 2, 90% at click 3
            [0.92, 0.95, 0.96],  # both at click 1
            [0.50, 0.60, 0.70],  # never: counts as 3 clicks
        ]
    )
    metric = ClickMetrics([0.0], 3)
    metric.update({0.0: np.array([0.9, 0.8])}, curves[:2])  # summed over updates (and ranks)
    metric.update({0.0: np.array([0.7])}, curves[2:])
    m = metric.compute()
    assert m["iou_box_0.0"] == pytest.approx(0.8)
    assert m["iou_click1"] == pytest.approx(0.74)
    assert m["noc85"] == pytest.approx((2 + 1 + 3) / 3)
    assert m["noc90"] == pytest.approx((3 + 1 + 3) / 3)
    assert m["fail90"] == pytest.approx(1 / 3) and m["objects"] == 3


def test_training_boxes_match_the_eval_boxes_and_clicks_land_in_the_region():
    masks = torch.from_numpy(np.stack([_square(4, 14, 8, 28), _square(0, 5, 0, 5)]))
    assert _boxes(masks, 0.0).tolist() == [box(m).tolist() for m in masks.numpy()]
    region = torch.from_numpy(np.stack([_square(10, 12, 20, 22), np.zeros((32, 32), bool)]))
    for _ in range(20):
        xy, some = _sample(region)
        x, y = xy[0].long()
        assert region[0, y, x] and some.tolist() == [True, False]
    assert _dice(torch.full((1, 4, 4), 20.0), torch.ones(1, 4, 4)).item() < 1e-3


def _tiny_sam(monkeypatch):
    """InteractiveSam on a tiny random Sam3TrackerModel (112 px input), built offline."""
    from transformers import Sam3TrackerConfig, Sam3TrackerModel, Sam3VisionConfig, Sam3ViTConfig

    vit = Sam3ViTConfig(
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=64,
        global_attn_indexes=[1, 3],
        window_size=4,
        image_size=112,
        pretrain_image_size=56,
    )
    vision = Sam3VisionConfig(
        backbone_config=vit, fpn_hidden_size=32, backbone_feature_sizes=[[32, 32], [16, 16], [8, 8]]
    )
    config = Sam3TrackerConfig(
        vision_config=vision,
        prompt_encoder_config={"hidden_size": 32, "image_size": 112, "patch_size": 14},
        mask_decoder_config={
            "hidden_size": 32,
            "num_attention_heads": 4,
            "mlp_dim": 64,
            "iou_head_hidden_dim": 32,
        },
    )

    def build(*args, **kwargs):
        torch.manual_seed(0)
        return Sam3TrackerModel(config)

    monkeypatch.setattr(Sam3TrackerModel, "from_pretrained", build)
    return InteractiveSam()


def _batch():
    inst = torch.zeros(2, 64, 64, dtype=torch.long)
    inst[0, 4:20, 4:20], inst[0, 30:50, 10:30], inst[1, 8:40, 20:44] = 1, 2, 5
    return torch.randn(2, 3, 64, 64), {"inst": inst, "type": (inst > 0).long()}


@pytest.mark.parametrize("box_share", [0.0, 1.0])  # a first click, or a first box
def test_training_step_trains_the_decoder_only(monkeypatch, box_share):
    task = InteractiveTask(_tiny_sam(monkeypatch), objects=2, rounds=3, box_share=box_share)
    loss, logs = task.training_step(_batch())
    assert torch.isfinite(loss) and set(logs) == {"loss", "focal", "dice", "iou"}
    loss.backward()
    sam = task.model.sam
    assert all(p.grad is None for p in sam.vision_encoder.parameters())
    assert any(p.grad is not None for p in sam.mask_decoder.parameters())


def test_iou_loss_trains_the_predicted_iou_of_every_mask(monkeypatch):
    # Inference keeps the mask with the best predicted IoU, so every mask's score must train.
    task = InteractiveTask(_tiny_sam(monkeypatch), objects=2, rounds=1, box_share=0.0)
    task.weights = {"focal": 0.0, "dice": 0.0, "iou": 1.0}
    scores = []

    def keep(module, args, kwargs, output):
        if isinstance(output, tuple):  # a decoder call: (mask logits, predicted IoUs)
            output[1].retain_grad()
            scores.append(output[1])

    task.model.register_forward_hook(keep, with_kwargs=True)
    loss, _ = task.training_step(_batch())
    loss.backward()
    (iou_pred,) = scores  # one round, three masks per object
    assert iou_pred.shape[1] == 3 and (iou_pred.grad.abs() > 0).all()


def test_validation_scores_clicks_and_checkpoints_hold_the_trained_parts(monkeypatch, tmp_path):
    from mlflow.utils.validation import _validate_metric_name

    from pathotrain.engine import trainable_state
    from pathotrain.pathosam.train import load_model

    task = InteractiveTask(_tiny_sam(monkeypatch), val_clicks=3)
    with torch.no_grad():
        task.validation_step(_batch())
    metrics = task.compute_metrics()
    assert {"val/iou_box_0.0", "val/iou_click3", "val/noc90", "val/fail85"} <= set(metrics)
    for name in metrics:  # MLflow refuses some characters (e.g. "@") and stops the run
        _validate_metric_name(name)
    state = trainable_state(task.model)
    assert state and not any(k.startswith("sam.vision_encoder.") and "weight" in k for k in state)
    for v in state.values():
        if v.is_floating_point():
            v.add_(1.0)  # differ from a freshly built model
    torch.save({"model": state, "config": {}}, tmp_path / "m.ckpt")
    loaded, _ = load_model(tmp_path / "m.ckpt")
    for k, v in state.items():
        torch.testing.assert_close(loaded.state_dict()[k], v)


def test_exemplar_sends_each_box_with_its_types_text(monkeypatch, tmp_path):
    from PIL import Image

    from pathotrain.pathosam import eval as pathosam_eval

    inst = np.zeros((32, 32), np.uint8)
    inst[2:10, 2:10], inst[20:30, 20:30] = 1, 2
    types = np.where(inst == 1, 1, np.where(inst == 2, 4, 0)).astype(np.uint8)
    for folder, array in (
        ("img", np.zeros((32, 32, 3), np.uint8)),
        ("inst", inst),
        ("type", types),
    ):
        (tmp_path / folder).mkdir()
        Image.fromarray(array).save(tmp_path / folder / "a.png")
    calls = []

    class FakeExemplar:  # finds exactly the true nuclei of the example's type
        def __init__(self, device, model=None):
            pass

        def detect(self, image, boxes, threshold, mask_threshold, texts=None):
            calls.append(texts)
            return [[(0.9, inst == (1 if t == "inflammatory cell" else 2))] for t in texts]

    monkeypatch.setattr(pathosam_eval, "Exemplar", FakeExemplar)
    data = {"images": tmp_path / "img", "instances": tmp_path / "inst", "types": tmp_path / "type"}
    cfg = {
        "num_classes": 6,
        "data": {"val": data},
        "exemplar": {
            "thresholds": [0.5],
            "prompts": {1: "inflammatory cell", 4: "epithelial cell"},
        },
    }
    metrics = pathosam_eval.evaluate(cfg, "val", only="exemplar")
    assert calls == [["inflammatory cell", "epithelial cell"]]  # types present, in order
    assert metrics["val/exemplar_text/bpq@0.5"] == 1 and metrics["val/exemplar_text/mpq@0.5"] == 1


def test_parse_boxes_reads_per_mille_and_keeps_the_complete_boxes_of_a_cut_off_answer():
    from pathotrain.pathosam.eval import parse_boxes

    answer = """```json
[{"bbox_2d": [500, 0, 250, 500], "label": "cell"}, {"bbox_2d": [10, 10, 10, 20]},
 {"bbox_2d": [0, 900, 1200, 1000]}, {"bbox_2d": [100, 1"""
    boxes = parse_boxes(answer, (200, 400))  # height, width
    np.testing.assert_allclose(boxes, [[100, 0, 200, 100], [0, 180, 400, 200]])


def test_grounded_segments_each_vlm_box_with_its_phrases_type(monkeypatch, tmp_path):
    from PIL import Image

    from pathotrain.pathosam import eval as pathosam_eval

    inst = np.zeros((32, 32), np.uint8)
    inst[2:10, 2:10], inst[20:30, 20:30] = 1, 2
    types = np.where(inst == 1, 1, np.where(inst == 2, 4, 0)).astype(np.uint8)
    for folder, array in (
        ("img", np.zeros((32, 32, 3), np.uint8)),
        ("inst", inst),
        ("type", types),
    ):
        (tmp_path / folder).mkdir()
        Image.fromarray(array).save(tmp_path / folder / "a.png")
    true_boxes = {"inflammatory cell": [[2, 2, 10, 10]], "epithelial cell": [[20, 20, 30, 30]]}

    class FakeGrounder:  # boxes exactly the true nuclei of the phrase's type
        def __init__(self, name, device, max_new_tokens, scale):
            pass

        def boxes(self, image, phrase):
            return np.array(true_boxes.get(phrase, []), np.float64).reshape(-1, 4)

    class FakeTracker:  # a box's mask is the box
        def __init__(self, model):
            pass

        def encode(self, image):
            return None

        def predict(self, emb, size, boxes=None):
            masks = np.zeros((len(boxes), *size), bool)
            for m, (x0, y0, x1, y1) in zip(masks, boxes.astype(int), strict=True):
                m[y0:y1, x0:x1] = True
            return masks, None

    monkeypatch.setattr(pathosam_eval, "Grounder", FakeGrounder)
    monkeypatch.setattr(pathosam_eval, "Tracker", FakeTracker)
    monkeypatch.setattr(pathosam_eval, "InteractiveSam", torch.nn.Identity)
    data = {"images": tmp_path / "img", "instances": tmp_path / "inst", "types": tmp_path / "type"}
    prompts = {1: "inflammatory cell", 3: "dead cell", 4: "epithelial cell"}
    cfg = {"num_classes": 6, "data": {"val": data}, "grounded": {"prompts": prompts}}
    metrics = pathosam_eval.evaluate(cfg, "val", only="grounded")
    assert metrics["val/grounded/bpq"] == 1 and metrics["val/grounded/mpq"] == 1
    assert metrics["val/grounded/boxes_per_tile"] == 2
    with pytest.raises(ValueError, match="grounded section"):
        pathosam_eval.evaluate({"data": cfg["data"]}, "val", only="grounded")


def test_onnx_export_runs_a_click_session_like_pytorch(monkeypatch, tmp_path):
    pytest.importorskip("onnxruntime")
    import json

    from pathotrain.pathosam.eval import Tracker, track_tile
    from pathotrain.pathosam.export import OnnxTracker, export_onnx

    model = _tiny_sam(monkeypatch)
    monkeypatch.setattr("pathotrain.pathosam.export.InteractiveSam", lambda: model)
    out = export_onnx(tmp_path / "onnx", size=64)
    meta = json.loads((out / "pathosam.json").read_text())
    assert meta["tile_size"] == 64 and meta["labels"]["box"] == [2, 3]
    assert {p.name for p in out.iterdir()} >= {"encoder.onnx", "decoder.onnx", "pathosam.json"}

    image, target = _batch()
    true = np.stack([target["inst"][0].numpy() == k for k in (1, 2)])
    runs = []
    for tracker in (Tracker(model.eval()), OnnxTracker(out, ["CPUExecutionProvider"])):
        rng = np.random.default_rng(0)  # same box jitter for both
        runs.append(track_tile(tracker, image[0], true, 4, [0.0, 0.1], rng))
    (box_t, curve_t), (box_o, curve_o) = runs
    for j in (0.0, 0.1):
        np.testing.assert_allclose(box_o[j], box_t[j], atol=0.02)
    np.testing.assert_allclose(curve_o, curve_t, atol=0.02)  # IoU after each click


def test_model_folder_merges_the_tracker_into_sam3_and_registers_with_its_card(
    monkeypatch, tmp_path
):
    import json

    from mlflow import MlflowClient
    from mlflow.artifacts import load_text
    from safetensors.torch import load_file, save_file

    from pathotrain.engine.logger import sqlite_store
    from pathotrain.pathosam import export as pathosam_export

    model = _tiny_sam(monkeypatch)
    monkeypatch.setattr(pathosam_export, "InteractiveSam", lambda: model)
    trained = {k: v.clone() for k, v in model.sam.state_dict().items()}
    # A fake facebook/sam3 snapshot: the full checkpoint's key layout, other weights.
    names = {
        "vision_encoder.backbone.": "detector_model.vision_encoder.backbone.",
        "vision_encoder.neck.": "tracker_neck.",
    }

    def full(key):
        for prefix, to in names.items():
            if key.startswith(prefix):
                return to + key.removeprefix(prefix)
        return f"tracker_model.{key}"

    snapshot = tmp_path / "sam3"
    snapshot.mkdir()
    base = {full(k): torch.zeros_like(v) for k, v in trained.items()}
    base["detector_model.text_encoder.w"] = torch.ones(2)
    save_file(base, snapshot / "model.safetensors")
    (snapshot / "config.json").write_text("{}")
    monkeypatch.setattr(pathosam_export, "_sam3_snapshot", lambda revision: snapshot)

    with pytest.raises(ValueError, match="mpp"):
        pathosam_export.export(tmp_path / "out", icc=False)
    with pytest.raises(ValueError, match="icc"):
        pathosam_export.export(tmp_path / "out", mpp=0.25)
    db = tmp_path / "mlflow.db"
    out = pathosam_export.export(
        tmp_path / "out",
        mpp=0.25,
        prompt_vocabulary=["cell"],
        register="sam",
        mlflow_db=db,
        icc=False,
    )
    assert {p.name for p in out.iterdir()} == {
        "model.safetensors",
        "config.json",
        "model_card.json",
    }
    merged = load_file(out / "model.safetensors")
    assert merged.keys() == base.keys()
    assert torch.equal(merged["detector_model.text_encoder.w"], torch.ones(2))
    for key, value in trained.items():
        assert torch.equal(merged[full(key)], value), key
    card = json.loads((out / "model_card.json").read_text())
    assert card["task"] == "promptable_segmentation" and card["framework"] == "hf"
    assert card["file"] == "model.safetensors" and card["input"]["mpp"] == 0.25
    assert card["input"]["icc"] is False
    assert card["prompt_vocabulary"] == [{"phrase": "cell", "synonyms": [], "class_id": 0}]
    assert card["classes"] == [{"id": 0, "name": "cell", "color": [31, 119, 180]}]
    assert card["background_id"] is None  # type 0 is every nucleus
    assert card["provenance"]["source_metadata"]["fine_tuned"] == []  # no --checkpoint
    # pathoinfer owns the schema: when it is installed, its loader must accept the folder.
    loader = pytest.importorskip("pathoinfer.registry.loader")
    assert loader.validate_folder(out).task == "promptable_segmentation"

    client = MlflowClient(sqlite_store(db)["tracking_uri"])
    uri = client.get_model_version_download_uri("sam", "1")
    assert json.loads(load_text(f"{uri}/model_card.json")) == card


def test_vocabulary_parses_synonyms_and_classes():
    from pathotrain.pathosam import export as pathosam_export

    assert pathosam_export.vocabulary(
        ["cell=nucleus, nuclei", "neoplastic cell:3", "tumour cell=tumor cell"]
    ) == [
        {"phrase": "cell", "synonyms": ["nucleus", "nuclei"], "class_id": 0},
        {"phrase": "neoplastic cell", "synonyms": [], "class_id": 3},
        {"phrase": "tumour cell", "synonyms": ["tumor cell"], "class_id": 1},
    ]
    with pytest.raises(ValueError, match="unique"):
        pathosam_export.vocabulary(["cell=Nucleus", "nucleus"])
    with pytest.raises(ValueError, match="phrase"):
        pathosam_export.vocabulary(["=x"])


def test_text_evaluation_scores_a_concept_checkpoint_as_cellseg_prompted_does(
    monkeypatch, tmp_path
):
    from PIL import Image

    from pathotrain.cellseg import prompted
    from pathotrain.pathosam import eval as pathosam_eval
    from pathotrain.pathosam import train as pathosam_train

    inst = np.zeros((32, 32), np.uint8)
    inst[2:10, 2:10], inst[20:30, 20:30] = 1, 2
    types = np.where(inst == 1, 1, np.where(inst == 2, 5, 0)).astype(np.uint8)
    for folder, array in (
        ("img", np.zeros((32, 32, 3), np.uint8)),
        ("inst", inst),
        ("type", types),
    ):
        (tmp_path / folder).mkdir()
        Image.fromarray(array).save(tmp_path / folder / "a.png")
    concept = _tiny_concept(monkeypatch)
    monkeypatch.setattr(pathosam_train, "load_model", lambda path: (concept, {}))
    used = []

    class FakePrompter:  # finds exactly the true nuclei of each prompt's type
        def __init__(self, device=None, model=None):
            used.append(model)

        def detect(self, images, prompts, threshold, mask_threshold):
            by_prompt = {"inflammatory cell": inst == 1, "neoplastic cell": inst == 2}
            return [{p: [(0.9, by_prompt[p])] for p in prompts} for _ in images]

    monkeypatch.setattr(prompted, "Sam3Prompter", FakePrompter)
    data = {"images": tmp_path / "img", "instances": tmp_path / "inst", "types": tmp_path / "type"}
    cfg = {
        "num_classes": 6,
        "data": {"val": data},
        "text": {"prompts": {1: "inflammatory cell", 5: "neoplastic cell"}, "thresholds": [0.5]},
    }
    metrics = pathosam_eval.evaluate(cfg, "val", only="text", checkpoint="best.ckpt")
    assert used == [concept.sam]  # the fine-tuned Sam3Model, not the pinned one
    assert metrics["val/text/bpq@0.5"] == 1 and metrics["val/text/mpq@0.5"] == 1
    assert metrics["val/text/nuclei_per_tile@0.5"] == 2
    with pytest.raises(ValueError, match="concept model"):
        pathosam_eval.evaluate(cfg, "val", only="tracker", checkpoint="best.ckpt")
    with pytest.raises(ValueError, match="text section"):
        pathosam_eval.evaluate({k: v for k, v in cfg.items() if k != "text"}, "val", only="text")


def test_example_config_is_valid():
    import inspect
    from importlib.resources import files

    from pathotrain.dataloader import InstanceTileFolderDataset
    from pathotrain.engine import load_config

    configs = files("pathotrain.pathosam") / "configs"
    args = set(inspect.signature(InstanceTileFolderDataset.__init__).parameters)
    cfg = load_config(configs / "zeroshot.example.yaml")
    for split in ("val", "test"):
        assert set(cfg["data"][split]) <= args
    assert len(cfg["class_names"]) == cfg["num_classes"]
    assert len(cfg["text"]["prompts"]) == cfg["num_classes"] - 1
    from pathotrain.pathosam.task import ConceptTask

    for name, task in (("interactive", InteractiveTask), ("concept", ConceptTask)):
        train = load_config(configs / f"{name}.example.yaml")
        assert set(train["task"]) <= set(inspect.signature(task.__init__).parameters)
        for split in ("train", "val"):
            assert set(train["data"][split]) <= args


def _tiny_concept(monkeypatch):
    """ConceptSam on a tiny random Sam3Model (112 px input) with a fake tokenizer, offline."""
    from transformers import AutoTokenizer, Sam3Config, Sam3Model, Sam3VisionConfig, Sam3ViTConfig

    from pathotrain.pathosam.model import ConceptSam

    vit = Sam3ViTConfig(
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=64,
        global_attn_indexes=[1, 3],
        window_size=4,
        image_size=112,
        pretrain_image_size=56,
    )
    vision = Sam3VisionConfig(
        backbone_config=vit, fpn_hidden_size=32, backbone_feature_sizes=[[32, 32], [16, 16], [8, 8]]
    )
    small = {"hidden_size": 32, "num_attention_heads": 4, "intermediate_size": 64}
    config = Sam3Config(
        vision_config=vision,
        text_config={
            "model_type": "clip_text_model",
            "vocab_size": 100,
            "hidden_size": 32,
            "intermediate_size": 64,
            "projection_dim": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "max_position_embeddings": 32,
            "bos_token_id": 98,
            "eos_token_id": 99,
        },
        geometry_encoder_config={**small, "num_layers": 1},
        detr_encoder_config={**small, "num_layers": 1},
        detr_decoder_config={**small, "num_layers": 2, "num_queries": 10},
        mask_decoder_config={"hidden_size": 32, "num_attention_heads": 4},
    )

    def build(*args, **kwargs):
        torch.manual_seed(0)
        return Sam3Model(config)

    def tokenizer(texts, max_length, **kwargs):
        ids = torch.tensor([[98, len(t) % 90 + 1, 99] + [0] * (max_length - 3) for t in texts])
        return {"input_ids": ids, "attention_mask": (ids > 0).long()}

    monkeypatch.setattr(Sam3Model, "from_pretrained", build)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **k: tokenizer)
    return ConceptSam()


def _typed_batch():
    images, target = _batch()
    target["type"] = torch.where(target["inst"] == 5, 2, (target["inst"] > 0).long())
    return images, target


def test_concept_prompts_follow_type_weights(monkeypatch):
    from pathotrain.pathosam.task import ConceptTask

    model = _tiny_concept(monkeypatch)
    phrases = {0: ["cell"], 2: ["lymphocyte"]}
    task = ConceptTask(model, phrases, absent_share=0.0, type_weights={0: 9})
    np.random.seed(0)
    picks = [task._prompt({0: [1, 2], 2: [2]})[0] for _ in range(2000)]
    assert 0.85 < picks.count("cell") / len(picks) < 0.95  # 9 : 1
    with pytest.raises(ValueError, match="without phrases"):
        ConceptTask(model, phrases, type_weights={3: 2})
    with pytest.raises(ValueError, match="positive"):
        ConceptTask(model, phrases, type_weights={2: 0})


@pytest.mark.parametrize("absent_share", [0.0, 1.0])  # present types, or absent ones
def test_concept_step_trains_the_detector_not_the_vit_or_text_encoder(monkeypatch, absent_share):
    from pathotrain.pathosam.task import ConceptTask

    phrases = {0: ["cell"], 2: ["lymphocyte"], 3: ["fibroblast"]}  # type 3 is in no tile
    task = ConceptTask(_tiny_concept(monkeypatch), phrases, absent_share=absent_share)
    loss, logs = task.training_step(_typed_batch())
    assert torch.isfinite(loss) and set(logs) == {"loss", *task.weights}
    if absent_share == 1.0:  # every tile lacks type 3: presence alone trains
        assert logs["cls"] == 0 and logs["focal"] == 0 and logs["presence"] > 0
    else:
        assert logs["giou"] > 0 and logs["dice"] > 0
    loss.backward()
    sam = task.model.sam
    assert all(p.grad is None for p in sam.vision_encoder.backbone.parameters())
    assert all(p.grad is None for p in sam.text_encoder.parameters())
    assert any(p.grad is not None for p in sam.detr_decoder.parameters())


def test_concept_validation_and_checkpoint_round_trip(monkeypatch, tmp_path):
    from mlflow.utils.validation import _validate_metric_name

    from pathotrain.engine import trainable_state
    from pathotrain.pathosam.model import ConceptSam
    from pathotrain.pathosam.task import ConceptTask
    from pathotrain.pathosam.train import load_model

    task = ConceptTask(_tiny_concept(monkeypatch), {0: ["cell"], 2: ["lymphocyte"]}, threshold=0)
    with torch.no_grad():
        task.validation_step(_typed_batch())
    metrics = task.compute_metrics()
    assert {"val/text_f1", "val/text_precision", "val/text_f1_0", "val/text_f1_2"} == set(
        metrics
    ) - {"val/text_recall"}
    for name in metrics:
        _validate_metric_name(name)
    state = trainable_state(task.model)
    assert not any(
        k.startswith(("sam.text_encoder.", "sam.vision_encoder.backbone.")) for k in state
    )
    torch.save({"model": state, "config": {"task_type": "concept"}}, tmp_path / "c.ckpt")
    loaded, _ = load_model(tmp_path / "c.ckpt")
    assert isinstance(loaded, ConceptSam)


def test_match_counts_one_to_one_at_iou_half():
    from pathotrain.pathosam.task import _match

    a, b = _square(0, 10, 0, 10), _square(20, 30, 20, 30)
    half = _square(0, 10, 0, 4)  # IoU 0.4 with a: a false positive
    assert _match(np.stack([a, b]), np.stack([a, a, half])).tolist() == [1, 2, 1]
    assert _match(None, np.stack([a])).tolist() == [0, 1, 0]
    assert _match(np.stack([a]), np.zeros((0, 32, 32), bool)).tolist() == [0, 0, 1]


def test_model_folder_merges_the_concept_model_and_takes_its_phrases(monkeypatch, tmp_path):
    import json

    from safetensors.torch import load_file, save_file

    from pathotrain.engine import trainable_state
    from pathotrain.pathosam import export as pathosam_export

    model = _tiny_concept(monkeypatch)
    state = trainable_state(model)
    for v in state.values():
        if v.is_floating_point():
            v.add_(1.0)
    phrases = {0: ["cell", "nucleus"], 5: ["neoplastic cell"]}
    cfg = {"task_type": "concept", "task": {"phrases": phrases}}
    torch.save({"model": state, "config": cfg}, tmp_path / "c.ckpt")
    snapshot = tmp_path / "sam3"
    snapshot.mkdir()
    sam = model.sam.state_dict()
    base = {f"detector_model.{k}": torch.zeros_like(v) for k, v in sam.items()}
    base["tracker_model.w"] = torch.ones(2)
    save_file(base, snapshot / "model.safetensors")
    monkeypatch.setattr(pathosam_export, "_sam3_snapshot", lambda revision: snapshot)

    pathosam_export.main(
        [str(tmp_path / "out"), "--mpp", "0.25", "--icc", "--stain-target", "reference"]
        + ["--concept-checkpoint", str(tmp_path / "c.ckpt")]
    )
    out = tmp_path / "out"
    merged = load_file(out / "model.safetensors")
    assert torch.equal(merged["tracker_model.w"], torch.ones(2))  # the tracker stays base
    key = next(k for k in state if k.startswith("sam.detr_decoder.") and k.endswith("weight"))
    assert torch.equal(merged[f"detector_model.{key.removeprefix('sam.')}"], state[key])
    vit = next(k for k in base if ".vision_encoder.backbone." in k)
    assert torch.equal(merged[vit], base[vit])  # the frozen ViT is not written
    card = json.loads((out / "model_card.json").read_text())
    assert card["input"]["icc"] is True
    assert card["input"]["stain_normalization"]["method"] == "macenko"
    assert card["prompt_vocabulary"] == [
        {"phrase": "cell", "synonyms": ["nucleus"], "class_id": 0},
        {"phrase": "neoplastic cell", "synonyms": [], "class_id": 5},
    ]
    assert card["provenance"]["source_metadata"]["fine_tuned"] == ["detector"]
    # Ids 1-4 have no phrase: named placeholders keep the ids 0..5 pathoinfer needs.
    assert [c["name"] for c in card["classes"]] == [
        "cell",
        "class_1",
        "class_2",
        "class_3",
        "class_4",
        "neoplastic cell",
    ]
    loader = pytest.importorskip("pathoinfer.registry.loader")
    assert loader.validate_folder(out).task == "promptable_segmentation"
    with pytest.raises(KeyError, match="no detector_model"):
        pathosam_export.merge_concept(model.sam, {})
    with pytest.raises(TypeError, match="ConceptSam"):
        pathosam_export.export(tmp_path / "x", mpp=0.25, icc=False, checkpoint=tmp_path / "c.ckpt")
