# pathotrain - dataloader

> [!WARNING]
> For research use only. Not a medical device.

## Segmentation dataloader

Annotations are GeoJSON (QuPath style, level-0 pixels). Convert other formats
first, e.g. ASAP XML:

```bash
uv run python -m patchology.utilities.xml_to_geojson data/train/annotations data/train/geo_json_annotations
```

You will have to write your own script for converting proprietary formats to compatible GeoJSON format.

Pass a list of slide directories and a list of annotation directories; each
slide is paired with the `.geojson` of the same stem found in any of them.
Unmatched slides or annotations are skipped with a warning.

```
train/
  slides/                 slide_name-xx.tif
  geo_json_annotations/   slide_name-xx.geojson
```

Keyword arguments go to `patchology.SegmentationTileGenerator`:

```python
from patchology import TilingConfig

kwargs = dict(
    class_map={"invasive tumor": 1, "tumor-associated stroma": 2},
    roi_class="roi",
    object_mask_overlap=0.2,  # keep tiles with >= 20% ground truth
    tiling=TilingConfig(tile_size=512, tile_mpp=0.5),
)
```

Add `color=ColorConfig(icc=True, stain_normalization="macenko")` (from `patchology`) to
convert tiles to sRGB or normalise H&E stains; both are off by default. Exported tiles
keep these colours, so use the same settings for every split.

Both datasets subclass `torch.utils.data.Dataset`.

**Lazy (on the fly):** tiles every slide once, then reads each tile and mask
from the slide when the DataLoader asks for it.

```python
from torch.utils.data import DataLoader
from pathotrain.dataloader import SegmentationDataset

slides = ["data/train/slides", "data/train_02/slides"]
annotations = ["data/train/geo_json_annotations", "data/train_02/geo_json_annotations"]
train = SegmentationDataset(slides, annotations, **kwargs)
val = SegmentationDataset(["data/val/slides"], ["data/val/geo_json_annotations"], **kwargs)
loader = DataLoader(train, batch_size=16, shuffle=True, num_workers=4)
for image, mask in loader:  # (B, 3, H, W) float32 in [0, 1], (B, H, W) int64
    ...
```

**Offline:** write tiles and masks once per split, then train from disk.

```python
from pathotrain.dataloader import SegmentationTileFolderDataset, export_segmentation_tiles

export_segmentation_tiles(slides, annotations, "tiles", "train", **kwargs)
export_segmentation_tiles(
    ["data/val/slides"], ["data/val/geo_json_annotations"], "tiles", "val", **kwargs
)
train = SegmentationTileFolderDataset("tiles/train")
```

Layout: `tiles/<split>/images/<slide>_<x>_<y>.png`, `masks/<slide>_<x>_<y>.png`
(lossless labels) and `tiles.csv`. Export refuses a split folder that is not empty
(both exporters): delete it to re-export, or export each slide set to its own split.

Tiles from elsewhere, without `tiles.csv`: pass the two directories and files
are paired by stem (images without a mask, and masks without an image, are
skipped with a warning).

```python
bcss = SegmentationTileFolderDataset(images="tissue-bcss/images", masks="tissue-bcss/masks")
```

Images of different sizes cannot be batched as they are: crop them to one size
in the transform, e.g. `train_transform(crop=512)`. A side shorter than the crop
is padded first: grey (`fill`) in the image, `mask_fill` (255, ignored) in the mask,
so the padding never counts in the loss or IoU.

Every image in a tile folder must have the same resolution (um per pixel): a
512 px crop covers 256 um at 0.5 um/px but 128 um at 0.25 um/px, so mixed
resolutions change the apparent size of the tissue. Slide datasets resample every
slide to `tile_mpp`, and an export from one config is uniform, but a folder of
tiles from elsewhere carries no resolution, so pathotrain cannot check it. Resample
such images to one um/px (the one you will infer at) before training.

Class content per tile, e.g. to weight sampling: `class_fraction[i, k]` is the
share of tile `i`'s pixels with label `k` (column 0 background, `ignore_index`
pixels in no column). `SegmentationDataset` takes it from patchology, the folder
dataset from `tiles.csv` (`class_<k>` columns), or else reads every mask once on
first use. Detection datasets have `class_count[i, k]`, boxes per label.
`pathotrain.dataloader.sampling` turns either into a class-weighted training
sampler (the `sampling:` section of the segmentation and detection configs).
For tile folders of mixed sizes, `sampling.by_area: true` also weights each image
by its area (`image_area`, pixels) in `augmentation.crop` windows, and an epoch
then defaults to the total area in crops.

Both datasets take `transform(tile, mask)`, called with the `(H, W, 3)` uint8
tile and `(H, W)` uint8 mask; its return value is the sample. Use it for
augmentation:

```python
def augment(tile, mask):
    out = aug(image=tile, mask=mask)  # e.g. any (image, mask) pipeline
    return out["image"], out["mask"]


train = SegmentationDataset(dirs, transform=augment, **kwargs)
```

With `roi_class`, use `CrossEntropyLoss(ignore_index=255)`.

### Augmentation

`pathotrain.dataloader.augmentation` (torchvision v2) gives a ready
`transform` for each split. Both end in the same normalisation (ImageNet
mean/std by default) and return `(3, H, W)` float32 and `(H, W)` int64 tensors.

```python
from pathotrain.dataloader.augmentation import eval_transform, train_transform

train = SegmentationDataset(slides, annotations, transform=train_transform(n=3, m=5), **kwargs)
val = SegmentationDataset(val_slides, val_annotations, transform=eval_transform(), **kwargs)
```

- `train_transform`: optional random crop, flips and 90 degree rotations, then
  H&E RandAugment (`n` random operations at magnitude `m`) from
  [pathology-he-auto-augment](https://github.com/DIAGNijmegen/pathology-he-auto-augment)
  (Faryna et al., MIDL 2021): translate, shear, rotate, brightness, sharpness,
  colour, contrast, equalize, identity, HSV shift and HED stain shift. The
  operations and magnitude ranges follow the reference, which used `n=3, m=5`;
  `m` above 15 destroys tissue structure. `n=0` keeps only flips and rotations.
- Scanner artifacts (off by default): `blur`, `noise` and `jpeg` are the
  probabilities of slight defocus blur, sensor noise and JPEG compression, e.g.
  `train_transform(blur=0.2, noise=0.2, jpeg=0.2)`. They change the tile only.
- `eval_transform`: normalisation only, on the whole tile.
- `crop`: tile larger than you train on (e.g. `tile_size=576`) and pass
  `crop=512` to `train_transform`, for shift augmentation without border artefacts.
  Segmentation validation then scores whole tiles from overlapping 512 px windows
  (`SegmentationTask(window=512)`); detection refuses `crop` when it evaluates.
  A validation tile whose sides the model cannot take (FPN, U-Net++ and others need
  multiples of 32, nnU-Net of 64) is padded for the forward pass and scored as is.
- `foreground_crop`: with `crop`, the probability that the window is centred on a
  labelled pixel or box centre rather than placed uniformly (e.g. `0.33`, as
  nnU-Net), for sparse classes in tile folders. Training refuses it for slide
  splits, whose tiles are already selected for ground truth.
- Geometric operations fill uncovered mask pixels with 255, so use
  `CrossEntropyLoss(ignore_index=255)` with augmentation too.

`HEDJitter`, `HSVJitter`, `Enhance` and `RandomRot90` are torchvision v2 transforms, so
they also fit in your own `v2.Compose` (wrap inputs as `tv_tensors.Image` / `Mask`).

## Instance segmentation dataloader

`InstanceTileFolderDataset` reads tiles with an instance mask (one id per object, 0
background) and a type mask (class per pixel, 0 background, 255 ignored). They come from
three folders paired by file stem, each with an optional prefix that is removed first.
For PanNuke, `img_X.png`, `inst_X.png` and `sem_X.png` pair as `X`. `cellseg` uses it.

```python
from pathotrain.cellseg.instances import add_hv_maps
from pathotrain.dataloader import InstanceTileFolderDataset
from pathotrain.dataloader.augmentation import train_transform

train = InstanceTileFolderDataset(
    "pannuke/train/images",
    "pannuke/train/inst_masks",
    "pannuke/train/sem_masks",
    transform=train_transform(),  # default eval_transform(): ImageNet normalisation
    target_transform=add_hv_maps,  # optional: adds HoVer-Net's "hv" maps
    image_prefix="img_",
    instance_prefix="inst_",
    type_prefix="sem_",
    contours=True,  # the instance masks are nucleus outlines
)
image, target = train[0]  # (3, H, W) float32; {"inst": (H, W) int64, "type": (H, W) int64}
```

- Both masks go through the same augmentation as the image. Pixels a geometric operation
  uncovers become 255 in `type` and background in `inst`.
- `target_transform` runs on the target after augmentation, in the loader workers. Use
  it for targets that depend on the augmented geometry, such as distance maps.
- `contours=True` is for conversions that store 1 px object outlines instead of ids.
  `instances_from_contours` derives the ids: object pixels that are not on an outline
  split into 4-connected pieces, and outline pixels on an object go to the nearest piece.

## Detection dataloader

`DetectionDataset` is the detection counterpart of `SegmentationDataset`: the
same slide and GeoJSON directories, with keyword arguments going to
`patchology.DetectionTileGenerator`. Each annotated object becomes the
bounding box of its polygon.

```python
from torch.utils.data import DataLoader
from patchology import TilingConfig
from pathotrain.dataloader import DetectionDataset
from pathotrain.dataloader.augmentation import eval_transform, train_transform
from pathotrain.detection import collate

kwargs = dict(
    class_map={"class01": 0, "class02": 1},  # labels 0 .. num_classes - 1
    roi_class="roi",
    roi_fill=(255, 255, 255),  # paint outside the ROI instead of skipping tiles that cross it
    min_box_visibility=0.6,  # keep an object cut by the tile edge if 60% of its box shows
    min_objects=1,  # keep tiles with at least one object (0 adds empty tiles)
    tiling=TilingConfig(tile_size=512, tile_mpp=0.5),
)
train = DetectionDataset(slides, annotations, transform=train_transform(boxes=True), **kwargs)
val = DetectionDataset(val_slides, val_annotations, transform=eval_transform(boxes=True), **kwargs)
loader = DataLoader(train, batch_size=8, shuffle=True, num_workers=4, collate_fn=collate)
for images, targets in loader:  # (B, 3, H, W); one {"boxes", "labels"} dict per image
    ...
```

**Offline:** write tiles and a COCO `_annotations.coco.json` once per split,
then train from disk.

```python
from pathotrain.dataloader import DetectionTileFolderDataset, export_detection_tiles

export_detection_tiles(slides, annotations, "tiles", "train", **kwargs)
export_detection_tiles(val_slides, val_annotations, "tiles", "valid", **kwargs)
train = DetectionTileFolderDataset("tiles/train", transform=train_transform(boxes=True))
```

Layout: `tiles/<split>/<slide>_<x>_<y>.png` and `tiles/<split>/_annotations.coco.json`
(boxes `[x, y, w, h]` in tile pixels, `category_id = label + 1`, each image's
`slide`, `x`, `y`). This is Roboflow's layout, which RF-DETR's own trainer and
other COCO tools read; name the splits `train`, `valid` and `test` for them.
`DetectionTileFolderDataset` reads any COCO folder in this layout, with labels
in category id order (names in `ds.class_names`).

- A sample is the image and `{"boxes": (N, 4) float32 [x1, y1, x2, y2] pixels,
  "labels": (N,) int64}`, as `pathotrain.detection.DetectionTask` takes.
  `collate` keeps the targets as a list, since `N` differs per tile.
- `class_map` is required, with labels `0 .. num_classes - 1`; several
  annotation classes may share a label.
- `boxes=True` makes the transforms move boxes with the tile (flips, 90 degree
  turns, crop, RandAugment's translate, shear and rotate), clip them to it and
  drop those under 1 px. Rotation and shear grow a box to enclose its turned
  corners. A crop clips boxes without applying `min_box_visibility` again, so
  prefer tiling at the training size to cropping.

## Paired-tile dataloader

For image-to-image translation (virtual staining with `pathotrain.pathogen`):
two folders of registered tiles per split, paired by file stem. Tiles of a pair
must have one size; unpaired tiles are skipped with a warning.

```
HE/train/wsi003_id1002_x22528_y69632.jpg    IHC/train/wsi003_id1002_x22528_y69632.jpg
```

```python
from pathotrain.dataloader import PairedTileDataset, paired_transform

train = PairedTileDataset(["HE/train"], ["IHC/train"], paired_transform(True, crop=512))
val = PairedTileDataset(["HE/val"], ["IHC/val"], paired_transform(False, crop=512))
source, target = train[0]  # (3, 512, 512) float32 in [0, 1] each
```

`paired_transform(train, crop, resize)` applies the same geometry to both
tiles: an optional resize, a random (train) or centre (val) crop, and for
training flips and 90 degree turns. It never changes colours, since the
target's colours are what a translation model learns.

### Tiles from a registered slide pair

To make those folders from whole slides, register the IHC slide to its H&E
slide (`pathotrain.registration`, see its README) and export the pairs:

```python
from patchology import TilingConfig
from pathotrain.dataloader.registration import export_registered_tiles
from pathotrain.registration import register

reg = register("he_slides/0_HE_val.tiff", "ihc_slides/0_KI67_val.tiff")
export_registered_tiles(reg, "tiles/train", tiling=TilingConfig(tile_size=1024, tile_mpp=1.0))
# tiles/train/source/0_HE_val_<x>_<y>.png  H&E
# tiles/train/target/0_HE_val_<x>_<y>.png  IHC over the same tissue
```

The H&E is tiled by `patchology.TileGenerator` (keyword arguments go to it);
each IHC tile is read from the slide through the registration and warped onto
the H&E tile's grid, so no warped whole slide is written. A pair is dropped
when less than `min_target_tissue` (default 0.1) of its IHC tile is tissue,
e.g. where the IHC section tore or lies off the slide; `tiles/<slide>.csv`
records each kept pair's `target_tissue`. Pale fat that fills a tile scores only ~0.1-0.15,
so raise it with care; 0 keeps every pair.

## Self-supervised and classification dataloaders

For `pathotrain.histossl`: unlabelled tiles, the multi-crop views of DINO-style
methods, and labelled tiles for the linear probe.

```python
from patchology import TilingConfig
from torch.utils.data import DataLoader
from pathotrain.dataloader import (
    ClassTileDataset,
    MultiCropTransform,
    UnlabelledSlideDataset,
    UnlabelledTileFolderDataset,
    multicrop_collate,
)

views = MultiCropTransform(global_crops=2, local_crops=8)  # 224 and 98 px views
train = UnlabelledSlideDataset(
    ["data/slides"], views, tiling=TilingConfig(tile_size=224, tile_mpp=0.5)
)
# or tiles already on disk: UnlabelledTileFolderDataset(["tiles/train"], views)
loader = DataLoader(train, batch_size=32, shuffle=True, num_workers=8, collate_fn=multicrop_collate)
for batch in loader:  # {"global": (2, 32, 3, 224, 224), "local": (8, 32, 3, 98, 98)}
    ...
```

- `UnlabelledSlideDataset` tiles every slide in the folders once with
  `patchology.TileGenerator` (keyword arguments go to it: `tiling`, `tissue`,
  `artifacts`, `roi`, ...); no annotations. `UnlabelledTileFolderDataset` reads
  png, jpg and tif files. Without a transform, a sample is the `(3, H, W)` tile
  in `[0, 1]`.
- `MultiCropTransform`: each view is a random resized crop (`global_scale`
  0.32-1, `local_scale` 0.05-0.32 of the tile), flips and 90 degree turns, HED
  and HSV jitter (`hed`, `hsv`, 0.05), blur (`blur`, probability 0.5), optional
  JPEG (`jpeg`), then normalisation (mean = std = 0.5, Midnight's, by default).
  `mask=` adds one patch-token mask per global view under `"masks"`.
- `multicrop_collate` stacks views first: `(views, batch, 3, H, W)`.

Labelled tiles, from class folders (`root/<class>/*.png`) or a CSV with `path`
and `label` columns (paths relative to `root`, default the CSV's folder):

```python
train = ClassTileDataset("crc/train")  # class_names: sorted folders
val = ClassTileDataset(csv="crc/val.csv", class_names=train.class_names)
image, label = train[0]  # (3, H, W) in [0, 1], index into class_names
```

Pass the train split's `class_names` to the others, so the indices agree even
when a split lacks a class; a label outside them is an error.

## Image-caption pairs

For contrastive image-text training (`pathotrain.pathoclip`): one JSONL per
split, `{"image": ..., "caption": ..., "group": ...}`, image paths relative to
the JSONL's folder (or `root`). `group` (optional, default the caption) names
the pairs that share a caption, e.g. the panels of one figure.

```python
from pathotrain.dataloader.caption import CaptionDataset

train = CaptionDataset("arch/train.jsonl")
sample = train[0]  # {"image": PIL RGB, "caption": str, "group": int, ...}
```

ARCH (CC BY-NC-SA 4.0, research use only) converts from its unzipped
`books_set/` and `pubmed_set/` with `python -m pathotrain.dataloader.caption arch
~/data/arch ~/data/arch`: `train.jsonl`, `val.jsonl`, `test.jsonl` (80/10/10,
split by group so a figure's panels stay together; ARCH has no official split).

## Tests

```bash
uv run pytest packages/pathotrain/tests
```

## License

Apache License 2.0, see [LICENSE](LICENSE).
