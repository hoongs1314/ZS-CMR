#!/usr/bin/env python3
"""COCO 2014/2017 / NUS-WIDE / MIRFlickr-25K 公共数据整理。Python >=3.10，仅依赖 NumPy。"""
import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

VERSION = "1.4.0"
NUS21 = sorted("""
sky clouds person water animal grass buildings window plants lake ocean road
flowers sunset reflection rocks vehicle snow tree beach mountain
""".split())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_line(stream, value):
    stream.write(json.dumps(value, ensure_ascii=False) + "\n")


def lines(path):
    return path.read_text(encoding="utf-8-sig").splitlines()


def read_json(path):
    # 本工具只整理图文与类别，不保留庞大的实例分割多边形。
    return json.loads(path.read_text(encoding="utf-8"),
                      object_hook=lambda d: {k: v for k, v in d.items() if k != "segmentation"})


def unique(values, name):
    require(len(values) == len(set(values)), f"{name} 存在重复 ID/名称")


def image_present(path):
    require(path.is_file() and path.stat().st_size > 0, f"图片缺失或为空：{path}")


def binary_column(path, n):
    data = np.loadtxt(path, dtype=np.int64, ndmin=1)
    require(data.shape == (n,), f"{path} 行数/列数不匹配：{data.shape}")
    require(np.isin(data, [0, 1]).all(), f"{path} 含非 0/1 标签")
    return data.astype(np.uint8)


def coco_year(root):
    years = [year for year in (2014, 2017)
             if all((root / "annotations" / f"{kind}_{split}{year}.json").is_file()
                    for kind in ("captions", "instances") for split in ("train", "val"))]
    require(len(years) == 1,
            "输入目录应包含一套完整的 COCO 2014 或 2017 标注："
            "annotations/captions_train年份.json、captions_val年份.json、"
            "instances_train年份.json、instances_val年份.json。"
            "未找到完整标注或同时存在两个年份；请指向单一年份的数据集目录。")
    return years[0]


def nus_images(root):
    # 服务器使用 Flickr，保留旧版 images 目录兼容。
    for name in ("Flickr", "images"):
        if (root / name).is_dir():
            return root / name
    raise FileNotFoundError(f"{root} 下缺少 Flickr 或 images 图片目录")


def coco(root, images, out):
    year = coco_year(root)
    sources = []
    records = {}
    caption_ids = set()
    category_list = None
    text_count = 0
    per_split = {}
    with (out / "texts.jsonl").open("w", encoding="utf-8", newline="\n") as texts:
        for split in (f"train{year}", f"val{year}"):
            print(f"读取 COCO {split} 标注……", flush=True)
            cp = root / "annotations" / f"captions_{split}.json"
            ip = root / "annotations" / f"instances_{split}.json"
            sources.extend([cp, ip])
            caps = read_json(cp)
            inst = read_json(ip)
            cats = sorted(inst["categories"], key=lambda c: c["name"])
            current = [{"column": i, "name": c["name"], "original_id": c["id"]}
                       for i, c in enumerate(cats)]
            unique([c["name"] for c in current], "COCO 类别名称")
            unique([c["original_id"] for c in current], "COCO 类别 ID")
            require(len(current) == 80, "需要官方 COCO 80 类标注")
            if category_list is None:
                category_list = current
            require(category_list == current, "COCO train/val 类别定义不一致")
            columns = {c["original_id"]: c["column"] for c in current}
            ids = [im["id"] for im in caps["images"]]
            unique(ids, f"COCO {split} 图片")
            unique([im["id"] for im in inst["images"]], f"COCO {split} 实例图片")
            require(set(ids) == {im["id"] for im in inst["images"]},
                    f"{split} 描述与实例标注的图片集合不一致")
            require(not set(ids).intersection(records), "COCO train/val 图片 ID 重叠")
            filenames = {im["id"]: im["file_name"] for im in inst["images"]}
            local = {}
            for im in caps["images"]:
                require(filenames[im["id"]] == im["file_name"], "COCO 图片文件名不一致")
                rel = (Path(split) / im["file_name"]).as_posix()
                image_present(images / rel)
                local[im["id"]] = {
                    "sample_id": f"coco:{im['id']}", "original_id": im["id"],
                    "image_path": rel, "original_split": split,
                    "text_ids": [], "label_columns": set(),
                }
            for ann in inst["annotations"]:
                require(ann["image_id"] in local, "COCO 实例标注指向未知图片")
                require(ann["category_id"] in columns, "COCO 存在未知类别")
                local[ann["image_id"]]["label_columns"].add(columns[ann["category_id"]])
            del inst
            split_texts = 0
            for cap in sorted(caps["annotations"], key=lambda c: c["id"]):
                require(cap["image_id"] in local, "COCO 描述指向未知图片")
                require(cap["id"] not in caption_ids, "COCO caption_id 重复")
                caption_ids.add(cap["id"])
                tid = f"coco:caption:{cap['id']}"
                rec = local[cap["image_id"]]
                rec["text_ids"].append(tid)
                write_line(texts, {
                    "text_id": tid, "sample_id": rec["sample_id"],
                    "kind": "caption", "original_id": cap["id"], "text": cap["caption"],
                })
                # 空描述保留，但不会计入具备有效文本的筛选条件。
                rec["has_text"] = rec.get("has_text", False) or bool(cap["caption"].strip())
                split_texts += 1
            text_count += split_texts
            per_split[split] = {"images": len(local), "captions": split_texts}
            records.update(local)
            del caps, local
    ordered = [records[k] for k in sorted(records)]
    labels = np.zeros((len(ordered), len(category_list)), dtype=np.uint8)
    has_text = np.zeros(len(ordered), dtype=bool)
    splits = {}
    with (out / "samples.jsonl").open("w", encoding="utf-8", newline="\n") as samples:
        for row, rec in enumerate(ordered):
            cols = sorted(rec.pop("label_columns"))
            labels[row, cols] = 1
            has_text[row] = rec.pop("has_text", False)
            rec["row_index"] = row
            splits.setdefault(rec["original_split"], []).append(row)
            write_line(samples, rec)
    np.save(out / "labels.npy", labels)
    labeled = labels.any(axis=1)
    subsets = {
        "all": np.arange(len(ordered), dtype=np.int64),
        "labeled": np.flatnonzero(labeled),
        "labeled_with_text": np.flatnonzero(labeled & has_text),
        "unlabeled": np.flatnonzero(~labeled),
        "no_text": np.flatnonzero(~has_text),
        **{f"official_{k}": np.asarray(v, dtype=np.int64) for k, v in splits.items()},
    }
    np.savez(out / "subsets.npz", **subsets)
    write_json(out / "categories.json", {"columns": category_list})
    return sources, {
        "coco_year": year, "samples": len(ordered), "text_records": text_count,
        "label_shape": list(labels.shape), "per_official_split": per_split,
        "subset_counts": {k: len(v) for k, v in subsets.items()},
    }


def nuswide(root, images, out):
    listing = root / "ImageList" / "Imagelist.txt"
    concepts = root / "Concepts81.txt"
    if not concepts.is_file():
        concepts = root / "ConceptsList" / "Concepts81.txt"
    vocab_path = root / "NUS_WID_Tags" / "TagList1k.txt"
    tags_path = root / "NUS_WID_Tags" / "AllTags1k.txt"
    raw_path = root / "NUS_WID_Tags" / "All_Tags.txt"
    sources = [listing, concepts, vocab_path, tags_path, raw_path]
    names = [s.strip().replace("\\", "/") for s in lines(listing)]
    unique(names, "NUS-WIDE 图片清单")
    basenames = [Path(s).name for s in names]
    unique(basenames, "NUS-WIDE 图片文件名")
    n = len(names)
    classes = sorted(s.strip() for s in lines(concepts) if s.strip())
    unique(classes, "NUS-WIDE 类别")
    require(len(classes) == 81 and set(NUS21).issubset(classes), "需要官方 NUS-WIDE 81 类定义")
    print(f"读取 NUS-WIDE {n} 个样本的完整人工标签……", flush=True)
    labels = np.empty((n, len(classes)), dtype=np.uint8)
    for col, name in enumerate(classes):
        path = root / "Groundtruth" / "AllLabels" / f"Labels_{name}.txt"
        sources.append(path)
        labels[:, col] = binary_column(path, n)
    np.save(out / "labels.npy", labels)
    columns21 = [classes.index(c) for c in NUS21]
    write_json(out / "categories.json", {
        "columns": [{"column": i, "name": name} for i, name in enumerate(classes)],
        "common21_names": NUS21, "common21_columns": columns21,
    })
    vocab = [s.strip() for s in lines(vocab_path)]
    require(len(vocab) == 1000 and all(vocab), "TagList1k 必须包含 1000 个非空词")
    unique(vocab, "TagList1k")
    write_json(out / "tag_vocabulary.json", vocab)
    official = {}
    split_by_name = {}
    for split, filename in (("train", "TrainImagelist.txt"), ("test", "TestImagelist.txt")):
        p = root / "ImageList" / filename
        sources.append(p)
        entries = [s.strip().replace("\\", "/") for s in lines(p)]
        unique(entries, f"NUS-WIDE {split}")
        official[split] = set(entries)
        for name in entries:
            require(name not in split_by_name, "NUS-WIDE 官方 train/test 重叠")
            split_by_name[name] = split
    require(set(split_by_name) == set(names), "NUS-WIDE 官方划分未完整对应总清单")
    tags = np.lib.format.open_memmap(out / "tags_1k.npy", mode="w+", dtype=np.uint8, shape=(n, 1000))
    nonzero_tags = np.zeros(n, dtype=bool)
    raw_nonempty = np.zeros(n, dtype=bool)
    split_rows = {"train": [], "test": []}
    print("逐行对齐图片、原始用户标签与 1K 标签……", flush=True)
    with tags_path.open(encoding="utf-8-sig") as tf, raw_path.open(encoding="utf-8-sig") as rf, \
            (out / "samples.jsonl").open("w", encoding="utf-8", newline="\n") as sf, \
            (out / "texts.jsonl").open("w", encoding="utf-8", newline="\n") as xf:
        for row, (official_path, filename) in enumerate(zip(names, basenames)):
            line = tf.readline()
            require(line and not (set(line) - set("01 \t\r\n")), f"1K 标签第 {row + 1} 行含非法字符或缺失")
            values = np.fromstring(line, sep=" ", dtype=np.int64)
            require(values.shape == (1000,) and np.isin(values, [0, 1]).all(),
                    f"1K 标签第 {row + 1} 行格式错误")
            tags[row] = values
            positive = np.flatnonzero(values)
            nonzero_tags[row] = len(positive) > 0
            raw_line = rf.readline()
            require(bool(raw_line), f"原始标签缺少第 {row + 1} 行")
            parts = raw_line.strip().split(maxsplit=1)
            flickr_id = Path(filename).stem.split("_", 1)[1]
            require(parts and parts[0] == flickr_id, f"原始标签第 {row + 1} 行与图片 ID 不匹配")
            raw_text = parts[1] if len(parts) == 2 else ""
            raw_nonempty[row] = bool(raw_text.strip())
            # 支持官方分类目录及用户已有的扁平 images 目录。
            rel = official_path if (images / official_path).is_file() else filename
            image_present(images / rel)
            sid = f"nuswide:{Path(filename).stem}"
            raw_id, tag_id = f"{sid}:raw_tags", f"{sid}:tags_1k"
            split = split_by_name[official_path]
            split_rows[split].append(row)
            write_line(sf, {
                "row_index": row, "sample_id": sid, "original_id": flickr_id,
                "official_image_path": official_path, "image_path": rel,
                "original_split": split, "text_ids": [raw_id, tag_id],
            })
            write_line(xf, {"text_id": raw_id, "sample_id": sid,
                            "kind": "raw_tags", "text": raw_text})
            write_line(xf, {"text_id": tag_id, "sample_id": sid,
                            "kind": "tags_1k", "text": " ".join(vocab[i] for i in positive)})
            if (row + 1) % 50000 == 0:
                print(f"已处理 {row + 1}/{n}", flush=True)
        require(not tf.read().strip(), "AllTags1k 行数多于图片清单")
        require(not rf.read().strip(), "All_Tags 行数多于图片清单")
    tags.flush()
    del tags
    has21 = labels[:, columns21].any(axis=1)
    subsets = {
        "all": np.arange(n, dtype=np.int64),
        "labeled81": np.flatnonzero(labels.any(axis=1)),
        "common21": np.flatnonzero(has21),
        "common21_nonempty_1k": np.flatnonzero(has21 & nonzero_tags),
        "common21_empty_1k": np.flatnonzero(has21 & ~nonzero_tags),
        "empty_1k": np.flatnonzero(~nonzero_tags),
        "empty_raw_tags": np.flatnonzero(~raw_nonempty),
        **{f"official_{k}": np.asarray(v, dtype=np.int64) for k, v in split_rows.items()},
    }
    np.savez(out / "subsets.npz", **subsets)
    return sources, {
        "samples": n, "text_records": n * 2, "label_shape": list(labels.shape),
        "subset_counts": {k: len(v) for k, v in subsets.items()},
    }


MIR_IMAGE_COUNT = 25000
MIR_CONCEPTS = sorted("""
animals baby bird car clouds dog female flower food indoor lake male night people
plant_life portrait river sea sky structures sunset transport tree water
""".split())
MIR_RELEVANT = sorted("""
baby bird car clouds dog female flower male night people portrait river sea tree
""".split())


def mir_annotation_matrix(folder, concepts, suffix, count):
    """官方标注每行是一个从 1 开始的图片编号，不是二值标签向量。"""
    labels = np.zeros((count, len(concepts)), dtype=np.uint8)
    sources = []
    for col, name in enumerate(concepts):
        path = folder / f"{name}{suffix}.txt"
        if name == "flower" and not suffix and not path.is_file():
            # 兼容截图中的具体文件名；不修改原文件。
            alternate = folder / "flowertxt"
            if alternate.is_file():
                path = alternate
        ids = [int(v) for v in path.read_text(encoding="utf-8-sig").split()]
        unique(ids, str(path))
        require(all(1 <= value <= count for value in ids), f"{path} 包含越界图片编号")
        labels[np.asarray(ids, dtype=np.int64) - 1, col] = 1
        sources.append(path)
    return labels, sources


def mirflickr(root, images, out):
    annotations = root / "mirflickr25k_annotations_v080"
    require(annotations.is_dir(), f"缺少官方标注目录：{annotations}")
    ids = sorted(int(p.stem[2:]) for p in images.glob("im*.jpg")
                 if p.stem[2:].isdigit())
    require(ids == list(range(1, MIR_IMAGE_COUNT + 1)),
            f"需要完整 MIRFlickr-25K 的 im1.jpg 至 im{MIR_IMAGE_COUNT}.jpg，"
            f"当前识别到 {len(ids)} 个图片编号；请核对输入目录与解压层级")
    tags_root = images / "meta" / "tags"
    raw_root = images / "meta" / "tags_raw"
    require(tags_root.is_dir(), f"缺少用户标签目录：{tags_root}")
    has_raw = raw_root.is_dir()
    labels, sources = mir_annotation_matrix(annotations, MIR_CONCEPTS, "", len(ids))
    available_relevant = [c for c in MIR_RELEVANT
                          if (annotations / f"{c}_r1.txt").is_file()]
    missing_relevant = [c for c in MIR_RELEVANT if c not in available_relevant]
    relevant, relevant_sources = mir_annotation_matrix(
        annotations, available_relevant, "_r1", len(ids))
    if missing_relevant:
        print(f"可选 _r1 标注：找到 {len(available_relevant)}/14 类；"
              "仅保存实际存在的列，缺失类别记录在 report.json 中。", flush=True)
    sources.extend(relevant_sources)
    for path in (annotations / "README.txt", images / "doc" / "readme.txt"):
        if path.is_file():
            sources.append(path)
    np.save(out / "labels.npy", labels)
    if available_relevant:
        np.save(out / "labels_relevant.npy", relevant)
    write_json(out / "categories.json", {
        "columns": [{"column": i, "name": c, "source_file": sources[i].name}
                    for i, c in enumerate(MIR_CONCEPTS)],
        "label_semantics": "official v0.80 potential labels",
        "relevant_columns": [
            {"column": i, "name": c, "source_file": f"{c}_r1.txt",
             "potential_column": MIR_CONCEPTS.index(c)}
            for i, c in enumerate(available_relevant)],
        "relevant_semantics": "official v0.80 relevant labels, round 1; stored separately",
    })
    has_text = np.zeros(len(ids), dtype=bool)
    raw_nonempty = np.zeros(len(ids), dtype=bool)
    text_count = 0
    with (out / "samples.jsonl").open("w", encoding="utf-8", newline="\n") as sf, \
            (out / "texts.jsonl").open("w", encoding="utf-8", newline="\n") as tf:
        for row, image_id in enumerate(ids):
            rel = f"im{image_id}.jpg"
            image_present(images / rel)
            sid = f"mirflickr:{image_id}"
            text_ids = []
            variants = [("tags", tags_root)]
            if has_raw:
                variants.append(("raw_tags", raw_root))
            for kind, directory in variants:
                path = directory / f"tags{image_id}.txt"
                # 保留每行标签的边界、顺序与多词短语，不做词频筛选或截断。
                tags = [line.strip() for line in lines(path) if line.strip()]
                text = " ".join(tags)
                tid = f"{sid}:{kind}"
                text_ids.append(tid)
                write_line(tf, {"text_id": tid, "sample_id": sid,
                                "kind": kind, "tags": tags, "text": text})
                if kind == "tags":
                    has_text[row] = bool(tags)
                else:
                    raw_nonempty[row] = bool(tags)
                sources.append(path)
                text_count += 1
            write_line(sf, {
                "row_index": row, "sample_id": sid, "original_id": image_id,
                "image_path": rel, "original_split": None, "text_ids": text_ids,
            })
            if (row + 1) % 5000 == 0:
                print(f"MIRFlickr 已处理 {row + 1}/{len(ids)}", flush=True)
    labeled = labels.any(axis=1)
    subsets = {
        "all": np.arange(len(ids), dtype=np.int64),
        "labeled": np.flatnonzero(labeled),
        "labeled_with_text": np.flatnonzero(labeled & has_text),
        "unlabeled": np.flatnonzero(~labeled),
        "no_text": np.flatnonzero(~has_text),
    }
    if available_relevant:
        subsets["relevant_labeled"] = np.flatnonzero(relevant.any(axis=1))
    if has_raw:
        subsets["empty_raw_tags"] = np.flatnonzero(~raw_nonempty)
    np.savez(out / "subsets.npz", **subsets)
    return sources, {
        "samples": len(ids), "text_records": text_count,
        "label_shape": list(labels.shape),
        "relevant_label_shape": list(relevant.shape) if available_relevant else None,
        "missing_relevant_classes": missing_relevant,
        "annotation_version": "v080", "raw_tags_available": has_raw,
        "subset_counts": {k: len(v) for k, v in subsets.items()},
    }


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["coco", "nuswide", "mirflickr"])
    parser.add_argument("--input", type=Path, required=True, help="数据集根目录（包含标注和图片子目录）")
    parser.add_argument("--output", type=Path, required=True, help="新的或空的输出目录")
    args = parser.parse_args()
    root, out = args.input.resolve(), args.output.resolve()
    if args.dataset == "coco":
        images = root
    elif args.dataset == "nuswide":
        images = nus_images(root)
    else:
        images = root / "mirflickr"
    if args.dataset == "coco":
        coco_year(root)
    require(root.is_dir() and images.is_dir(), "输入目录或图片目录不存在")
    require(out != root and out != images, "输出目录必须与输入目录分开")
    require(not out.exists() or (out.is_dir() and not any(out.iterdir())),
            "输出目录非空；请指定一个新的输出目录，避免覆盖已有数据")
    out.mkdir(parents=True, exist_ok=True)
    processor = {"coco": coco, "nuswide": nuswide, "mirflickr": mirflickr}[args.dataset]
    sources, report = processor(root, images, out)
    print("记录标注来源摘要……", flush=True)
    write_json(out / "metadata.json", {
        "schema_version": 1, "tool_version": VERSION, "dataset": args.dataset,
        "coco_year": report.get("coco_year"),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(), "numpy": np.__version__,
        "input_root": str(root), "image_root": str(images),
        "image_paths_relative_to": "image_root",
        "row_order": {"coco": "ascending COCO image_id",
                      "nuswide": "official Imagelist.txt order",
                      "mirflickr": "ascending numeric MIRFlickr image ID"}[args.dataset],
        "labels": "uint8 multi-hot; columns defined by categories.json",
        "text_policy": {
            "coco": "all captions, unchanged",
            "nuswide": "raw user tags plus separate 1K-vocabulary-order serialization; no tokenization/truncation",
            "mirflickr": "Flickr tags and optional raw tags kept separately; line boundaries preserved as tags arrays; no vocabulary filtering or truncation",
        }[args.dataset],
        "sources": [{"path": p.relative_to(root).as_posix(), "bytes": p.stat().st_size,
                     "sha256": sha256(p)} for p in sources],
        "excluded_operations": ["image copy/resize", "feature extraction", "new train/test split"],
    })
    # 最后才写完成报告；异常中断的目录不会含此成功标记。
    report.update(status="complete", image_check="all listed files exist and are nonempty; no decoding",
                  source_image_hashes=False)
    write_json(out / "report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    print(f"输出目录：{out}", flush=True)


if __name__ == "__main__":
    main()
