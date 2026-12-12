"""Prepara Olivetti y LFW y guarda las particiones compartidas del laboratorio."""

import argparse
import hashlib
import json
import tarfile
from collections import Counter
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image
from scipy.io import loadmat
from sklearn.datasets import fetch_lfw_people, fetch_olivetti_faces
from sklearn.model_selection import train_test_split

SEED = 42
CACHE = Path(".local/sklearn")
LFW_MIN_PHOTOS = 20
LFW_MAX_IDENTITIES = 50
LFW_FILTER = {"funneled": True, "min_faces_per_person": LFW_MIN_PHOTOS}
OLIVETTI_SHA256 = "b612fb967f2dc77c9c62d3e1266e0c73d5fca46a4b8906c18e454d41af987794"
LFW_SHA256 = "b47c8422c8cded889dc5a13418c4bc2abbda121092b3533a83306f90d900100a"


def check_archive(path, expected_sha256):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected_sha256:
        raise ValueError(f"SHA-256 incorrecto para el archivo original {path}.")


def load_olivetti(archive):
    if archive is None:
        faces = fetch_olivetti_faces(data_home=CACHE, shuffle=False)
        images, labels = faces.images, faces.target
    else:
        check_archive(archive, OLIVETTI_SHA256)
        pixels = loadmat(archive)["faces"].T.astype(np.float32)
        pixels -= pixels.min()
        pixels /= pixels.max()
        images = pixels.reshape(400, 64, 64).transpose(0, 2, 1)
        labels = np.repeat(np.arange(40), 10)
    names = [f"ID {label:02d}" for label in range(40)]
    return images, labels, names, np.arange(len(labels))


def read_lfw_archive(path):
    check_archive(path, LFW_SHA256)
    with tarfile.open(path, "r|gz") as archive:
        identities = {}
        for member in archive:
            parts = PurePosixPath(member.name).parts
            if member.isfile() and len(parts) == 3 and parts[0] == "lfw_funneled" and parts[2].endswith(".jpg"):
                identities[member.name] = parts[1].replace("_", " ")

    counts = Counter(identities.values())
    files = sorted(name for name in identities if counts[identities[name]] >= LFW_MIN_PHOTOS)
    positions = {name: index for index, name in enumerate(files)}
    names, labels = np.unique([identities[name] for name in files], return_inverse=True)
    images = np.empty((len(files), 62, 47), dtype=np.float32)
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            if member.name in positions:
                with archive.extractfile(member) as source, Image.open(source) as image:
                    # Reproduce el recorte y la escala inicial de fetch_lfw_people.
                    pixels = np.asarray(image.crop((78, 70, 172, 195)).resize((47, 62)), dtype=np.float32)
                    images[positions[member.name]] = (pixels / 255.0).mean(axis=2)

    order = np.random.RandomState(SEED).permutation(len(files))
    return images[order], labels[order], names


def load_lfw(archive):
    if archive is None:
        faces = fetch_lfw_people(data_home=CACHE, color=False, resize=0.5, **LFW_FILTER)
        images, labels, names = faces.images, faces.target, faces.target_names
    else:
        images, labels, names = read_lfw_archive(archive)

    counts = np.bincount(labels, minlength=len(names))
    selected = sorted(range(len(names)), key=lambda label: (-counts[label], names[label]))[:LFW_MAX_IDENTITIES]
    source_ids = np.flatnonzero(np.isin(labels, selected))
    remap = {old: new for new, old in enumerate(selected)}
    images = np.stack([
        np.asarray(Image.fromarray(images[index]).resize((64, 64), Image.Resampling.BILINEAR))
        for index in source_ids
    ])
    return images, [remap[labels[index]] for index in source_ids], names[selected], source_ids


def partition(images, labels, names, source_ids):
    x = np.asarray(images, dtype=np.float32)[:, None]
    y = np.asarray(labels, dtype=np.int64)
    classes = np.asarray(names, dtype=str)
    indices = np.arange(len(y))
    dev, test = train_test_split(indices, test_size=0.25, stratify=y, random_state=SEED)
    train, val = train_test_split(dev, test_size=0.20, stratify=y[dev], random_state=SEED)

    if x.shape != (len(y), 1, 64, 64) or not np.isfinite(x).all() or x.min() < 0 or x.max() > 1:
        raise ValueError("Se esperaban imágenes grises float32 de 64 × 64 en [0, 1].")
    if source_ids.shape != y.shape or len(np.unique(source_ids)) != len(y):
        raise ValueError("Cada foto debe tener un identificador de origen único.")
    if not np.array_equal(np.sort(np.concatenate((train, val, test))), indices):
        raise ValueError("Las particiones deben cubrir todas las fotos sin solaparse.")
    expected_labels = np.arange(len(classes))
    if any(not np.array_equal(np.unique(y[split]), expected_labels) for split in (train, val, test)):
        raise ValueError("TRAIN, VAL y TEST deben contener todas las identidades.")
    return dict(x=x, y=y, classes=classes, sample_ids=source_ids, train=train, val=val, test=test)


@contextmanager
def atomic_output(path, mode, **options):
    temporary = NamedTemporaryFile(mode, dir=path.parent, delete=False, **options)
    temporary_path = Path(temporary.name)
    try:
        with temporary:
            yield temporary
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def save(base, data, directory):
    directory.mkdir(parents=True, exist_ok=True)
    labels = data["y"]
    total_by_label = np.bincount(labels).tolist()
    manifest = {
        "base": base,
        "seed": SEED,
        "shape": list(data["x"].shape),
        "classes": [
            {"label": label, "name": name, "count": total_by_label[label]}
            for label, name in enumerate(data["classes"].tolist())
        ],
        "splits": {
            split: {"count": len(data[split]), "by_label": np.bincount(labels[data[split]]).tolist()}
            for split in ("train", "val", "test")
        },
    }
    if base == "lfw":
        manifest["selection"] = {
            **LFW_FILTER, "max_identities": LFW_MAX_IDENTITIES, "order": "count_desc_then_name_asc"
        }
    with atomic_output(directory / f"{base}.npz", "wb") as output:
        np.savez_compressed(output, **data)
    with atomic_output(directory / f"{base}.json", "w", encoding="utf-8") as output:
        output.write(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salida", type=Path, default=Path("data"))
    parser.add_argument("--archivo-olivetti", type=Path, help="Archivo .mat original de Olivetti")
    parser.add_argument("--archivo-lfw", type=Path, help="Archivo .tgz original de LFW funneled")
    args = parser.parse_args()
    for base, loader, source in (
        ("olivetti", load_olivetti, args.archivo_olivetti),
        ("lfw", load_lfw, args.archivo_lfw),
    ):
        data = partition(*loader(source))
        save(base, data, args.salida)
        sizes = "/".join(str(len(data[split])) for split in ("train", "val", "test"))
        print(f"{base}: {len(data['y'])} fotos, {len(data['classes'])} identidades, TRAIN/VAL/TEST {sizes}")


if __name__ == "__main__":
    main()
