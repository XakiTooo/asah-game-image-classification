"""Train, diagnose and export one image classification experiment."""
import json
import os
import random
from pathlib import Path

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "4")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from PIL import Image
from sklearn.metrics import classification_report, ConfusionMatrixDisplay

SIZE = 96
SEED = 42



import hashlib
import io
from collections import Counter
import pyarrow.parquet as pq
from sklearn.model_selection import GroupShuffleSplit

output = Path.cwd()
project_root = output.parent if (output.parent / "data/gameplay").is_dir() else output
source = project_root / "data" / "gameplay"
if len(list(source.glob("*.parquet"))) != 4:
    import subprocess
    import sys

    subprocess.run([sys.executable, str(project_root / "download.py"), "gameplay"], check=True)

prepared = project_root / "prepared" / "gameplay"
(prepared / "images").mkdir(parents=True, exist_ok=True)

GAMES = [
    "Among Us", "Apex Legends", "Fortnite", "Forza Horizon", "Free Fire",
    "Genshin Impact", "God of War", "Minecraft", "Roblox", "Terraria",
]


def visual_hash(image):
    small = np.asarray(image.convert("L").resize((9, 8)), dtype=np.int16)
    return int.from_bytes(np.packbits(small[:, 1:] > small[:, :-1]).tobytes(), "big")



dest = prepared
paths = sorted(source.glob("*.parquet"))
assert len(paths) == 4, "Need all four gameplay shards"
rows = []
known = set()
for shard in paths:
    table = pq.ParquetFile(shard)
    for batch in table.iter_batches(batch_size=32, columns=["image", "label"]):
        for item in batch.to_pylist():
            blob = item["image"]["bytes"]
            digest = hashlib.sha256(blob).hexdigest()
            if digest in known:
                continue
            known.add(digest)
            label = int(item["label"])
            with Image.open(io.BytesIO(blob)) as image:
                row = {
                    "label": GAMES[label], "hash": visual_hash(image),
                    "size": list(image.size), "source": item["image"]["path"],
                    "id": digest,
                }
                file = dest / "images" / f"{digest}.jpg"
                if not file.exists():
                    image.convert("RGB").save(file, quality=93)
                row["path"] = file.relative_to(dest).as_posix()
                rows.append(row)

print("Gambar unik:", len(rows))
print("Resolusi sumber:", Counter(tuple(row["size"]) for row in rows))

def game_groups(rows):
    """Join visually near-identical frames, regardless of row or class."""
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    # Five disjoint hash bands guarantee a shared band at distance <= 4.
    buckets = {}
    for i, row in enumerate(rows):
        value = row["hash"]
        candidates = set()
        for band, width in enumerate((13, 13, 13, 13, 12)):
            key = band, (value >> (band * 13)) & ((1 << width) - 1)
            members = buckets.setdefault(key, [])
            candidates.update(members)
            members.append(i)
        for j in candidates:
            if (value ^ rows[j]["hash"]).bit_count() <= 4:
                parent[find(i)] = find(j)
    return [find(i) for i in range(len(rows))]



groups = np.asarray(game_groups(rows))
print("Jumlah kelompok:", len(set(groups)))

labels = np.array([GAMES.index(row["label"]) for row in rows])
total = np.bincount(labels, minlength=len(GAMES))
best = None
# Choose the partition based on class counts only, before training.
for train, rest in GroupShuffleSplit(100, train_size=0.70, random_state=42).split(labels, groups=groups):
    for val, test in GroupShuffleSplit(5, train_size=0.5, random_state=43).split(rest, groups=groups[rest]):
        splits = [train, rest[val], rest[test]]
        counts = np.stack([np.bincount(labels[s], minlength=len(GAMES)) for s in splits])
        score = np.square(counts / total - np.array([[0.70], [0.15], [0.15]])).sum()
        if best is None or score < best[0]:
            best = score, splits
for split, indices in zip(("train", "validation", "test"), best[1]):
    for i in indices:
        rows[i].update(split=split, group=int(groups[i]))

partitions = {
    split: [row for row in rows if row["split"] == split]
    for split in ("train", "validation", "test")
}
split_groups = {split: {row["group"] for row in items} for split, items in partitions.items()}
assert sum(map(len, split_groups.values())) == len(set.union(*split_groups.values()))
assert sum(map(len, partitions.values())) == len({row["id"] for row in rows})
assert all({row["label"] for row in items} == set(GAMES) for items in partitions.values())
print(f"{'Game':<18} {'Train':>6} {'Validation':>11} {'Test':>6}")
for game in GAMES:
    counts = [sum(row["label"] == game for row in items) for items in partitions.values()]
    print(f"{game:<18} {counts[0]:>6} {counts[1]:>11} {counts[2]:>6}")
print("Total per subset", {name: len(items) for name, items in partitions.items()})
(output / "split_manifest.json").write_text(json.dumps(rows), encoding="utf-8")

classes = GAMES
fig, axes = plt.subplots(1, 5, figsize=(12, 2.6))
for axis, label in zip(axes, classes):
    item = next(r for r in partitions["train"] if r["label"] == label)
    with Image.open(prepared / item["path"]) as image:
        axis.imshow(image)
    axis.set_title(label, fontsize=9)
    axis.axis("off")
plt.tight_layout()
plt.show()

def load_images(root, rows, classes):
    images = []
    for row in rows:
        with Image.open(root / row["path"]) as image:
            images.append(np.asarray(image.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR)))
    return np.stack(images), np.array([classes.index(row["label"]) for row in rows])


def normalize(images):
    return np.asarray(images, dtype=np.float32) / 127.5 - 1


def seed_experiment():
    # TF-Keras 2.16 passes an integral float as the seed generator's upper
    # bound. Python 3.12 requires an integer for random.randint.
    from tf_keras.src import backend

    class IntegerSeedGenerator(random.Random):
        def randint(self, start, stop):
            return super().randint(int(start), int(stop))

    tf.keras.utils.set_random_seed(SEED)
    backend._SEED_GENERATOR.generator = IntegerSeedGenerator(SEED)



seed_experiment()
x_train, y_train = load_images(prepared, partitions["train"], classes)
x_val, y_val = load_images(prepared, partitions["validation"], classes)
L = tf.keras.layers
augment = tf.keras.Sequential([
    L.RandomTranslation(0.05, 0.05, fill_mode="nearest"),
    L.RandomZoom(0.10, 0.10, fill_mode="nearest"),
    L.RandomContrast(0.12),
])
print("Training:", x_train.shape, "| Validation:", x_val.shape)

backbone = tf.keras.applications.MobileNetV2(
    input_shape=(SIZE, SIZE, 3), alpha=0.35, include_top=False, weights="imagenet",
)
backbone.trainable = False

def build_classifier():
    return tf.keras.Sequential([
        backbone,
        L.Conv2D(96, 1, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(0.0001)),
        L.MaxPooling2D(pool_size=2, strides=1),
        L.GlobalAveragePooling2D(),
        L.Dropout(0.20),
        L.Dense(len(classes), activation="softmax"),
    ], name="gameplay_classifier")

model = build_classifier()
model.build((None, SIZE, SIZE, 3))
assert isinstance(model, tf.keras.Sequential)
assert any(isinstance(layer, L.Conv2D) for layer in model.layers)
assert any(isinstance(layer, L.MaxPooling2D) for layer in model.layers)
model.summary()

val_features = backbone.predict(normalize(x_val), batch_size=48, verbose=0)
original_features = backbone.predict(normalize(x_train), batch_size=48, verbose=0)
augmented_features = []
for start in range(0, len(x_train), 96):
    augmented = augment(x_train[start:start + 96], training=True)
    augmented_features.append(backbone.predict_on_batch(normalize(augmented)))
features = np.concatenate([original_features, *augmented_features])
training_labels = np.tile(y_train, 2)
del augmented_features
print("Fitur training:", features.shape, "| Fitur validation:", val_features.shape)

head = tf.keras.Sequential([
    L.InputLayer(input_shape=backbone.output_shape[1:]),
    *model.layers[1:],
])
head.compile(
    optimizer=tf.keras.optimizers.Adam(0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
weights = output / "best_head.weights.h5"
history = head.fit(
    features, training_labels,
    validation_data=(val_features, y_val),
    epochs=24, batch_size=64, verbose=2,
    callbacks=[
        tf.keras.callbacks.ModelCheckpoint(
            weights, monitor="val_accuracy", mode="max",
            save_best_only=True, save_weights_only=True,
        ),
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", mode="max", patience=6),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=2, factor=0.5),
    ],
).history
head.load_weights(weights)
weights.unlink()

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for axis, metric in zip(axes, ("accuracy", "loss")):
    axis.plot(history[metric], label="Training")
    axis.plot(history[f"val_{metric}"], label="Validation")
    axis.set(xlabel="Epoch", title=metric.capitalize())
    axis.legend()
plt.tight_layout()
plt.show()

x_test, y_test = load_images(prepared, partitions["test"], classes)
predictions = {}
metrics = {}
for split, images, labels in [
    ("train", x_train, y_train),
    ("validation", x_val, y_val),
    ("test", x_test, y_test),
]:
    prediction = model.predict(normalize(images), batch_size=48, verbose=0).argmax(axis=1)
    predictions[split] = prediction
    metrics[split] = float(np.mean(prediction == labels))
    print(f"Akurasi {split}: {metrics[split]:.2%}")
gap = metrics["train"] - metrics["validation"]
print(f"Selisih training dan validation: {gap * 100:.2f} poin persentase")
print("Ambang wajib 85%:", "tercapai" if min(metrics["train"], metrics["test"]) >= .85 else "belum tercapai")
metrics["selected_epoch"] = int(np.argmax(history["val_accuracy"])) + 1
(output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

test_prediction = predictions["test"]
print(classification_report(y_test, test_prediction, target_names=classes, zero_division=0))
errors = Counter(
    (classes[actual], classes[predicted])
    for actual, predicted in zip(y_test, test_prediction)
    if actual != predicted
)
for (actual, predicted), count in errors.most_common(5):
    print(f"{actual} diprediksi {predicted}: {count}")
fig, axis = plt.subplots(figsize=(10, 8))
ConfusionMatrixDisplay.from_predictions(
    y_test, test_prediction, display_labels=classes,
    xticks_rotation=60, ax=axis, colorbar=False,
)
plt.tight_layout()
plt.show()

saved = output / "saved_model"
model.save(saved, include_optimizer=False)
assert (saved / "saved_model.pb").is_file()

lite = output / "tflite"
lite.mkdir(exist_ok=True)
converter = tf.lite.TFLiteConverter.from_saved_model(str(saved))
(lite / "model.tflite").write_bytes(converter.convert())
(lite / "label.txt").write_text("\n".join(classes) + "\n", encoding="utf-8")

def inference_topology(value):
    """Omit training penalties from the JavaScript inference graph."""
    if isinstance(value, dict):
        return {key: None if key.endswith("_regularizer") else inference_topology(item)
                for key, item in value.items()}
    if isinstance(value, list):
        return [inference_topology(item) for item in value]
    return value


def export_tfjs(model, output):
    # Use TensorFlow.js's Layers converter directly. Its CLI eagerly imports
    # converters for unrelated runtimes unavailable on native Windows.
    import importlib.metadata
    import sys
    import types

    package = importlib.metadata.distribution("tensorflowjs").locate_file("tensorflowjs")
    for name, folder in [("tensorflowjs", package), ("tensorflowjs.converters", package / "converters")]:
        if name not in sys.modules:
            module = types.ModuleType(name)
            module.__path__ = [str(folder)]
            sys.modules[name] = module
    from tensorflowjs.converters.keras_h5_conversion import h5_merged_saved_model_to_tfjs_format
    from tensorflowjs import write_weights
    import h5py

    output.mkdir(exist_ok=True)
    temporary = output.parent / "transfer.h5"
    model.save(temporary, include_optimizer=False)
    with h5py.File(temporary, "r") as file:
        topology, weights = h5_merged_saved_model_to_tfjs_format(file)
    manifest = write_weights.write_weights(weights, str(output), write_manifest=False)
    (output / "model.json").write_text(json.dumps({
        "format": "layers-model",
        "generatedBy": "TensorFlow/Keras " + tf.__version__,
        "convertedBy": "TensorFlow.js 4.22.0",
        "modelTopology": inference_topology(topology),
        "weightsManifest": manifest,
    }), encoding="utf-8")
    temporary.unlink()



export_tfjs(model, output / "tfjs_model")
print("TFJS berhasil diekspor")

interpreter = tf.lite.Interpreter(model_path=str(lite / "model.tflite"))
interpreter.allocate_tensors()
input_info = interpreter.get_input_details()[0]
output_info = interpreter.get_output_details()[0]
signature = tf.saved_model.load(str(saved)).signatures["serving_default"]
examples = []
fig, axes = plt.subplots(1, 5, figsize=(13, 3))
for axis, i in zip(axes, np.linspace(0, len(x_test) - 1, 5, dtype=int)):
    sample = normalize(x_test[i:i+1])
    interpreter.set_tensor(input_info["index"], sample)
    interpreter.invoke()
    result = interpreter.get_tensor(output_info["index"])[0]
    np.testing.assert_allclose(result, model(sample, training=False).numpy()[0], atol=0.001)
    saved_result = next(iter(signature(tf.constant(sample)).values())).numpy()[0]
    np.testing.assert_allclose(result, saved_result, atol=0.001)
    examples.append({"prediction": classes[int(result.argmax())], "label": classes[y_test[i]],
                     "probabilities": result.tolist(), "pixels": x_test[i].reshape(-1).tolist()})
    print(f"TFLite: {classes[int(result.argmax())]} | acuan: {classes[y_test[i]]} | skor: {result.max():.1%}")
    axis.imshow(x_test[i])
    axis.set_title(f"{classes[int(result.argmax())]}\nAcuan: {classes[y_test[i]]}", fontsize=8)
    axis.axis("off")
plt.tight_layout()
plt.show()
(output / "inference_check.json").write_text(json.dumps(examples[:2]), encoding="utf-8")
