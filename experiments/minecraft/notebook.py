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


def run(kind, project_root, refine=False):
    prepared = project_root / "prepared" / kind
    output = Path.cwd()
    rows = json.loads((prepared / "manifest.json").read_text(encoding="utf-8"))
    report = json.loads((prepared / "data_report.json").read_text(encoding="utf-8"))
    classes = report["classes"]
    seed_experiment()
    partitions = {s: [r for r in rows if r["split"] == s] for s in ("train", "validation", "test")}
    print(json.dumps(report, indent=2))
    for label in classes:
        assert all(any(r["label"] == label for r in data) for data in partitions.values()), label

    fig, axes = plt.subplots(1, min(6, len(classes)), figsize=(12, 2.6))
    for axis, label in zip(axes, classes):
        item = next(r for r in partitions["train"] if r["label"] == label)
        with Image.open(prepared / item["path"]) as image:
            axis.imshow(image)
        axis.set_title(label, fontsize=9)
        axis.axis("off")
    plt.tight_layout()
    plt.show()

    x_train, y_train = load_images(prepared, partitions["train"], classes)
    x_val, y_val = load_images(prepared, partitions["validation"], classes)
    L = tf.keras.layers
    backbone = tf.keras.applications.MobileNetV2(
        input_shape=(SIZE, SIZE, 3), alpha=0.35, include_top=False, weights="imagenet",
    )
    backbone.trainable = False
    extractor = backbone
    augment = tf.keras.Sequential([
        L.RandomTranslation(0.05, 0.05, fill_mode="nearest"),
        L.RandomZoom(0.10, 0.10, fill_mode="nearest"),
        L.RandomContrast(0.12),
    ])
    print("Extracting validation and training features", flush=True)
    val_features = extractor.predict(normalize(x_val), batch_size=48, verbose=0)
    train_features = [extractor.predict(normalize(x_train), batch_size=48, verbose=0)]
    for start in range(0, len(x_train), 96):
        augmented = augment(x_train[start:start+96], training=True)
        train_features.append(extractor.predict_on_batch(normalize(augmented)))
    features = np.concatenate(train_features)
    training_labels = np.tile(y_train, 2)
    del train_features
    print(f"Training features: {features.shape}; validation features: {val_features.shape}", flush=True)

    trials = []
    for width, penalty, dropout in [(96, 0.0001, 0.20), (160, 0.0005, 0.35)]:
        head = tf.keras.Sequential([
            L.InputLayer(input_shape=tuple(features.shape[1:])),
            L.Conv2D(width, 1, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(penalty)),
            L.GlobalAveragePooling2D(),
            L.Dropout(dropout),
            L.Dense(len(classes), activation="softmax"),
        ], name="classification_head")
        head.compile(optimizer=tf.keras.optimizers.Adam(0.001),
                     loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        weights = output / f"candidate_{width}.weights.h5"
        history = head.fit(
            features, training_labels,
            validation_data=(val_features, y_val),
            batch_size=64, epochs=30, verbose=2,
            callbacks=[
                tf.keras.callbacks.ModelCheckpoint(weights, monitor="val_accuracy", mode="max",
                                                    save_best_only=True, save_weights_only=True),
                tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", mode="max", patience=6),
                tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=2, factor=0.5),
            ],
        ).history
        head.load_weights(weights)
        trials.append((max(history["val_accuracy"]), width, head, history))
        weights.unlink()
    _, width, head, history = max(trials, key=lambda trial: trial[0])
    model = tf.keras.Sequential([extractor, head], name=f"{kind}_classifier")
    model.build((None, SIZE, SIZE, 3))
    selection = "Head dengan akurasi validation tertinggi"
    train_values, validation_values = features[:len(y_train)], val_features
    predictor = head
    if refine and max(history["val_accuracy"]) < .88:
        frozen_model = model
        model = tf.keras.models.clone_model(frozen_model)
        model.set_weights(frozen_model.get_weights())
        tuned_backbone = model.layers[0]
        tuned_backbone.trainable = True
        for layer in tuned_backbone.layers:
            layer.trainable = False
        for layer in tuned_backbone.layers[-65:]:
            layer.trainable = not isinstance(layer, L.BatchNormalization)
        # Keep batch normalization fixed and adapt the late convolution filters.
        model.compile(optimizer=tf.keras.optimizers.Adam(0.00015),
                      loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        fine_weights = output / "fine_tune.weights.h5"
        fine_history = model.fit(
            normalize(x_train), y_train, validation_data=(normalize(x_val), y_val),
            batch_size=48, epochs=14, verbose=2,
            callbacks=[
                tf.keras.callbacks.ModelCheckpoint(fine_weights, monitor="val_accuracy", mode="max",
                                                    save_best_only=True, save_weights_only=True),
                tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", mode="max", patience=4),
                tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=2, factor=0.5),
            ],
        ).history
        fine_score = max(fine_history["val_accuracy"])
        print("Validation fine-tuning:", fine_score, flush=True)
        if fine_score > max(history["val_accuracy"]):
            model.load_weights(fine_weights)
            selection = "Fine-tuning berdasarkan peningkatan validation"
            history = fine_history
            train_values, validation_values = normalize(x_train), normalize(x_val)
            predictor = model
        else:
            model = frozen_model
        fine_weights.unlink()
    print("Pilihan model:", selection, flush=True)
    model.summary()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for axis, metric in zip(axes, ("accuracy", "loss")):
        axis.plot(history[metric], label="Training")
        axis.plot(history[f"val_{metric}"], label="Validation")
        axis.set(xlabel="Epoch", title=metric.capitalize())
        axis.legend()
    plt.tight_layout()
    plt.show()

    # No test data is loaded or scored before selecting the candidate.
    x_test, y_test = load_images(prepared, partitions["test"], classes)
    metrics = {}
    test_prediction = None
    for split, values, labels in [
        ("train", train_values, y_train),
        ("validation", validation_values, y_val),
        ("test", normalize(x_test) if predictor is model else
         extractor.predict(normalize(x_test), batch_size=48, verbose=0), y_test),
    ]:
        pred = predictor.predict(values, verbose=0).argmax(axis=1)
        metrics[split] = float(np.mean(pred == labels))
        if split == "test":
            test_prediction = pred
            print(classification_report(labels, pred, target_names=classes, zero_division=0))
            fig, axis = plt.subplots(figsize=(max(8, len(classes) * .65), max(7, len(classes) * .6)))
            ConfusionMatrixDisplay.from_predictions(labels, pred, display_labels=classes,
                                                   xticks_rotation=70, ax=axis, colorbar=False)
            plt.tight_layout()
            plt.show()
    wrong = np.flatnonzero(test_prediction != y_test)
    if len(wrong):
        pairs = {}
        for i in wrong:
            key = classes[y_test[i]], classes[test_prediction[i]]
            pairs[key] = pairs.get(key, 0) + 1
        print("Pasangan kelas yang paling sering salah (acuan, prediksi):",
              sorted(pairs.items(), key=lambda pair: pair[1], reverse=True)[:5])
        selected = wrong[np.linspace(0, len(wrong) - 1, min(6, len(wrong)), dtype=int)]
        fig, axes = plt.subplots(1, len(selected), figsize=(14, 3), squeeze=False)
        for axis, i in zip(axes[0], selected):
            axis.imshow(x_test[i])
            axis.set_title(f"Acuan: {classes[y_test[i]]}\nPrediksi: {classes[test_prediction[i]]}", fontsize=8)
            axis.axis("off")
        plt.tight_layout()
        plt.show()
    metrics.update(
        selected_width=width,
        selection=selection,
        validation_candidates={str(w): float(score) for score, w, _, _ in trials},
        train_validation_gap=metrics["train"] - metrics["validation"],
        minimum_85=bool(min(metrics["train"], metrics["test"]) >= .85),
        target_95=bool(min(metrics["train"], metrics["test"]) >= .95),
    )
    gap = metrics["train_validation_gap"]
    if gap >= 0.05:
        conclusion = "Indikasi overfitting: gap train–validation minimal 5 poin persentase."
    elif max(metrics["train"], metrics["validation"]) < 0.85:
        conclusion = "Train dan validation sama-sama rendah; periksa underfitting dan kualitas data."
    elif min(metrics["train"], metrics["validation"]) < 0.85:
        conclusion = "Salah satu skor di bawah 85%; periksa kurva dan kelas yang sering salah."
    else:
        conclusion = "Tidak terlihat gap train–validation besar pada ambang diagnostik 5 poin."
    metrics["diagnosis"] = conclusion
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("HASIL AKHIR", json.dumps(metrics, indent=2))

    saved = output / "saved_model"
    model.save(saved, include_optimizer=False)
    lite = output / "tflite"
    lite.mkdir(exist_ok=True)
    converter = tf.lite.TFLiteConverter.from_saved_model(str(saved))
    (lite / "model.tflite").write_bytes(converter.convert())
    (lite / "label.txt").write_text("\n".join(classes) + "\n", encoding="utf-8")
    export_tfjs(model, output / "tfjs_model")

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



project_root = Path.cwd()
if not (project_root / 'prepared').exists():
    project_root = project_root.parent
run('minecraft_masked', project_root, refine=True)

from pathlib import Path
import json

def inference_topology(value):
    if isinstance(value, dict):
        return {
            key: None if key.endswith("_regularizer") else inference_topology(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [inference_topology(item) for item in value]
    return value

model_json = Path("tfjs_model/model.json")
document = json.loads(model_json.read_text(encoding="utf-8"))
document["modelTopology"] = inference_topology(document["modelTopology"])
model_json.write_text(json.dumps(document), encoding="utf-8")
print("TFJS: regularisasi saat training dibuang dari konfigurasi inferensi. Bobot dipertahankan.")
