"""Interfață web (Gradio) pentru recunoașterea stilului arhitectural dintr-o fotografie.

Rulare locală:   python app.py      ->  http://127.0.0.1:7860
Ponderile (*.weights.h5) se pun în folderul ./weights (sau în folderul dat prin WEIGHTS_DIR).
"""
import io
import os
import time

import gradio as gr
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0, MobileNetV2, ResNet50
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as prep_mobilenet
from tensorflow.keras.applications.resnet50 import preprocess_input as prep_resnet

WEIGHTS_DIR = os.environ.get("WEIGHTS_DIR", "weights")
IMG_SIZE = 224
PRAG_INCREDERE = 0.75   # sub această valoare afișăm un avertisment

# Ordinea alfabetică folosită la antrenare (Keras sortează folderele claselor)
CLASS_NAMES = ["Ancient_Egyptian", "Art_Deco", "Art_Nouveau", "Baroque", "Bauhaus",
               "Beaux-Arts", "Byzantine", "Gothic", "Russian_Revival", "Tudor_Revival"]
LABELS = [c.replace("_", " ") for c in CLASS_NAMES]
NUM_CLASSES = len(CLASS_NAMES)

# nume afișat -> identificatorul modelului (numele fișierului de ponderi)
MODELE = {"EfficientNetB0": "efficientnetb0", "MobileNetV2": "mobilenetv2",
          "ResNet50": "resnet50", "CNN personalizat": "custom_cnn"}


# ---------------------------------------------------------------------------
# Arhitecturile TREBUIE să fie identice cu cele din notebook, altfel ponderile nu se încarcă.
# ---------------------------------------------------------------------------
augment = tf.keras.Sequential([          # inactiv la inferență, dar păstrat pentru aceeași structură
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.04),
    layers.RandomZoom((-0.15, 0.15)),
    layers.RandomTranslation(0.08, 0.08),
    layers.RandomContrast(0.2),
    layers.RandomBrightness(0.2, value_range=(0, 255)),
], name="augmentation")


def construieste_cnn_personalizat():
    inp = layers.Input((IMG_SIZE, IMG_SIZE, 3))
    x = augment(inp)
    x = layers.Rescaling(1 / 255)(x)
    for filtre in [32, 64, 128, 256]:
        for _ in range(2):
            x = layers.Conv2D(filtre, 3, padding="same", use_bias=False)(x)
            x = layers.BatchNormalization()(x)
            x = layers.ReLU()(x)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    out = layers.Dense(NUM_CLASSES, activation="softmax")(x)
    return models.Model(inp, out, name="custom_cnn")


TRANSFER = {"mobilenetv2": (MobileNetV2, prep_mobilenet),
            "efficientnetb0": (EfficientNetB0, None),
            "resnet50": (ResNet50, prep_resnet)}


def construieste_transfer(nume):
    clasa_baza, prep = TRANSFER[nume]
    # weights=None: nu descărcăm ImageNet, ponderile vin oricum din fișierul nostru
    baza = clasa_baza(include_top=False, weights=None, input_shape=(IMG_SIZE, IMG_SIZE, 3))
    inp = layers.Input((IMG_SIZE, IMG_SIZE, 3))
    x = augment(inp)
    if prep is not None:
        x = layers.Lambda(prep)(x)
    x = baza(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(NUM_CLASSES, activation="softmax")(x)
    return models.Model(inp, out, name=nume)


def construieste_model(nume):
    return construieste_cnn_personalizat() if nume == "custom_cnn" else construieste_transfer(nume)


# ---------------------------------------------------------------------------
# Încărcare model (la prima utilizare, apoi păstrat în memorie)
# ---------------------------------------------------------------------------
_cache = {}


def cale_ponderi(nume):
    return os.path.join(WEIGHTS_DIR, f"{nume}.weights.h5")


def modele_disponibile():
    return {afisat: id_ for afisat, id_ in MODELE.items() if os.path.exists(cale_ponderi(id_))}


def get_model(nume):
    if nume not in _cache:
        m = construieste_model(nume)
        m.load_weights(cale_ponderi(nume))
        _cache[nume] = m
    return _cache[nume]


# ---------------------------------------------------------------------------
# Preprocesare: aceiași pași ca la antrenare
# ---------------------------------------------------------------------------
def pregateste(img):
    img = ImageOps.exif_transpose(img)                     # corectează orientarea pozelor de pe telefon
    img = img.convert("RGB")                               # gri / CMYK / RGBA -> RGB
    img = img.resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)  # toată imaginea, fără decupare
    buf = io.BytesIO()                                     # același JPEG (calitate 95) ca în setul de antrenare
    img.save(buf, format="JPEG", quality=95)
    img = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    return np.expand_dims(np.asarray(img, dtype="float32"), 0)   # valori brute 0-255, normalizarea e în model


def prezice_un_model(x, nume):
    m = get_model(nume)
    t0 = time.perf_counter()
    p = m.predict(x, verbose=0)[0]
    return p, (time.perf_counter() - t0) * 1000


# ---------------------------------------------------------------------------
# Funcțiile interfeței
# ---------------------------------------------------------------------------
def prezice(imagine, nume_afisat):
    if imagine is None:
        raise gr.Error("Încărcați mai întâi o fotografie.")
    p, ms = prezice_un_model(pregateste(imagine), MODELE[nume_afisat])
    top = {LABELS[i]: float(p[i]) for i in range(NUM_CLASSES)}
    i = int(p.argmax())
    # sub prag: nu afișăm niciun stil, doar mesajul că stilul este necunoscut
    if p[i] < PRAG_INCREDERE:
        return None, f"## Acest stil este necunoscut!\n\n*{nume_afisat}, {ms:.0f} ms*"

    top = {LABELS[k]: float(p[k]) for k in range(len(p))}
    mesaj = f"**{LABELS[i]}** ({p[i]:.0%} încredere) — {nume_afisat}, {ms:.0f} ms"
    return top, mesaj


def compara(imagine):
    if imagine is None:
        raise gr.Error("Încărcați mai întâi o fotografie.")
    x = pregateste(imagine)
    randuri = []
    for afisat, id_ in modele_disponibile().items():
        p, ms = prezice_un_model(x, id_)
        i = int(p.argmax())
        stil = LABELS[i] if p[i] >= PRAG_INCREDERE else "Nu cunosc acest stil"
        randuri.append([afisat, stil, f"{p[i]:.0%}", f"{ms:.0f}"])
    return randuri


def construieste_interfata():
    disponibile = modele_disponibile()
    if not disponibile:
        raise FileNotFoundError(f"Nu am găsit fișiere *.weights.h5 în '{WEIGHTS_DIR}'. "
                                f"Copiați ponderile din folderul 'results' de pe Drive.")
    implicit = next(a for a in MODELE if a in disponibile)

    with gr.Blocks(title="Recunoașterea stilului arhitectural") as demo:
        gr.Markdown("# Recunoașterea stilului arhitectural\n"
                    "Încărcați o fotografie a unei clădiri, alegeți modelul și aflați stilul arhitectural. "
                    "Modelele cunosc doar **10 stiluri**: " + ", ".join(LABELS) + ".")
        with gr.Row():
            with gr.Column():
                img = gr.Image(type="pil", label="Fotografia clădirii")
                model_dd = gr.Dropdown(choices=list(disponibile), value=implicit, label="Model")
                btn = gr.Button("Recunoaște stilul", variant="primary")
                btn_all = gr.Button("Compară toate modelele")
            with gr.Column():
                eticheta = gr.Label(num_top_classes=5, label="Stil prezis (primele 5)")
                mesaj = gr.Markdown()
                tabel = gr.Dataframe(headers=["Model", "Stil prezis", "Încredere", "Timp (ms)"],
                                     interactive=False, label="Comparație între modele")
        btn.click(prezice, [img, model_dd], [eticheta, mesaj])
        btn_all.click(compara, [img], [tabel])
    return demo


if __name__ == "__main__":
    construieste_interfata().launch(share=os.environ.get("SHARE") == "1")
