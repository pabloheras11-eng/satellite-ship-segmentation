"""
01_explore_data.py — Exploratory data analysis of the Airbus Ship Detection dataset.

What it does
------------
1. Loads train_ship_segmentations_v2.csv (one row per ship, NaN = image without ships).
2. Decodes / encodes run-length encoded (RLE) masks.
3. Quantifies the class imbalance: images with ships, ships per image, ship size.
4. Saves figures and a summary to --out-dir.

Usage
-----
    python scripts/01_explore_data.py --self-test
    python scripts/01_explore_data.py
    python scripts/01_explore_data.py --data-dir /kaggle/input/airbus-ship-detection --out-dir /kaggle/working/eda

------------------------------------------------------------------------------
CÓMO TRABAJAR ESTE SCRIPT (borra este bloque cuando termines)
------------------------------------------------------------------------------
Hay 4 TODOs. Hazlos en orden y ejecuta `--self-test` después de cada uno:

    TODO 1  rle_decode          (RLE -> máscara)
    TODO 2  rle_encode          (máscara -> RLE)
    TODO 3  ship_area_from_rle  (área de un barco sin decodificar)
    TODO 4  compute_stats       (estadísticas del dataset)

    python scripts/01_explore_data.py --self-test

El self-test no necesita datos: usa ejemplos pequeños hechos a mano.
Se para en la primera comprobación que falle y te dice qué esperaba.
El resto del script (gráficas, CLI, lectura del CSV) ya está hecho: léelo,
porque usa tus funciones y te ayuda a entender para qué sirven.

Reglas: solo NumPy y pandas. Si te atascas, pide una pista antes que la solución.
------------------------------------------------------------------------------
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no window needed, figures are written to disk
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

IMG_SHAPE = (768, 768)
CSV_NAME = "train_ship_segmentations_v2.csv"
IMG_DIR_NAME = "train_v2"
PROJECT_ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- RLE


def rle_decode(rle: str | float, shape: tuple[int, int] = IMG_SHAPE) -> np.ndarray:
    """Decode an RLE string into a binary mask of `shape` (uint8, 1 = ship).

    RLE is a list of "start length" pairs. Starts are 1-indexed and pixels are
    numbered column by column (Fortran order). NaN / empty string -> empty mask.
    """
    # TODO 1 ------------------------------------------------------------------
    # Ejemplo: para una imagen de 4x3, los píxeles se numeran así (por columnas):
    #       1  5  9
    #       2  6 10
    #       3  7 11
    #       4  8 12
    # "2 2 7 1" significa: empezando en el píxel 2, 2 píxeles (2 y 3);
    # empezando en el 7, 1 píxel (7). Esos son los píxeles de barco.
    #
    # Pistas:
    #   1. Si `rle` no es un string (es NaN, un float) o está vacío -> máscara de ceros.
    #   2. Crea un vector 1D de ceros de tamaño alto*ancho (dtype=np.uint8).
    #   3. Convierte el string en números: rle.split() -> np.asarray(..., dtype=np.int64)
    #   4. Los inicios están en las posiciones pares y las longitudes en las impares.
    #      Pista de slicing: numbers[0::2] y numbers[1::2]
    #   5. Cuidado: el RLE empieza a contar en 1 y NumPy en 0.
    #   6. Pon a 1 cada tramo [inicio, inicio + longitud).
    #   7. Pasa de 1D a 2D con reshape(shape, order=...). ¿Qué "order" corresponde
    #      a "por columnas"? Mira la documentación de np.reshape.
    flat = np.zeros(shape[0] * shape[1], dtype=np.uint8)
    if not isinstance(rle, str) or not rle.strip():
        return flat.reshape(shape, order="F")

    numbers = np.asarray(rle.split(), dtype=np.int64)
    starts = numbers[0::2] - 1  # to 0-indexed
    lengths = numbers[1::2]
    for start, length in zip(starts, lengths):
        flat[start : start + length] = 1
    return flat.reshape(shape, order="F")


def rle_encode(mask: np.ndarray) -> str:
    """Encode a binary mask as an RLE string (inverse of `rle_decode`)."""
    # TODO 2 ------------------------------------------------------------------
    # Tienes que hacer el camino inverso: máscara 2D -> "inicio longitud inicio longitud ..."
    # Con la máscara del ejemplo de arriba, debe devolver exactamente "2 2 7 1".
    # Una máscara vacía devuelve "".
    #
    # Pistas:
    #   1. Aplana la máscara con el MISMO orden que usaste al decodificar.
    #   2. Un tramo de unos empieza donde el valor pasa de 0 a 1 y termina donde
    #      pasa de 1 a 0. Busca los índices donde un píxel es distinto del anterior.
    #   3. Problema: ¿y si la máscara empieza o termina con un 1? Truco: añade un 0
    #      al principio y otro al final (np.concatenate) antes de buscar cambios.
    #   4. Los cambios salen alternados: inicio, fin, inicio, fin...
    #      longitud = fin - inicio.
    #   5. No olvides que el RLE cuenta desde 1.
    #   6. Une los números en un string separado por espacios: " ".join(map(str, ...))
    # Se puede hacer sin ningún bucle for. Si te sale con bucle, vale igual de momento.
    flat = mask.flatten(order="F")
    padded = np.concatenate([[0], flat, [0]])
    changes = np.where(padded[1:] != padded[:-1])[0]  #
    starts = changes[0::2] + 1  # convert to 1-indexed
    lengths = changes[1::2] - changes[0::2]
    rle = " ".join(map(str, np.column_stack((starts, lengths)).flatten()))
    return rle


def ship_area_from_rle(rle: str | float) -> int:
    """Number of ship pixels in an RLE string, without decoding the full mask."""
    # TODO 3 ------------------------------------------------------------------
    # El dataset tiene unos 80.000 barcos. Decodificar 80.000 máscaras de 768x768 solo
    # para contar píxeles es muy lento. ¿Qué parte del RLE ya te dice cuántos píxeles hay?
    # NaN / string vacío -> 0. Devuelve un int de Python (int(...)), no un np.int64.
    raise NotImplementedError("TODO 3: implementa ship_area_from_rle")


# ------------------------------------------------------------------------- stats


def compute_stats(df: pd.DataFrame, shape: tuple[int, int] = IMG_SHAPE) -> tuple[dict, pd.Series, pd.Series]:
    """Dataset-level statistics.

    Returns:
        summary: dict of scalar statistics (JSON serialisable)
        ships_per_image: Series indexed by ImageId with the number of ships
        areas: Series with the pixel area of every ship
    """
    has_ship = df["EncodedPixels"].notna()  # True if the row is a ship, False if the image is empty

    # TODO 4a -----------------------------------------------------------------
    # ships_per_image: una Serie con índice ImageId y como valor el nº de barcos.
    # Recuerda que hay una fila por barco y que las imágenes vacías tienen una fila con NaN
    # (deben salir con 0, no con 1).
    # Pista: df.groupby("ImageId")["EncodedPixels"]... ¿qué función de agregación
    # de pandas ignora los NaN al contar?
    ships_per_image = None

    # TODO 4b -----------------------------------------------------------------
    # areas: una Serie con el área en píxeles de cada barco (solo las filas con barco).
    # Pista: filtra con has_ship y aplica tu ship_area_from_rle con .map(...)
    areas = None

    if ships_per_image is None or areas is None:
        raise NotImplementedError("TODO 4a/4b: calcula ships_per_image y areas en compute_stats")

    n_images = int(ships_per_image.size)
    pixels_per_image = shape[0] * shape[1]

    # TODO 4c -----------------------------------------------------------------
    # n_with_ships: número de imágenes con al menos un barco (int).
    n_with_ships = None

    # TODO 4d -----------------------------------------------------------------
    # Desbalanceo a nivel de píxel, en %:
    #   pct_ship_pixels_all: píxeles de barco / píxeles totales de TODAS las imágenes
    #   pct_ship_pixels_with_ships: lo mismo, pero contando solo las imágenes que tienen barcos
    # Antes de calcularlo, apunta qué valor esperas. ¿Te sorprende el resultado?
    pct_ship_pixels_all = None
    pct_ship_pixels_with_ships = None

    if n_with_ships is None or pct_ship_pixels_all is None or pct_ship_pixels_with_ships is None:
        raise NotImplementedError("TODO 4c/4d: calcula n_with_ships y los porcentajes de píxeles")

    summary = {
        "n_rows": int(len(df)),
        "n_images": n_images,
        "n_images_with_ships": int(n_with_ships),
        "pct_images_with_ships": 100 * n_with_ships / n_images,
        "n_ships": int(has_ship.sum()),
        "max_ships_per_image": int(ships_per_image.max()),
        "ship_area_mean_px": float(areas.mean()),
        "ship_area_median_px": float(areas.median()),
        "ship_area_min_px": int(areas.min()),
        "ship_area_max_px": int(areas.max()),
        "pct_ship_pixels_all_images": float(pct_ship_pixels_all),
        "pct_ship_pixels_images_with_ships": float(pct_ship_pixels_with_ships),
    }
    return summary, ships_per_image, areas


# ----------------------------------------------------------------------- figures


def plot_ships_per_image(ships_per_image: pd.Series, out_path: Path) -> None:
    counts = ships_per_image.value_counts().sort_index()
    pct = 100 * counts / counts.sum()

    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.bar(counts.index.astype(str), counts.values, color="#1f6fb2")
    ax.set_yscale("log")
    ax.set_xlabel("Ships per image")
    ax.set_ylabel("Number of images (log scale)")
    ax.set_title("How many ships does each image contain?")
    for bar, p in zip(bars, pct.values):
        ax.annotate(f"{p:.1f}%", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_ship_area(areas: pd.Series, out_path: Path) -> None:
    bins = np.logspace(np.log10(max(areas.min(), 1)), np.log10(areas.max() + 1), 50)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.hist(areas, bins=bins, color="#1f6fb2", edgecolor="white")
    ax.set_xscale("log")
    ax.axvline(areas.median(), color="#c0392b", linestyle="--", label=f"median = {areas.median():.0f} px")
    ax.set_xlabel("Ship area (pixels, log scale)")
    ax.set_ylabel("Number of ships")
    ax.set_title(f"Ship size distribution (image = {IMG_SHAPE[0]}×{IMG_SHAPE[1]} = {IMG_SHAPE[0] * IMG_SHAPE[1]:,} px)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_samples(df: pd.DataFrame, img_dir: Path, out_path: Path, n_samples: int, seed: int) -> bool:
    """Show images that contain ships with their masks overlaid.

    Only uses images that actually exist in `img_dir`, so it works with a small
    local subset. Returns False if there was nothing to plot.
    """
    if not img_dir.is_dir():
        print(f"[samples] {img_dir} not found -> skipping sample figure")
        return False

    from PIL import Image  # imported here so the rest works without pillow

    available = {p.name for p in img_dir.glob("*.jpg")}
    with_ships = df[df["EncodedPixels"].notna() & df["ImageId"].isin(available)]
    image_ids = with_ships["ImageId"].unique()
    if len(image_ids) == 0:
        print(f"[samples] no images with ships found in {img_dir} -> skipping sample figure")
        return False

    rng = np.random.default_rng(seed)
    chosen = rng.choice(image_ids, size=min(n_samples, len(image_ids)), replace=False)

    fig, axes = plt.subplots(2, len(chosen), figsize=(3 * len(chosen), 6), squeeze=False)
    for col, image_id in enumerate(chosen):
        image = np.asarray(Image.open(img_dir / image_id).convert("RGB"))
        rles = with_ships.loc[with_ships["ImageId"] == image_id, "EncodedPixels"]
        mask = np.zeros(IMG_SHAPE, dtype=np.uint8)
        for rle in rles:  # one RLE per ship -> combine them
            mask |= rle_decode(rle)

        overlay = image.copy()
        overlay[mask == 1] = (0.4 * overlay[mask == 1] + 0.6 * np.array([255, 40, 40])).astype(np.uint8)

        axes[0, col].imshow(image)
        axes[0, col].set_title(f"{image_id}\n{len(rles)} ship(s)", fontsize=8)
        axes[1, col].imshow(overlay)
        axes[1, col].set_title(f"mask: {mask.sum()} px", fontsize=8)
        for ax in axes[:, col]:
            ax.axis("off")

    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return True


# --------------------------------------------------------------------- self-test


def self_test() -> None:
    """Check the RLE functions and compute_stats on tiny hand-made examples (no data needed)."""
    # Shape (4, 3). Column-major numbering, 1-indexed:
    #   1  5  9
    #   2  6 10
    #   3  7 11
    #   4  8 12
    # "2 2 7 1" -> pixels 2, 3 and 7 are ship.
    expected = np.array([[0, 0, 0],
                         [1, 0, 0],
                         [1, 1, 0],
                         [0, 0, 0]], dtype=np.uint8)
    decoded = rle_decode("2 2 7 1", shape=(4, 3))
    assert decoded.shape == (4, 3), f"wrong shape: {decoded.shape}"
    assert np.array_equal(decoded, expected), f"rle_decode wrong:\n{decoded}\nexpected:\n{expected}"
    print("  ok  rle_decode on a hand-made example")

    assert rle_encode(expected) == "2 2 7 1", f"rle_encode wrong: {rle_encode(expected)!r}"
    print("  ok  rle_encode on a hand-made example")

    assert not rle_decode(float("nan"), shape=(4, 3)).any(), "NaN should decode to an empty mask"
    assert rle_encode(np.zeros((4, 3), dtype=np.uint8)) == "", "empty mask should encode to ''"
    print("  ok  empty masks")

    edge = np.zeros((4, 3), dtype=np.uint8)
    edge[0, 0] = edge[3, 2] = 1  # first and last pixel
    assert rle_encode(edge) == "1 1 12 1", f"edge pixels wrong: {rle_encode(edge)!r}"
    print("  ok  first/last pixel")

    rng = np.random.default_rng(0)
    for _ in range(20):
        mask = (rng.random((64, 48)) > 0.7).astype(np.uint8)
        rle = rle_encode(mask)
        assert np.array_equal(rle_decode(rle, shape=mask.shape), mask), "round trip failed"
        assert ship_area_from_rle(rle) == mask.sum(), "ship_area_from_rle wrong"
    print("  ok  random round trips (decode(encode(mask)) == mask) and areas")

    assert ship_area_from_rle("2 2 7 1") == 3 and ship_area_from_rle(float("nan")) == 0
    print("  ok  ship_area_from_rle")

    # Tiny fake dataset: 3 images of 4x3 = 12 px. "a" has no ships, "b" one ship, "c" two ships.
    df = pd.DataFrame({
        "ImageId": ["a.jpg", "b.jpg", "c.jpg", "c.jpg"],
        "EncodedPixels": [np.nan, "1 4", "1 2", "10 3"],
    })
    summary, ships_per_image, areas = compute_stats(df, shape=(4, 3))
    assert ships_per_image.to_dict() == {"a.jpg": 0, "b.jpg": 1, "c.jpg": 2}, f"ships_per_image wrong: {ships_per_image.to_dict()}"
    assert sorted(areas.tolist()) == [2, 3, 4], f"areas wrong: {areas.tolist()}"
    assert summary["n_images"] == 3 and summary["n_images_with_ships"] == 2 and summary["n_ships"] == 3
    assert abs(summary["pct_images_with_ships"] - 200 / 3) < 1e-6
    assert abs(summary["pct_ship_pixels_all_images"] - 25.0) < 1e-6, summary["pct_ship_pixels_all_images"]
    assert abs(summary["pct_ship_pixels_images_with_ships"] - 37.5) < 1e-6, summary["pct_ship_pixels_images_with_ships"]
    print("  ok  compute_stats on a tiny fake dataset")


# -------------------------------------------------------------------------- main


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="EDA of the Airbus Ship Detection dataset")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data",
                        help=f"folder containing {CSV_NAME} (and optionally {IMG_DIR_NAME}/)")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "outputs" / "eda",
                        help="where figures and summary.json are saved")
    parser.add_argument("--n-samples", type=int, default=6, help="images to show in the sample figure")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--self-test", action="store_true", help="only run the built-in checks and exit")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.self_test:
        print("Running self-test...")
        try:
            self_test()
        except (AssertionError, NotImplementedError) as err:
            print(f"\nSELF-TEST FAILED: {err}")
            return 1
        print("\nAll checks passed.")
        return 0

    csv_path = args.data_dir / CSV_NAME
    if not csv_path.is_file():
        print(f"Could not find {csv_path}\n"
              "Download it from https://www.kaggle.com/competitions/airbus-ship-detection/data "
              "(you must accept the competition rules first) or pass --data-dir.")
        return 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(csv_path)
    print(f"Loaded {csv_path} -> {len(df):,} rows")

    try:
        summary, ships_per_image, areas = compute_stats(df)
    except NotImplementedError as err:
        print(f"\n{err}. Run --self-test first.")
        return 1

    print("\n=== Dataset summary ===")
    for key, value in summary.items():
        print(f"  {key:<36} {value:,.2f}" if isinstance(value, float) else f"  {key:<36} {value:,}")

    with open(args.out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    plot_ships_per_image(ships_per_image, args.out_dir / "ships_per_image.png")
    plot_ship_area(areas, args.out_dir / "ship_area.png")
    plot_samples(df, args.data_dir / IMG_DIR_NAME, args.out_dir / "samples.png", args.n_samples, args.seed)

    print(f"\nFigures and summary.json saved to {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
