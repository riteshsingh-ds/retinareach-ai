
import zipfile
import h5py
from pathlib import Path

MODEL = Path("efficientnet_b0_dr.keras")

print("Model exists:", MODEL.exists())

if not MODEL.exists():
    raise FileNotFoundError(MODEL)

with zipfile.ZipFile(MODEL, "r") as archive:
    print("\nARCHIVE FILES:")
    for name in archive.namelist():
        print(name)

    if "model.weights.h5" not in archive.namelist():
        raise RuntimeError("model.weights.h5 missing!")

    archive.extract(
        "model.weights.h5",
        "model_inspection"
    )

weights_path = Path(
    "model_inspection/model.weights.h5"
)

print("\nHDF5 WEIGHT STRUCTURE:")

with h5py.File(weights_path, "r") as f:

    def inspect(name, obj):
        if isinstance(obj, h5py.Dataset):
            print(
                name,
                "shape =", obj.shape,
                "dtype =", obj.dtype
            )

    f.visititems(inspect)

print("\nNORMALIZATION SEARCH:")

with h5py.File(weights_path, "r") as f:
    found = []

    def find_normalization(name, obj):
        if "normalization" in name.lower():
            found.append(name)

    f.visititems(find_normalization)

    if found:
        for item in found:
            print("FOUND:", item)
    else:
        print("NO NORMALIZATION WEIGHTS FOUND")
