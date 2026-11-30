"""Builds watson/build/hr_preprocessing_pkg.zip - a pip-installable package holding the custom transformers.
Watson Machine Learning needs it because the pickled pipeline refers to the module `hr_preprocessing`,
which does not exist in IBM's stock runtime."""
import shutil
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
shutil.copy(HERE.parent / "src" / "hr_preprocessing.py", HERE / "package" / "hr_preprocessing.py")
out = HERE / "build"
out.mkdir(exist_ok=True)
zpath = out / "hr_preprocessing_pkg.zip"
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
    for f in ("setup.py", "hr_preprocessing.py"):
        z.write(HERE / "package" / f, f)
print("Built", zpath)
