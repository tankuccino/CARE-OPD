"""Convert the text of a figure PDF to outlines with Ghostscript.

AAAI requires CID and Identity-H fonts to be converted to outlines, including
fonts inside figures. Matplotlib embeds TrueType fonts (pdf.fonttype 42) as
Type0 fonts with Identity-H encoding, and Type 3 fonts are not allowed either,
so the camera-ready figures keep no fonts at all. Images are kept lossless and
at their original resolution.
"""

import shutil
import subprocess
from pathlib import Path


def outline_fonts(pdf):
    pdf = Path(pdf)
    gs = shutil.which("gs")
    if not gs:
        raise SystemExit("Install Ghostscript (gs) to outline the PDF fonts.")
    tmp = pdf.with_suffix(".outlined.pdf")
    subprocess.run(
        [
            gs,
            "-q",
            "-dNOPAUSE",
            "-dBATCH",
            "-dSAFER",
            "-sDEVICE=pdfwrite",
            "-dNoOutputFonts",
            "-dAutoFilterColorImages=false",
            "-sColorImageFilter=FlateEncode",
            "-dDownsampleColorImages=false",
            "-dCompatibilityLevel=1.5",
            f"-sOutputFile={tmp}",
            str(pdf),
        ],
        check=True,
    )
    tmp.replace(pdf)
    print(f"Converted the text of {pdf.name} to outlines")
