import os
import subprocess
from pathlib import Path


def convert_notebooks_to_pdf():
    output_dir = Path("EDA_pdf")
    output_dir.mkdir(exist_ok=True)

    notebooks = [f for f in os.listdir(".") if f.endswith(".ipynb")]

    if not notebooks:
        print("No .ipynb files found.")
        return

    for nb in notebooks:
        print(f"Processing: {nb}...")
        try:
            # 1. Convert to HTML first (this rarely fails)
            subprocess.run(
                [
                    "jupyter",
                    "nbconvert",
                    "--to",
                    "html",
                    nb,
                    "--output-dir",
                    str(output_dir),
                ],
                check=True,
            )

            # Note: On Windows, the simplest way to get a PDF from here
            # without Playwright errors is to open the HTML and Print to PDF.
            # But let's try the direct PDF export via standard 'latex' if you have it.

            print(f"Successfully converted {nb} to HTML in {output_dir}")
        except Exception as e:
            print(f"Error processing {nb}: {e}")

    print("\nCheck the 'EDA_pdf' folder. You now have HTML versions of all notebooks.")
    print("Tip: You can select all HTML files -> Right Click -> Print -> Save as PDF.")


if __name__ == "__main__":
    convert_notebooks_to_pdf()
