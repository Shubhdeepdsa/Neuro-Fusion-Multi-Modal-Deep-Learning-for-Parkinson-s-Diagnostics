import os
import pandas as pd


def generate_report(output_file="datasets_report.txt", base_dir="datasets"):
    with open(output_file, "w", encoding="utf-8") as f:
        f.write("DATASETS OVERVIEW REPORT\n")
        f.write("==========================\n\n")

        # We will keep track of directories containing non-tabular datasets (like images/audio)
        # to provide a summary of files in them as well.

        total_tabular_files = 0

        for root, dirs, files in os.walk(base_dir):
            tabular_files = [
                file
                for file in files
                if file.endswith((".csv", ".xlsx", ".xls", ".data", ".txt"))
            ]

            for file in tabular_files:
                file_path = os.path.join(root, file)

                # Skip requirements.txt or other obvious non-data files
                if file == "requirements.txt" or file.startswith("."):
                    continue

                try:
                    df = None
                    if file.endswith(".csv"):
                        df = pd.read_csv(file_path, low_memory=False)
                    elif file.endswith(".xlsx") or file.endswith(".xls"):
                        df = pd.read_excel(file_path)
                    elif file.endswith(".data"):
                        df = pd.read_csv(file_path, low_memory=False)
                    elif file.endswith(".txt"):
                        # Test if it's actually structured data
                        try:
                            df = pd.read_csv(file_path, sep="\t", low_memory=False)
                            if len(df.columns) < 2:
                                df = pd.read_csv(file_path, low_memory=False)
                        except:
                            pass

                    if df is not None and len(df.columns) > 1:
                        total_tabular_files += 1
                        f.write(f"Dataset File: {file_path}\n")
                        f.write(f"Total Rows: {len(df)}\n")
                        f.write(f"Total Columns: {len(df.columns)}\n")

                        f.write("Column Names and Data Types:\n")
                        for col, dtype in df.dtypes.items():
                            f.write(f"  - {col}: {dtype}\n")

                        f.write("\nSample Row:\n")
                        if not df.empty:
                            sample_row = df.iloc[0].to_dict()
                            for col, val in sample_row.items():
                                f.write(f"  {col}: {val}\n")
                        else:
                            f.write("  [No data rows found]\n")

                        f.write("-" * 60 + "\n\n")
                except Exception as e:
                    # Ignore files that aren't actually readable structure
                    pass

        # Directory Summary for non-tabular (train/test images/audio)
        f.write("\nNON-TABULAR DATASET FOLDERS SUMMARY (Images/Audio)\n")
        f.write("===================================================\n")

        # Simple aggregation by folder
        folder_stats = {}
        for root, dirs, files in os.walk(base_dir):
            media_files = [
                file
                for file in files
                if file.lower().endswith((".png", ".jpg", ".jpeg", ".wav", ".mp3"))
            ]
            if media_files:
                folder_stats[root] = len(media_files)

        for folder, count in sorted(folder_stats.items()):
            f.write(f"Folder: {folder}\n")
            f.write(f"  -> Contains {count} media files (images/audio)\n")

        f.write("\nEnd of Report.\n")


if __name__ == "__main__":
    generate_report("datasets_report.txt", "datasets")
    print("Report generated successfully as datasets_report.txt")
