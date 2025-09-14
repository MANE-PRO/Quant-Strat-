#!/usr/bin/env python3
"""
Script to fix CSV files by removing trailing commas that cause parsing errors.
"""

import glob
import os


def fix_csv_file(file_path):
    """Fix a CSV file by removing trailing commas."""
    print(f"Fixing {file_path}...")

    with open(file_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    fixed_lines = []
    for line in lines:
        # Remove trailing comma if it exists
        if line.rstrip().endswith(","):
            line = line.rstrip()[:-1] + "\n"
        fixed_lines.append(line)

    with open(file_path, "w", encoding="utf-8") as f:
        f.writelines(fixed_lines)

    print(f"Fixed {file_path}")


def main():
    """Fix all CSV files in the stock-fundamentals directory."""
    csv_files = glob.glob("files/stock-fundamentals/*.csv")

    for csv_file in csv_files:
        fix_csv_file(csv_file)

    print("All CSV files have been fixed!")


if __name__ == "__main__":
    main()
