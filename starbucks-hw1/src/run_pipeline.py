import argparse
import os
import subprocess
import sys


def run_step(step_name, cmd, cwd):
    print(f"\n=== {step_name} ===")
    result = subprocess.run(cmd, cwd=cwd, check=False)
    if result.returncode != 0:
        print(f"[ERROR] {step_name} failed with exit code {result.returncode}")
        return False
    print(f"[OK] {step_name} completed")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Use quick mode for model training.")
    args = parser.parse_args()

    src_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.dirname(src_dir)

    steps = [
        ("EDA", [sys.executable, os.path.join(src_dir, "make_eda.py")]),
        ("Model Training", [sys.executable, os.path.join(src_dir, "train_models.py")] + (["--quick"] if args.quick else [])),
        ("SHAP Analysis", [sys.executable, os.path.join(src_dir, "shap_analysis.py")]),
    ]

    for name, cmd in steps:
        ok = run_step(name, cmd, cwd=base_dir)
        if not ok:
            if name == "SHAP Analysis":
                print("[WARN] SHAP step skipped/failed. The rest of pipeline outputs are available.")
                continue
            sys.exit(1)

    print("\nPipeline run complete.")
    print("Launch app with: streamlit run app.py")


if __name__ == "__main__":
    main()
