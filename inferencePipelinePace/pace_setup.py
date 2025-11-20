import subprocess
import os

def setup_amd_pace_modules():
    try:
        repo_dir = '/app/src/inferencePipeline/AMD-PACE'
        assert os.path.exists(repo_dir), "AMD-PACE repository directory does not exist."
        print("🔧 Building AMD-PACE ...")
        subprocess.run(
            # pip install --no-build-isolation -e .
            ["pip", "install", "--no-build-isolation", "-v", "."],
            cwd=repo_dir,
            check=True
        )
        print("✅ AMD-PACE installed successfully.")
    except subprocess.CalledProcessError as e:
        print(f"❌ Error installing AMD-PACE: {e}")
    except Exception as e:
        print(f"⚠️ Other error: {e}")

if __name__ == "__main__":
    setup_amd_pace_modules()