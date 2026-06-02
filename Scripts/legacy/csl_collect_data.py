import os
import sys

# Add parent directory to path to resolve imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Scripts.collect_pairs import run_collection

if __name__ == "__main__":
    run_collection(sign_lang="CSL", spoken_lang="Chinese")
