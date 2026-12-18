"""Run the repo's scripts/train_fprm.py with fresh graphs drawn from the anti-BF family."""
import runpy, sys
REPO = r"C:/Users/oskwe/Desktop/Looped Transformers"
sys.path.insert(0, REPO)
sys.path.insert(0, r"C:/Users/oskwe/Desktop/Looped Transformers Claude/bf_probe/bias")
import antibf
antibf.install()
sys.argv = [REPO + "/scripts/train_fprm.py"] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
