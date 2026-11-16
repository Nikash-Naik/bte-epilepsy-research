"""Run the pinned PR #18 event runner on Windows. The only change: paths passed to `git` use
forward slashes (git rejects 'HEAD:src\\x.py'). No scoring logic is touched."""
import importlib.util
import sys
from pathlib import Path

runner = Path(sys.argv[1])
sys.argv = [str(runner)] + sys.argv[2:]
spec = importlib.util.spec_from_file_location("runner", runner)
mod = importlib.util.module_from_spec(spec)
sys.modules["runner"] = mod
spec.loader.exec_module(mod)
_git = mod.git
mod.git = lambda repo, *args: _git(repo, *[a.replace("\\", "/") if isinstance(a, str) else a for a in args])
mod.main()
