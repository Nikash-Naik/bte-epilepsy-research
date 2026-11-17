"""Versioned source and interval invariants (no patient inputs)."""
import inspect
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from a7_checkpointed_diskbacked_deferred_review import _state_identity, sha256, advance_search

def test_versioned_engine_is_distinct_from_original_if_installed():
    a=Path(inspect.getfile(advance_search))
    assert a.name=='a7_checkpointed_diskbacked_deferred_review.py'
    original=a.with_name('a7_checkpointed_diskbacked_search_review.py')
    if original.exists(): assert sha256(a)!=sha256(original)
