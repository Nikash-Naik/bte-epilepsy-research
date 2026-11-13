"""External EPFL timescoring 0.0.7 comparison on cases where rules coincide.

Install once in isolated test env: python -m pip install timescoring==0.0.7
Runs only when installed; excluded from unit-test count if unavailable.
Timescoring itself merges/splits *reference* seizures, whereas v4 A6 preserves
raw seizure events. T7 (closely separated seizures), T10 (two independent runs),
T11 (QC dropped), and T16 (test-boundary straddler) are intentionally excluded.
"""
import sys
from pathlib import Path
import pytest
pytest.importorskip("timescoring", reason="external reference not installed")
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from event_scorer import Interval, Seizure, postprocess_episodes, score_alarm_events
from timescoring.annotations import Annotation
from timescoring import scoring

@pytest.mark.parametrize('case,seizures,episodes', [
 ('T1',[(100,160)],[(120,130)]),
 ('T2',[(100,160)],[(200,210)]),
 ('T3',[(100,160)],[(230,240)]),
 ('T4',[(100,160)],[(75,80)]),
 ('T5',[],[(500,510),(550,560)]),
 ('T6',[],[(500,510),(900,910)]),
 ('T8',[(100,160)],[(100,110),(130,150)]),
 ('T9',[(100,160)],[]),
 ('T12',[],[(0,600)]),
 ('T13',[(200,260)],[(0,10),(210,230)]),
 ('T14',[],[(0,100),(350,360)]),
 ('T15',[(100,160)],[(0,600)]),
])
def test_public_timescoring_agreement(case, seizures, episodes):
    duration=max([1800]+[t for a,b in seizures+episodes for t in (a,b)])+100
    # Our scorer takes pre-filter episodes; EPFL takes the resulting alarms.
    alarms=postprocess_episodes([Interval(*e) for e in episodes])
    ours=score_alarm_events({'r':alarms},{'r':[Seizure(*s) for s in seizures]},
                            test_hours=duration/3600,usable_test_hours=duration/3600)
    # Convert to independent 1-Hz event annotations. The EPFL reference will
    # reapply its own merge/split; D9 makes <90s merges impossible here.
    ref=Annotation(seizures,1,int(duration))
    hyp=Annotation([(a.start,a.end) for a in alarms],1,int(duration))
    param=scoring.EventScoring.Parameters(toleranceStart=30,toleranceEnd=60,
        minOverlap=0,maxEventDuration=300,minDurationBetweenEvents=90)
    theirs=scoring.EventScoring(ref,hyp,param)
    assert ours['n_detected']==theirs.tp, f'{case}: TP differs'
    assert ours['n_false_alarms']==theirs.fp, f'{case}: FP differs'
