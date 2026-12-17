import unittest
import numpy as np
import pandas as pd
import sweep as s
from event_scorer import RunWindows, Seizure, smooth_run

class SweepTests(unittest.TestCase):
    def test_frozen_reference(self):
        ref,p=s.load_reference(); self.assertEqual(len(p),43); self.assertEqual(len(ref),774)
        self.assertEqual(ref.groupby('patient_id').first().n_seizures.sum(),451)
        self.assertAlmostEqual(ref.groupby('patient_id').first().test_hours.sum(),2446.0463888888885)
    def test_nonmonotone_choice(self):
        self.assertEqual(s.best(np.array([.5,.1,.7,0]),np.array([2,.5,1,0]),1),2)
    def test_shift_anchor_and_endpoints(self):
        self.assertEqual(s.shifted_cutoff(.7,0),.7)
        self.assertEqual(s.shifted_cutoff(.7,-30),0)
        self.assertGreater(s.shifted_cutoff(.7,30),1)
        self.assertGreater(s.shifted_cutoff(.7,2),.7)
    def test_zero_alarm_and_threshold_only(self):
        run=smooth_run(RunWindows(np.arange(0,100),np.full(100,.8)))
        sm={'generic':{'1':run}}
        sz={'1':[Seizure(10,20)]}
        a=s.score(sm,sz,1,1,'generic',.5); b=s.score(sm,sz,1,1,'threshold_only',.5)
        self.assertEqual(a,b); self.assertEqual(a['n_detected'],1)
        self.assertEqual(s.score(sm,sz,1,1,'generic',1.000001)['n_detected'],0)
    def test_paired_summary(self):
        rows=[]
        for mode,variants in [('common_threshold',s.VARS),('calibrated_shift',s.POLICIES)]:
            for p in ('a','b'):
                for v in variants:
                    for g,sens,fa in [(0,.8,3),(1,.5 if v=='personalized' else .2,.9),(2,0,0)]:
                        rows.append(dict(mode=mode,variant=v,patient_id=p,grid=g,sensitivity=sens,fa_per_24h=fa))
        curve,summary=s.summarize(pd.DataFrame(rows),nboot=50)
        q=summary[(summary['mode']=='calibrated_shift')&(summary.variant=='personalized')&(summary.budget==1)].iloc[0]
        self.assertAlmostEqual(q.delta_sensitivity,.3); self.assertTrue(q.matched_within_tolerance)
        self.assertEqual(q.comparator,'threshold_only'); self.assertAlmostEqual(q.delta_ci_low,.3)

if __name__=='__main__': unittest.main()
