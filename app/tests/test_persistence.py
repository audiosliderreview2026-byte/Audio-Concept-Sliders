import concurrent.futures
import json
import tempfile
import unittest
import uuid
from pathlib import Path
import model
import persistence
from init_db import initialize_db
from export_results import export


class PersistenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.old=model.DBFILENAME
        model.DBFILENAME=Path(self.tmp.name)/'db.sqlite'
        initialize_db(model.DBFILENAME);persistence.migrate()
    def tearDown(self):
        model.DBFILENAME=self.old;self.tmp.cleanup()
    def test_concurrent_registration(self):
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            users=list(pool.map(persistence.assign,['a','b','a','c','d','e','b','f']))
        mapping={pid:{r['userID'] for r in users if r['prolificID']==pid} for pid in ['a','b','c','d','e','f']}
        self.assertTrue(all(len(ids)==1 for ids in mapping.values()))
        self.assertEqual(len({next(iter(ids)) for ids in mapping.values()}),6)
    def test_events_retry_and_export(self):
        user=persistence.assign('test','phase2')
        for step in ['calibration','audibility','ratings','attention','listenA']:
            data={**user,'phase':'phase2','event_id':str(uuid.uuid4()),'payload':{'step':step,'calibration_test':'volume' if step=='calibration' else None,'response':0,'ratings_skipped':step=='ratings','q':None,'audioPath':'/static/stimulis/test_plugin_edits/x__edit_01__alpha_m3d34.wav'}}
            persistence.save_event(data);persistence.save_event(data)
        output=Path(self.tmp.name)/'events.jsonl';export(model.DBFILENAME,output)
        rows=[json.loads(line) for line in output.read_text().splitlines()]
        self.assertEqual(len(rows),5)
        self.assertEqual(next(r for r in rows if r['payload']['step']=='listenA')['stimuli'][0]['alpha'],-3.34)
        self.assertTrue(any(r['section']=='calibration' for r in rows))
        self.assertTrue(any(r['answers'].get('ratings_skipped') for r in rows))
    def test_feedback_and_calibration_metadata(self):
        user=persistence.assign('feedback-test')
        payload={'step':'feedback','volume_changed':True,'volume_change_reason':'Too loud',
                 'general_feedback':'Clear instructions','record_kind':'completed_unit'}
        persistence.save_event({**user,'phase':'phase1','event_id':str(uuid.uuid4()),'payload':payload})
        output=Path(self.tmp.name)/'feedback.jsonl';export(model.DBFILENAME,output)
        row=json.loads(output.read_text())
        self.assertEqual(row['section'],'feedback')
        self.assertTrue(row['answers']['volume_changed'])
        self.assertEqual(row['answers']['volume_change_reason'],'Too loud')
        self.assertEqual(row['answers']['general_feedback'],'Clear instructions')
        paths=['/static/stimulis/calibration/pink_noise.wav','/static/stimulis/calibration/quiet_example.wav']
        self.assertEqual(len(persistence.stimuli({'calibration_test':'volume','audio_paths':paths})),2)
        stereo=persistence.stimuli({'calibration_test':'stereo','audioPath':'/static/stimulis/calibration/right.wav'})
        self.assertIn('right.wav',json.dumps(stereo))

    def test_wrong_assignment_rejected(self):
        persistence.assign('a')
        with self.assertRaises(ValueError):persistence.save_event({'prolificID':'a','userID':'512'})
    def test_existing_sessions_preserved(self):
        model.create_phase_session('legacy','phase1',{'userID':'37'})
        self.assertEqual(persistence.assign('legacy')['userID'],'37')
        persistence.migrate()
        self.assertEqual(model.get_phase_session('legacy','phase1')['trial_order']['userID'],'37')
    def test_phase_allocation_and_reuse(self):
        for pid in ['a','b','c']: persistence.assign(pid,'phase1')
        self.assertEqual(persistence.assign('c','phase2')['userID'],'1')
        persistence.set_validity('b','phase1',False)
        self.assertEqual(persistence.assign('d','phase1')['userID'],'2')
        self.assertEqual(persistence.assign('e','phase1')['userID'],'4')
        self.assertFalse(persistence.assign('b','phase1')['valid'])
        self.assertEqual(persistence.assign('b','phase1')['userID'],'2')
        with self.assertRaises(ValueError): persistence.set_validity('b','phase1',True)
        persistence.migrate()
        self.assertFalse(persistence.assign('b','phase1')['valid'])

    def test_concurrent_reuse(self):
        persistence.assign('old','phase3');persistence.set_validity('old','phase3',False)
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            rows=list(pool.map(lambda pid:persistence.assign(pid,'phase3'),[f'n{i}' for i in range(8)]))
        self.assertEqual({int(r['userID']) for r in rows},set(range(1,9)))

    def test_migrate_historical_phase_ids(self):
        model.create_phase_session('legacy','phase1',{'userID':'43'})
        model.create_phase_session('legacy','phase3',{'userID':'43'})
        with model.get_connection() as conn:
            conn.execute('DROP TABLE phase_assignments')
        persistence.migrate()
        self.assertEqual(persistence.assign('legacy','phase1')['userID'],'43')
        self.assertEqual(persistence.assign('legacy','phase3')['userID'],'43')
        self.assertEqual(persistence.assign('legacy','phase2')['userID'],'1')

    def test_migrate_legacy_missing_user_id(self):
        model.create_phase_session('old-dict','phase1',{'test':[]})
        model.create_phase_session('old-list','phase2',[])
        model.create_phase_session('recover','phase3',{'test':[]})
        with model.get_connection() as conn:
            conn.execute("UPDATE participants SET user_id=27 WHERE prolific_id='recover'")
            conn.execute('DROP TABLE phase_assignments')
        persistence.migrate()
        self.assertEqual(persistence.assign('new','phase1')['userID'],'1')
        self.assertEqual(persistence.assign('recover','phase3')['userID'],'27')
        with self.assertRaisesRegex(ValueError,'no recoverable USER ID'):
            persistence.assign('old-list','phase2')
        self.assertEqual(model.get_phase_session('old-dict','phase1')['trial_order'],{'test':[]})
        persistence.migrate()

    def test_alpha_formats(self):
        for token,value in [('p4d94',4.94),('m3d34',-3.34),('p2p104',2.104)]:
            self.assertEqual(persistence.describe_sound('x__alpha_'+token+'.wav')['alpha'],value)

if __name__=='__main__':unittest.main()
