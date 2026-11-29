import copy
import json
import tempfile
import unittest
import uuid
import wave
from pathlib import Path
from unittest.mock import patch

import model
import persistence
import study_control as control
from init_db import initialize_db


class ControlTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)
        self.old_db=model.DBFILENAME
        model.DBFILENAME=self.root/'test.sqlite'
        initialize_db(model.DBFILENAME);persistence.migrate();control.migrate()
        self.root_patch=patch.object(control,'ROOT',self.root);self.root_patch.start()
        self.clock=1000.0
        self.time_patch=patch.object(control.time,'time',lambda:self.clock);self.time_patch.start()
        self.path='/static/stimulis/test.wav'
        for path in [self.path,*control.CALIBRATION_AUDIO,'/static/stimulis/calibration/left.wav']:
            f=self.root/path.lstrip('/');f.parent.mkdir(parents=True,exist_ok=True)
            with wave.open(str(f),'wb') as w:
                w.setnchannels(1);w.setsampwidth(2);w.setframerate(100);w.writeframes(b'\0\0'*500)
        manifests={}
        self.plans={}
        for phase in ('phase1','phase2','phase3'):
            def stimulus(index):
                result={'trialIndex':index,'soundId':str(index),'alpha':2.5}
                if phase=='phase1':result['audioPath']=self.path
                else:result.update(soundA={'audioPath':self.path},soundB={'audioPath':self.path})
                return result
            manifests[phase]=[stimulus(0)]
            self.plans[phase]={'phase':phase,'userID':'1','test':[stimulus(i) for i in range(10)]}
            keys=['audibilite_son','integrite','plausibilite'] if phase=='phase1' else ['Emotion_A','Emotion_B'] if phase=='phase2' else ['ground_type','shoe_type','walker_identity','environment']
            f=self.root/f'static/js/questions_{phase}.json';f.parent.mkdir(parents=True,exist_ok=True)
            f.write_text(json.dumps([{'key':key} for key in keys]))
        f=self.root/'static/stimulis/training/manifest.json';f.parent.mkdir(parents=True,exist_ok=True);f.write_text(json.dumps(manifests))
        asset_dir=self.root/'private_assets/attention';asset_dir.mkdir(parents=True)
        clips=[]
        for digit in range(10):
            name=f'{digit:032x}.wav'
            import shutil
            shutil.copy2(self.root/self.path.lstrip('/'),asset_dir/name)
            clips.append({'digit':digit,'file':name})
        (asset_dir/'manifest.json').write_text(json.dumps({'clips':clips}))
        self.user=persistence.assign('test','phase1')
        self.token=control.register('test','phase1',self.plans['phase1'])
        with model.get_connection() as conn:
            self.units=json.loads(conn.execute('SELECT units FROM study_controls').fetchone()[0])
    def tearDown(self):
        self.time_patch.stop();self.root_patch.stop();model.DBFILENAME=self.old_db;self.tmp.cleanup()
    def begin(self,unit,phase='phase1',token=None):
        return control.begin({'prolificID':'test','phase':phase,'trial_key':unit['key'],'session_token':token or self.token})
    def request(self,unit,grant,phase='phase1',token=None):
        payload={**unit.get('stimulus',{}),'userID':'1'}
        if unit['section'] in ('training','test','consistency'):
            if phase=='phase1':payload.update(audibilite_son=2,heard_sound=True)
            else:payload.update(heard_sound_A=True,heard_sound_B=True)
            payload['ratings_skipped']=False
            payload.update({q['key']:50 for q in unit['questions'] if q['key']!='audibilite_son'})
        elif unit['key']=='calibration|volume':payload.update(answer='comfortable',acceptable_volume=True)
        elif unit['key']=='calibration|stereo':payload.update(answer='left',correct=True)
        elif unit['section']=='attention':
            expected=unit['check']['expected_digit']
            payload.update(response=unit['choices'].index(expected),selected_number=expected)
        else:payload.update(volume_changed=False,general_feedback='')
        return {'prolificID':'test','phase':phase,'trial_key':unit['key'],'section':unit['section'],
                'trial_index':unit.get('index'),'training':unit['section']=='training','payload':payload,
                'session_token':token or self.token,'trial_ticket':grant['ticket'],'submission_id':str(uuid.uuid4())}
    def accept(self,unit):
        grant=self.begin(unit);self.clock+=unit['minimum']+.01
        request=self.request(unit,grant);control.submit(request)
        return request
    def valid(self):
        with model.get_connection() as conn:return bool(conn.execute('SELECT valid FROM phase_assignments WHERE prolific_id="test" AND phase="phase1"').fetchone()[0])
    def test_timing_and_idempotency(self):
        unit=self.units[0];grant=self.begin(unit);request=self.request(unit,grant)
        with self.assertRaises(control.ControlError) as err:control.submit(request)
        self.assertEqual(err.exception.code,'too_early')
        self.assertTrue(self.valid())
        self.clock+=unit['minimum']
        self.assertTrue(control.submit(request)['inserted'])
        self.assertFalse(control.submit(request)['inserted'])
        with model.get_connection() as conn:
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM trial_data').fetchone()[0],1)
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM research_events').fetchone()[0],1)
    def test_registration_and_begin_cannot_reset_or_parallelize(self):
        grant=self.begin(self.units[0]);self.clock+=2
        self.assertEqual(self.begin(self.units[0]),grant)
        self.assertEqual(control.register('test','phase1',self.plans['phase1']),self.token)
        with self.assertRaises(control.ControlError):self.begin(self.units[1])
        self.assertTrue(self.valid())
    def test_missing_permission_cannot_skip(self):
        bad=self.request(self.units[-1],{'ticket':'fake'})
        for i in range(3):
            bad['submission_id']=str(uuid.uuid4())
            with self.assertRaises(control.ControlError):control.submit(bad)
        self.assertFalse(self.valid())
        self.assertEqual(persistence.assign('replacement','phase1')['userID'],'1')
        with model.get_connection() as conn:
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM trial_data').fetchone()[0],0)
            self.assertIn('automatic:protocol',conn.execute('SELECT invalid_reason FROM phase_assignments WHERE prolific_id="test"').fetchone()[0])
    def test_unauthenticated_cannot_invalidate(self):
        bad=self.request(self.units[0],{'ticket':'fake'});bad['session_token']='fake'
        for i in range(5):
            bad['submission_id']=str(uuid.uuid4())
            with self.assertRaises(control.ControlError):control.submit(bad)
        self.assertTrue(self.valid())
    def test_duplicate_rejection_counts_once(self):
        bad=self.request(self.units[-1],{'ticket':'fake'})
        for i in range(5):
            with self.assertRaises(control.ControlError):control.submit(bad)
        self.assertTrue(self.valid())
        with model.get_connection() as conn:self.assertEqual(conn.execute('SELECT COUNT(*) FROM integrity_flags').fetchone()[0],1)
    def test_small_clock_discrepancies_do_not_invalidate(self):
        unit=self.units[0];grant=self.begin(unit);self.clock+=unit['minimum']-.2
        for i in range(4):
            with self.assertRaises(control.ControlError):control.submit(self.request(unit,grant))
        self.assertTrue(self.valid())
    def test_wrong_sound_and_rating_rejected(self):
        self.accept(self.units[0]);self.accept(self.units[1]);unit=self.units[2]
        grant=self.begin(unit);self.clock+=5
        bad=self.request(unit,grant);bad['payload']['audioPath']='/wrong.wav'
        with self.assertRaises(control.ControlError) as err:control.submit(bad)
        self.assertEqual(err.exception.code,'stimulus_mismatch')
        bad=self.request(unit,grant);bad['payload']['integrite']=101
        with self.assertRaises(control.ControlError) as err:control.submit(bad)
        self.assertEqual(err.exception.code,'invalid_response')
        self.assertTrue(control.submit(self.request(unit,grant))['inserted'])
    def test_full_flow_server_scored_attention(self):
        fails=0
        for unit in self.units:
            grant=self.begin(unit);self.clock+=unit['minimum']+.01
            request=self.request(unit,grant)
            if unit['section']=='attention' and fails<3:
                wrong=(unit['choices'].index(unit['check']['expected_digit'])+1)%3
                request['payload'].update(response=wrong,selected_number=unit['choices'][wrong],correct=True)
                fails+=1
            self.assertTrue(control.submit(request)['inserted'])
        self.assertFalse(self.valid())
        with model.get_connection() as conn:
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM trial_data').fetchone()[0],len(self.units))
            data=json.loads(conn.execute("SELECT payload FROM trial_data WHERE trial_key='attention|0'").fetchone()[0])
            self.assertFalse(data['correct'])
    def test_consistency_repeat_is_stable_and_separate(self):
        repeat = {'key': control.CONSISTENCY_KEY}
        with self.assertRaises(control.ControlError):
            self.begin(repeat)
        original = next(unit for unit in self.units if unit['section'] == 'test')
        for unit in self.units[:-1]:
            grant = self.begin(unit)
            self.clock += unit['minimum'] + .01
            request = self.request(unit, grant)
            if unit['section'] == 'test' and unit != original:
                request['payload']['audibilite_son'] = 1
            control.submit(request)
        grant = self.begin(repeat)
        self.assertEqual(grant, self.begin(repeat))
        self.assertEqual(grant['stimulus']['repeatOfTrialKey'], original['key'])
        self.assertEqual(grant['stimulus']['audioPath'], original['stimulus']['audioPath'])
        with self.assertRaises(control.ControlError):
            self.begin(self.units[-1])
        repeat.update(index=original['index'], section='consistency', stimulus=grant['stimulus'],
                      questions=original['questions'])
        self.clock += grant['minimum_seconds'] + .01
        control.submit(self.request(repeat, grant))
        self.assertTrue(self.begin({'key': control.CONSISTENCY_KEY})['skipped'])
        self.accept(self.units[-1])
        with model.get_connection() as conn:
            rows = conn.execute("SELECT section, trial_key, payload FROM trial_data WHERE trial_index=?",
                                (original['index'],)).fetchall()
        self.assertEqual(sum(row['section'] == 'test' for row in rows), 1)
        saved_repeat = next(row for row in rows if row['section'] == 'consistency')
        self.assertEqual(json.loads(saved_repeat['payload'])['repeatOfTrialKey'], original['key'])

    def test_consistency_repeat_skips_when_no_trial_qualifies(self):
        for unit in self.units[:-1]:
            grant = self.begin(unit)
            self.clock += unit['minimum'] + .01
            request = self.request(unit, grant)
            if unit['section'] == 'test':
                request['payload']['audibilite_son'] = 1
            control.submit(request)
        self.assertTrue(self.begin({'key': control.CONSISTENCY_KEY})['skipped'])
        self.accept(self.units[-1])

    def test_paired_minimum_and_nulls(self):
        for phase in ('phase2','phase3'):
            persistence.assign('test',phase)
            token=control.register('test',phase,self.plans[phase])
            with model.get_connection() as conn:units=json.loads(conn.execute('SELECT units FROM study_controls WHERE phase=?',(phase,)).fetchone()[0])
            for unit in units[:3]:
                grant=self.begin(unit,phase,token)
                if unit['section']=='training':
                    self.assertEqual(unit['minimum'],10)
                    self.clock+=5
                    with self.assertRaises(control.ControlError):control.submit(self.request(unit,grant,phase,token))
                    self.clock+=5
                else:self.clock+=unit['minimum']
                req=self.request(unit,grant,phase,token)
                if unit['section']=='training':
                    req['payload'].update(heard_sound_A=False,ratings_skipped=True)
                    for q in unit['questions']:req['payload'][q['key']]=None
                self.assertTrue(control.submit(req)['inserted'])
    def test_phase3_footstep_and_background_gates(self):
        old_unit = next(u for u in control.make_units(self.plans['phase3']) if u['section'] == 'training')
        new_unit = {**old_unit, 'questions': [q for q in old_unit['questions'] if q['key'] != 'shoe_type']}
        for unit in (old_unit, new_unit):
            for footstep_b, background_b in ((1, None), (0, None), (2, False), (2, True)):
                with self.subTest(question_count=len(unit['questions']), footstep_b=footstep_b,
                                  background_b=background_b):
                    skip = footstep_b != 2
                    data = self.request(unit, {'ticket': 'test'}, 'phase3')
                    payload = data['payload']
                    payload.update(
                        questionnaire_version='2026-11-11',
                        audibilite_son_A=2, audibilite_son_B=footstep_b,
                        heard_sound_A=True, heard_sound_B=footstep_b != 0,
                        heard_background_A=None if skip else True, heard_background_B=background_b,
                        ratings_skipped=skip, ground_type=None if skip else 25,
                        walker_identity=None if skip else 70,
                        environment=80 if background_b else None,
                    )
                    payload.pop('shoe_type', None)
                    self.assertEqual(control.validate_payload(data, unit, 'phase3')['environment'],
                                     80 if background_b else None)
                    payload['environment'] = None if background_b else 80
                    with self.assertRaises(control.ControlError):
                        control.validate_payload(data, unit, 'phase3')

    def test_resume_grandfathers_only_already_saved_units(self):
        model.save_trial({'prolificID':'test','phase':'phase1','trial_key':self.units[0]['key'],'section':'calibration','payload':{}})
        self.assertTrue(self.begin(self.units[1])['ticket'])
        with self.assertRaises(control.ControlError):self.begin(self.units[-1])

    def test_parallel_duplicate_submit(self):
        import concurrent.futures
        unit=self.units[0];grant=self.begin(unit);self.clock+=unit['minimum']+.01
        request=self.request(unit,grant)
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            answers=list(pool.map(lambda _:control.submit(request),range(4)))
        self.assertEqual(sum(answer['inserted'] for answer in answers),1)
        self.assertTrue(self.valid())

    def test_flask_bot_rejection_and_normal_requests(self):
        # Import without touching the project's actual database.
        with patch('init_db.initialize_db'):
            import flask_app
        app=flask_app.app
        client=app.test_client()
        with patch.object(flask_app,'load_assigned_plan',lambda phase,user:self.plans[phase]):
            registration=client.post('/api/participant',json={'prolificID':'test','phase':'phase1'})
            self.assertEqual(registration.status_code,200)
            token=registration.json['session_token'];self.assertEqual(token,self.token)
            forged=self.request(self.units[-1],{'ticket':'fake'});forged.pop('session_token')
            self.assertEqual(client.post('/api/save-trial',json=forged).status_code,403)
            self.assertTrue(self.valid())
            headers={'X-Study-Token':token}
            plan=copy.deepcopy(self.plans['phase1']);plan['test'][0]['audioPath']='/forged.wav'
            self.assertEqual(client.post('/api/session',headers=headers,json={'prolificID':'test','phase':'phase1','trial_order':plan}).status_code,409)
            self.assertEqual(client.post('/api/session',headers=headers,json={'prolificID':'test','phase':'phase1','trial_order':self.plans['phase1']}).status_code,200)
            grant=client.post('/api/trial/begin',json={'prolificID':'test','phase':'phase1','trial_key':self.units[0]['key'],'session_token':token})
            self.assertEqual(grant.status_code,200)
            req=self.request(self.units[0],grant.json)
            response=client.post('/api/save-trial',json=req)
            self.assertEqual(response.status_code,425)
            self.clock+=self.units[0]['minimum']+.01
            self.assertEqual(client.post('/api/save-trial',json=req).status_code,200)
            self.assertFalse(client.post('/api/save-trial',json=req).json['inserted'])
            event={'prolificID':'test','phase':'phase1','userID':'1','event_id':str(uuid.uuid4()),'session_token':token,
                   'payload':{'step':'ratings','record_kind':'completed_unit','server_verified':True}}
            self.assertEqual(client.post('/api/event',json=event).status_code,200)
            with model.get_connection() as conn:
                payload=json.loads(conn.execute('SELECT payload FROM research_events WHERE event_id=?',(event['event_id'],)).fetchone()[0])
                self.assertEqual(payload['record_kind'],'client_screen');self.assertFalse(payload['server_verified'])
            self.assertEqual(len(client.get('/api/session?prolificID=test&phase=phase1',headers=headers).json['completed']),1)
            self.assertEqual(client.get('/api/session?prolificID=test&phase=phase1').status_code,403)

    def test_audio_answers_private_and_server_scored(self):
        for unit in self.units:
            grant=self.begin(unit)
            if unit['section']=='attention':
                public=grant['attention']
                self.assertEqual(set(public),{'kind','audio_url','choices'})
                self.assertEqual(len(set(public['choices'])),3)
                self.assertNotIn(unit['audio_file'],json.dumps(public))
                nonce=public['audio_url'].split('/')[-1][:-4]
                self.assertEqual(control.find_attention_audio(nonce).name,unit['audio_file'])
                self.clock+=unit['minimum']+.01
                req=self.request(unit,grant)
                req['payload']['correct']=False
                self.assertTrue(control.submit(req)['inserted'])
                with model.get_connection() as conn:
                    payload=json.loads(conn.execute('SELECT payload FROM trial_data WHERE trial_key=?',(unit['key'],)).fetchone()[0])
                self.assertTrue(payload['correct'])
                self.assertEqual(payload['selected_number'],payload['expected_digit'])
                break
            self.clock+=unit['minimum']+.01;control.submit(self.request(unit,grant))

    def test_preview_and_audio_routes_do_not_expose_mapping(self):
        with patch('init_db.initialize_db'):
            import flask_app
        client=flask_app.app.test_client()
        response=client.post('/api/attention/preview')
        self.assertEqual(response.status_code,200)
        self.assertEqual(set(response.json),{'kind','audio_url','choices'})
        wav=client.get(response.json['audio_url'])
        self.assertEqual(wav.status_code,200)
        self.assertEqual(wav.mimetype,'audio/wav')
        self.assertEqual(wav.headers['Cache-Control'],'no-store')
        self.assertTrue(wav.data.startswith(b'RIFF'))
        self.assertEqual(client.get('/api/attention/audio/unknown.wav').status_code,404)
        self.assertEqual(client.get('/static/private_assets/attention/manifest.json').status_code,404)
        with model.get_connection() as conn:
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM participants').fetchone()[0],1)
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM trial_data').fetchone()[0],0)

    def test_upgrade_unfinished_text_check(self):
        unit=next(u for u in self.units if u['section']=='attention')
        old={'key':unit['key'],'section':'attention','minimum':0,'check':{'id':unit['check']['id'],'after':unit['check']['after'],'expected':0}}
        units=[old if u['key']==old['key'] else u for u in self.units]
        with model.get_connection() as conn:
            conn.execute('UPDATE study_controls SET units=?',(json.dumps(units),))
            conn.execute('INSERT INTO trial_permissions(prolific_id,phase,trial_key,ticket,issued_at) VALUES (?,?,?,?,?)',('test','phase1',old['key'],'old-ticket',self.clock))
        control.migrate();control.migrate()
        with model.get_connection() as conn:
            units=json.loads(conn.execute('SELECT units FROM study_controls').fetchone()[0])
            new=next(u for u in units if u['key']==old['key'])
            self.assertEqual(new['attention_kind'],'spoken_digit_v1')
            self.assertNotIn('expected',new['check'])
            self.assertGreater(new['minimum'],0)
            self.assertIsNone(conn.execute('SELECT * FROM trial_permissions WHERE trial_key=?',(old['key'],)).fetchone())

    def test_client_timing_is_retained_but_separate_from_server_timer(self):
        from export_results import export
        unit=self.units[0];grant=self.begin(unit);self.clock+=unit['minimum']+.01
        req=self.request(unit,grant)
        req['payload'].update(screen_duration_ms=1234,timing_complete=True,
            timing={'client_reported':True,'screen_id':'timing-screen-1',
                    'questions':{'integrite':{'first_change_ms':100,'last_change_ms':500}},
                    'interactions':[{'type':'click','at_ms':1234,'button_label':'Submit'}]})
        self.assertTrue(control.submit(req)['inserted'])
        with model.get_connection() as conn:
            payload=json.loads(conn.execute('SELECT payload FROM trial_data').fetchone()[0])
        self.assertEqual(payload['screen_duration_ms'],1234)
        self.assertTrue(payload['timing']['client_reported'])
        self.assertGreaterEqual(payload['server_elapsed_seconds'],unit['minimum'])
        output=self.root/'timing.jsonl';export(model.DBFILENAME,output)
        record=json.loads(output.read_text())
        self.assertEqual(record['answers']['screen_duration_ms'],1234)
        self.assertEqual(record['payload']['timing']['questions']['integrite']['last_change_ms'],500)

if __name__=='__main__':unittest.main()
