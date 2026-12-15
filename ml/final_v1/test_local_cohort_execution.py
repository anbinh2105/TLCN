"""Synthetic local-console simulation only; real production minting stays TTY-only."""
from contextlib import contextmanager, closing
from dataclasses import replace
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import unittest
from unittest.mock import patch

from ml.final_v1 import local_cohort_execution as local
from ml.final_v1 import production_cohort_io as io
from ml.final_v1.policy import ContractError, canonical_json
from ml.final_v1.test_production_cohort_io import disk_fixture


RUN='synthetic_local_operator'
ANSWERS=('APPROVE '+RUN,'WRITE COHORTS 1,3,6 ONLY')


@contextmanager
def approved():
    with disk_fixture() as (w,f):
        report=w.preflight()
        session=local._confirm_fixture(w,RUN,report,ANSWERS)
        yield w,report,session


def destinations(h):
    base=f'ml/models/final_runs/{RUN}/cohorts/horizon_{h}h'
    return base+'/content.parquet',base


class LocalApprovalTests(unittest.TestCase):
    def test_all_three_horizons_real_guarded_io_and_consumption(self):
        with approved() as (w,report,s):
            before={p:(w.source_root/p).read_bytes() for p in w.roster}
            for e in report.plans:
                receipt=io.execute_local_materialization(w.source_root,evidence=e,operator_session=s)
                self.assertEqual(receipt.status,'PUBLISHED_UNCOMMITTED')
                self.assertTrue(receipt.fixture_only)
                path=Path(receipt.destination)
                body=io.publication._decode((path/io.MANIFEST_NAME).read_bytes())
                self.assertEqual(body['horizon'],e.authorized_plan.plan.contract.horizon)
                self.assertEqual(body['retained_rows'],e.authorized_plan.plan.retained_count)
                self.assertEqual(body['boundary'],'PASS_ON_READBACK')
                self.assertFalse(body['approved_for_final_training'])
            self.assertEqual({r['state'] for r in s.status().values()},{'CONSUMED'})
            self.assertEqual(before,{p:(w.source_root/p).read_bytes() for p in w.roster})
            self.assertEqual(len(s.status()),6)

    def test_exact_scope_audit_and_confirmation_evidence(self):
        with approved() as (_,report,s):
            with closing(sqlite3.connect(s._path)) as db:
                meta=json.loads(db.execute('SELECT body FROM metadata').fetchone()[0])
                self.assertEqual(meta['confirmations'],list(ANSWERS))
                self.assertEqual(meta['evidence_kind'],'SYNTHETIC_OPERATOR_SIMULATION')
                self.assertEqual(meta['scope']['operations'],list(local.OPERATIONS))
                self.assertEqual(meta['scope']['historical'],dict(local.HISTORICAL_ITEMS))
                self.assertEqual(len(meta['scope']['plans']),3)
                self.assertEqual(meta['scope']['implementation'],local.implementation())
                self.assertEqual(db.execute('SELECT count(*) FROM events').fetchone()[0],6)

    def test_missing_confirmation_creates_no_ledger(self):
        with disk_fixture() as (w,_):
            for replies in ((),('yes',),('APPROVE '+RUN,),('APPROVE '+RUN,'yes')):
                with self.subTest(replies=replies),self.assertRaises(ContractError):
                    local._confirm_fixture(w,RUN,w.preflight(),replies)
            self.assertFalse((w.source_root/'ml/models').exists())

    def test_wrong_run_confirmation(self):
        with disk_fixture() as (w,_):
            with self.assertRaisesRegex(ContractError,'exact Final run ID'):
                local._confirm_fixture(w,RUN,w.preflight(),('APPROVE different_run',ANSWERS[1]))

    def test_duplicate_approval_no_reset(self):
        with approved() as (w,report,s):
            before=s._path.read_bytes()
            with self.assertRaisesRegex(ContractError,'Approval already exists'):
                local._confirm_fixture(w,RUN,report,ANSWERS)
            self.assertEqual(before,s._path.read_bytes())

    def test_bool_dict_and_constructor_cannot_approve(self):
        with self.assertRaises(ContractError): local.LocalCohortSession(approval=True)
        with disk_fixture() as (w,_):
            e=w.preflight().plans[0]
            for fake in (True,{'approved':True},'APPROVE '+RUN):
                with self.assertRaisesRegex(ContractError,'session required'):
                    io.execute_local_materialization(w.source_root,evidence=e,operator_session=fake)

    def test_wrong_operations_and_test_access(self):
        with approved() as (w,report,s):
            e=report.plans[0];s.begin(w.source_root,e)
            for op in ('MODEL_FIT','FINAL_MODEL_FIT','FINAL_PREPROCESSING_FIT','VALIDATION_EVALUATION',
                       'FINAL_CHECKPOINT_MUTATION','TEST_READ','UNKNOWN'):
                with self.subTest(op=op),self.assertRaisesRegex(ContractError,'Only exact cohort'):
                    s.authorize(w.source_root,e,op,1,destinations(1)[1])

    def test_wrong_horizon_and_destination(self):
        with approved() as (w,report,s):
            e=report.plans[0];s.begin(w.source_root,e)
            with self.assertRaises(ContractError):s.authorize(w.source_root,e,local.OPERATIONS[0],3,destinations(3)[0])
            for path in ('../escape','ml/models/cv_runs/tabular_cv_v1','ml/data/splits/test/2025',
                         destinations(1)[0].replace(RUN,'synthetic_other'),destinations(3)[0]):
                with self.subTest(path=path),self.assertRaises(ContractError):
                    s.authorize(w.source_root,e,local.OPERATIONS[0],1,path)

    def test_fixture_cannot_reach_production_root(self):
        with approved() as (_,report,s):
            with self.assertRaisesRegex(ContractError,'project root'):
                s.begin(Path('D:/TLCN'),report.plans[0])
        with self.assertRaises(ContractError):
            local._scope(Path('D:/TLCN'),RUN,object(),fixture_owner=object())

    def test_wrong_plan_before_values(self):
        with approved() as (w,report,s):
            e=report.plans[0]
            p=replace(e.authorized_plan.plan,plan_sha256='0'*64)
            changed=replace(e,authorized_plan=replace(e.authorized_plan,plan=p))
            with patch.object(io,'_read_original_train',side_effect=AssertionError('Values reached')):
                with self.assertRaises(ContractError):
                    io.execute_local_materialization(w.source_root,evidence=changed,operator_session=s)

    def test_wrong_source_metadata(self):
        with approved() as (w,report,s):
            e=report.plans[0]
            changed=replace(e,manifest_sha256='0'*64,file_evidence=())
            with self.assertRaises(ContractError):s.begin(w.source_root,changed)

    def test_tampered_scope_rejected(self):
        with approved() as (w,report,s):
            scope=json.loads(s._scope_raw);scope['historical']['frozen_selection_sha256']='0'*64
            s._scope_raw=canonical_json(scope).encode()
            with self.assertRaises(ContractError):s.begin(w.source_root,report.plans[0])

    def test_rehashed_code_binding_tamper_rejected(self):
        with approved() as (w,report,s):
            scope=json.loads(s._scope_raw);scope['implementation']['sha256']='0'*64
            s._scope_raw=canonical_json(scope).encode()
            with self.assertRaisesRegex(ContractError,'implementation'):
                s.begin(w.source_root,report.plans[0])

    def test_missing_ledger_not_recreated(self):
        with approved() as (w,report,s):
            s._path.unlink()
            with self.assertRaises(ContractError):s.begin(w.source_root,report.plans[0])
            self.assertFalse(s._path.exists())

    def test_corrupt_ledger_fail_closed(self):
        with approved() as (_,_,s):
            s._path.write_bytes(b'not a sqlite database')
            with self.assertRaises((ContractError,sqlite3.Error)):s.status()

    def test_event_tamper_fail_closed(self):
        with approved() as (_,_,s):
            with closing(sqlite3.connect(s._path)) as db:
                db.execute("UPDATE events SET sha=? WHERE seq=1",('0'*64,));db.commit()
            with self.assertRaisesRegex(ContractError,'event chain'):s.status()

    def test_duplicate_activation_rejected(self):
        with approved() as (w,report,s):
            e=report.plans[0];s.begin(w.source_root,e)
            with self.assertRaisesRegex(ContractError,'Replay/duplicate'):s.begin(w.source_root,e)

    def test_consumed_approval_cannot_replay(self):
        with approved() as (w,report,s):
            e=report.plans[0]
            receipt=io.execute_local_materialization(w.source_root,evidence=e,operator_session=s)
            before=(Path(receipt.destination)/io.CONTENT_NAME).read_bytes()
            with self.assertRaisesRegex(ContractError,'Replay/duplicate'):
                io.execute_local_materialization(w.source_root,evidence=e,operator_session=s)
            self.assertEqual(before,(Path(receipt.destination)/io.CONTENT_NAME).read_bytes())

    def test_restart_rejects_live_capability(self):
        with approved() as (w,report,s):
            s._pid=-1
            with self.assertRaisesRegex(ContractError,'RECOVERY_REQUIRED'):
                s.begin(w.source_root,report.plans[0])

    def test_existing_output_not_overwritten(self):
        with approved() as (w,report,s):
            path=w.source_root/destinations(1)[1]
            path.mkdir(parents=True);(path/'existing.txt').write_bytes(b'preserve')
            with self.assertRaises(io.publication.PublicationFailure):
                io.execute_local_materialization(w.source_root,evidence=report.plans[0],operator_session=s)
            self.assertEqual((path/'existing.txt').read_bytes(),b'preserve')
            self.assertEqual({r['state'] for r in s.status().values()},{'RECOVERY_REQUIRED'})

    def test_source_authentication_not_bypassed(self):
        with approved() as (w,report,s):
            e=report.plans[0];path=w.source_root/e.original_train.identity.source_files[0].path
            path.write_bytes(path.read_bytes()+b'tamper')
            with self.assertRaisesRegex(ContractError,'checksum'):
                io.execute_local_materialization(w.source_root,evidence=e,operator_session=s)
            self.assertEqual({r['state'] for r in s.status().values()},{'RECOVERY_REQUIRED'})

    def test_boundary_failure_blocks_publish(self):
        with approved() as (w,report,s):
            with patch.object(io.materializer,'_boundary',side_effect=ValueError('Boundary FAIL')):
                with self.assertRaisesRegex(ValueError,'Boundary FAIL'):
                    io.execute_local_materialization(w.source_root,evidence=report.plans[0],operator_session=s)
            self.assertFalse((w.source_root/'ml/models/final_runs').exists())
            self.assertEqual({r['state'] for r in s.status().values()},{'RECOVERY_REQUIRED'})

    def test_crash_after_publish_orphan_not_auto_success(self):
        with approved() as (w,report,s):
            original=io._publish
            def crash(*a,**kw):
                def inject(point,path):
                    if point=='after_publish_before_checkpoint':raise RuntimeError('Synthetic crash')
                return original(*a,**kw,inject=inject)
            with patch.object(io,'_publish',crash):
                with self.assertRaises(io.publication.PublicationFailure) as caught:
                    io.execute_local_materialization(w.source_root,evidence=report.plans[0],operator_session=s)
            self.assertEqual(caught.exception.state,'ORPHAN_OUTPUT')
            self.assertTrue(Path(caught.exception.destination).is_dir())
            self.assertEqual({r['state'] for r in s.status().values()},{'RECOVERY_REQUIRED'})

    def test_durable_reservation_survives_process_exit(self):
        with approved() as (_,_,s):
            script="import sqlite3,sys;d=sqlite3.connect(sys.argv[1]);assert d.execute('select count(*) from operations where state=\"RESERVED\"').fetchone()[0]==6"
            r=subprocess.run([sys.executable,'-B','-c',script,str(s._path)],capture_output=True)
            self.assertEqual(r.returncode,0,r.stderr)
            self.assertEqual({r['state'] for r in s.status().values()},{'RESERVED'})

    def test_lock_contention_rollback_no_reset(self):
        with approved() as (w,report,s):
            db=sqlite3.connect(s._path,isolation_level=None)
            try:
                db.execute('BEGIN IMMEDIATE')
                with self.assertRaises(sqlite3.OperationalError):s.begin(w.source_root,report.plans[0])
            finally:
                db.execute('ROLLBACK');db.close()
            self.assertEqual({r['state'] for r in s.status().values()},{'RESERVED'})

    def test_confirmation_text_is_explicit_and_no_default_yes(self):
        out=[];answers=iter(ANSWERS)
        local._answers(RUN,lambda:next(answers),out.append,b'{"operations":["FINAL_COHORT_MATERIALIZE","FINAL_COHORT_PUBLISH"],"horizons":[1,3,6]}')
        text=''.join(out)
        self.assertIn(RUN,text);self.assertIn('FINAL_COHORT_PUBLISH',text);self.assertIn('WRITE COHORTS 1,3,6 ONLY',text)

    def test_redirected_cli_execute_denied_before_context(self):
        with patch.object(local,'_production_context',side_effect=AssertionError('Data accessed')):
            self.assertEqual(local.main(['execute','--final-run-id','final_v1_test_local']),1)

    def test_flag_yes_not_supported(self):
        with self.assertRaises(SystemExit):local.main(['execute','--final-run-id','final_v1_test','--yes'])

    def test_direct_production_factory_requires_real_console(self):
        # Never provide real scope/data; the first check must reject the pipe.
        with patch.object(local,'_production_context',side_effect=AssertionError('Data accessed')):
            with self.assertRaisesRegex(ContractError,'Terminal'):
                local.LocalCohortSession._create(Path('D:/TLCN'),b'{}')

    def test_preflight_has_no_implicit_execute(self):
        with patch.object(local,'_production_context',side_effect=ContractError('Fixture preflight stop')), \
             patch.object(local.LocalCohortSession,'_create',side_effect=AssertionError('Approval minted')):
            self.assertEqual(local.main(['preflight','--final-run-id','final_v1_fixture']),1)


if __name__=='__main__':
    unittest.main()
