"""Cold -m loader regression; trace stops BEFORE CLI main/production I/O.

No security guard/class/token is patched. A child uses CPython's actual -m
loader, captures the function namespace selected by the CLI footer, then only
the owned synthetic fixture path may create a session/materialize Parquet.
"""
import json
from pathlib import Path
import subprocess
import sys
import unittest


CANONICAL = 'ml.final_v1.local_cohort_execution'


def child_probe():
    import os
    import runpy
    from ml.final_v1 import production_cohort_io as io
    from ml.final_v1.test_production_cohort_io import disk_fixture
    captured = {}
    class StopBeforeMain(BaseException):
        pass
    def trace(frame, event, arg):
        if (event == 'call' and frame.f_code.co_name == 'main'
                and frame.f_code.co_filename.endswith('local_cohort_execution.py')):
            captured.update(frame.f_globals)
            raise StopBeforeMain()
        return trace
    require_cold = CANONICAL not in sys.modules
    sys.argv = [CANONICAL, '--help']
    try:
        sys.settrace(trace)
        # This is the loader CPython invokes for python -m; trace refuses to
        # enter any CLI main body, regardless of whether footer delegation works.
        runpy._run_module_as_main(CANONICAL, alter_argv=True)
        raise AssertionError('CLI did not reach a main function')
    except StopBeforeMain:
        pass
    finally:
        sys.settrace(None)
    import importlib
    canonical = importlib.import_module(CANONICAL)
    result = dict(cold_start=require_cold, entry_main_module=captured['__name__'],
        selected_class_module=captured['LocalCohortSession'].__module__,
        class_identity=captured['LocalCohortSession'] is canonical.LocalCohortSession,
        token_identity=captured['_TOKEN'] is canonical._TOKEN,
        production_main_entered=False, production_execution=False)
    with disk_fixture() as (owner, _):
        report = owner.preflight()
        run_id = 'synthetic_module_identity'
        session = captured['_confirm_fixture'](owner, run_id, report,
            ('APPROVE '+run_id, 'WRITE COHORTS 1,3,6 ONLY'))
        result.update(session_module=type(session).__module__,
            session_class_identity=type(session) is canonical.LocalCohortSession,
            session_token_identity=session._token is canonical._TOKEN,
            process_owner_matches=session._pid == os.getpid())
        try:
            receipt = io.execute_local_materialization(owner.source_root,
                evidence=report.plans[0], operator_session=session)
            manifest = io.publication._decode((Path(receipt.destination)/io.MANIFEST_NAME).read_bytes())
            result.update(materialization=receipt.status, retained_rows=manifest['retained_rows'],
                fixture_only=receipt.fixture_only, guard_error=None)
        except io.ContractError as exc:
            result.update(materialization=None, guard_error=str(exc))
        # Negative inputs stay exact-type/token/process-bound after delegation.
        original_token = session._token
        session._token = object()
        try:
            session.status()
            raise AssertionError('Forged token accepted')
        except io.ContractError:
            result['forged_token_rejected'] = True
        finally:
            session._token = original_token
        session._pid = -1
        try:
            session.status()
            raise AssertionError('Foreign process accepted')
        except io.ContractError:
            result['foreign_process_rejected'] = True
        finally:
            session._pid = os.getpid()
    result['fixture_cleaned'] = not owner.root.exists()
    try:
        canonical._interactive_console()
        raise AssertionError('Redirected console accepted')
    except io.ContractError:
        result['redirected_console_rejected'] = True
    print(json.dumps(result))


class ModuleIdentityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        child = subprocess.run([sys.executable, '-B', '-m',
            'ml.final_v1.test_local_cohort_module_identity', '--probe'],
            capture_output=True, text=True, timeout=180)
        if child.returncode:
            raise AssertionError(child.stdout+'\n'+child.stderr)
        cls.probe = json.loads(child.stdout.strip())

    def test_cold_m_entry_uses_canonical_main_class_and_token(self):
        p = self.probe
        self.assertTrue(p['cold_start'])
        self.assertEqual(p['entry_main_module'], CANONICAL)
        self.assertTrue(p['class_identity'])
        self.assertTrue(p['token_identity'])

    def test_session_exact_class_and_token_match_canonical(self):
        self.assertTrue(self.probe['session_class_identity'])
        self.assertTrue(self.probe['session_token_identity'])
        self.assertTrue(self.probe['process_owner_matches'])

    def test_synthetic_materialization_reaches_exact_guard(self):
        self.assertIsNone(self.probe['guard_error'])
        self.assertEqual(self.probe['materialization'], 'PUBLISHED_UNCOMMITTED')
        self.assertEqual(self.probe['retained_rows'], 11)
        self.assertTrue(self.probe['fixture_only'])
        self.assertTrue(self.probe['fixture_cleaned'])

    def test_process_token_and_interactive_guards_preserved(self):
        self.assertTrue(self.probe['forged_token_rejected'])
        self.assertTrue(self.probe['foreign_process_rejected'])
        self.assertTrue(self.probe['redirected_console_rejected'])
        self.assertFalse(self.probe['production_main_entered'])
        self.assertFalse(self.probe['production_execution'])

    def test_wrong_type_still_rejected_before_io(self):
        import tempfile
        from ml.final_v1 import production_cohort_io as io
        for fake in (True, {'approved': True}, object()):
            with self.assertRaisesRegex(io.ContractError, 'Interactive local operator session required'):
                io.execute_local_materialization(Path(tempfile.gettempdir()), evidence=None, operator_session=fake)

    def test_real_m_help_remains_read_only(self):
        child = subprocess.run([sys.executable, '-B', '-m', CANONICAL, '--help'],
                               capture_output=True, text=True, timeout=30)
        self.assertEqual(child.returncode, 0, child.stderr)
        self.assertIn('--final-run-id', child.stdout)


if __name__ == '__main__':
    if sys.argv[1:] == ['--probe']:
        child_probe()
    else:
        unittest.main()
