import json
from pathlib import Path
import tempfile
import unittest

from anima_trainer.core import (ProjectStore, caption_audit, resume_limit_changed,
                                 state_info, validate)


class ValidationRegressionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.store = ProjectStore(self.root / 'projects')
        self.project = self.store.create('test')
        self.project['subsets'][0]['image_dir'] = str(self.root)

    def test_warmup_must_stay_below_total_steps(self):
        self.project['settings']['training'].update(
            lr_scheduler='cosine', lr_warmup_steps=2500, max_train_steps=2000)
        self.assertTrue(validate(self.project))
        self.project['settings']['training']['lr_warmup_steps'] = 2000
        self.assertTrue(validate(self.project))
        self.project['settings']['training']['lr_warmup_steps'] = 1999
        self.assertEqual(validate(self.project), [])

    def test_caption_fallback_stays_inside_dataset_folder(self):
        folder = self.root / 'aa_bb_cc_dd_ee'
        folder.mkdir()
        (folder / 'plain.png').write_bytes(b'x')
        (self.root / 'aa.txt').write_text('outside caption', encoding='utf-8')
        result = caption_audit(folder)
        self.assertEqual(result['matched'], [])
        self.assertEqual(len(result['missing']), 1)

    def test_state_info_reports_malformed_snapshot_instead_of_crashing(self):
        run = self.root / 'run'
        folder = run / 'models' / 'x-state'
        folder.mkdir(parents=True)
        (folder / 'train_state.json').write_text('{"step": 10}', encoding='utf-8')
        snapshot = {'schema_version': 1, 'kind': 'AnimaLoRATrainer',
                    'settings': {'training': {'output_name': 5}}, 'subsets': []}
        (run / 'project_snapshot.json').write_text(json.dumps(snapshot), encoding='utf-8')
        info = state_info(folder)
        self.assertTrue(info['errors'])
        self.assertIsNone(info['snapshot'])

    def test_disabled_samples_do_not_block_validation(self):
        self.project['settings']['samples'].update(enabled=False, width=15, cfg=-1.0)
        self.assertEqual(validate(self.project), [])
        self.project['settings']['samples']['enabled'] = True
        self.assertTrue(validate(self.project))

    def test_caption_extension_must_be_a_single_suffix(self):
        for bad in ('.', '..txt', '.t*t', '.txt.bak'):
            self.project['settings']['dataset']['caption_extension'] = bad
            self.assertTrue(validate(self.project), bad)
        self.project['settings']['dataset']['caption_extension'] = '.caption'
        self.assertEqual(validate(self.project), [])

    def test_blocks_to_swap_has_a_static_upper_bound(self):
        self.project['settings']['memory']['blocks_to_swap'] = 27
        self.assertTrue(validate(self.project))
        self.project['settings']['memory']['blocks_to_swap'] = 26
        self.assertEqual(validate(self.project), [])

    def test_resume_limit_fallbacks_match_current_defaults(self):
        snapshot = {'settings': {'training': {}}}
        info = {'snapshot': snapshot}
        # Project is at the current defaults (2000 steps / 15 epochs), and the
        # snapshot lacks both keys, so nothing has changed.
        self.assertFalse(resume_limit_changed(self.project, info))
        self.project['settings']['training']['max_train_steps'] = 3000
        self.assertTrue(resume_limit_changed(self.project, info))


    def test_skip_blocks_default_and_bounds(self):
        self.assertEqual(self.project['settings']['memory']['gradient_checkpointing_skip_blocks'], 2)
        self.project['settings']['memory']['gradient_checkpointing_skip_blocks'] = 28
        self.assertEqual(validate(self.project), [])
        self.project['settings']['memory']['gradient_checkpointing_skip_blocks'] = 29
        self.assertTrue(any('skip' in e for e in validate(self.project)))

    def test_skip_blocks_reach_training_config(self):
        from anima_trainer.core import training_config
        self.project['settings']['memory']['gradient_checkpointing_skip_blocks'] = 7
        config = training_config(self.project, self.root / 'run')
        self.assertEqual(config['gradient_checkpointing_skip_blocks'], 7)

    def test_list_tolerant_skips_broken_project_and_reports_it(self):
        self.store.create('good-project')
        bad = self.store.create('bad-project')
        path = self.store.directory(bad) / 'project.json'
        data = json.loads(path.read_text(encoding='utf-8'))
        data['settings']['training']['kohaku_clean_end_share'] = ''
        path.write_text(json.dumps(data), encoding='utf-8')
        with self.assertRaises(ValueError):
            self.store.list()
        projects, problems = self.store.list_tolerant()
        names = [p['name'] for p in projects]
        self.assertIn('good-project', names)
        self.assertNotIn('bad-project', names)
        self.assertEqual(len(problems), 1)
        self.assertIn('bad-project', problems[0][1])
        self.assertIn('kohaku_clean_end_share', problems[0][2])
        # Creating a project still works while a broken one is on disk.
        self.store.create('third-project')

if __name__ == '__main__':
    unittest.main()
