import copy
import unittest

from anima_trainer.core import apply_fast_character_preset, defaults


class FastCharacterPresetTest(unittest.TestCase):
    def test_preset_values(self):
        settings = defaults()
        updates = apply_fast_character_preset(settings)
        t = settings['training']
        self.assertEqual((t['network_dim'], t['network_alpha']), (16, 16.0))
        self.assertEqual((t['learning_rate'], t['optimizer_type']), (5e-05, 'AdamW8bit'))
        self.assertEqual(t['weight_decay'], '0.01')
        self.assertEqual((t['lr_scheduler'], t['lr_warmup_steps']), ('cosine', 0))
        self.assertEqual((t['max_train_steps'], t['save_every_n_steps']), (1800, 100))
        self.assertEqual(settings['dataset']['resolution'], 1024)
        self.assertEqual(settings['dataset']['caption_dropout_rate'], 0.05)
        m = settings['memory']
        self.assertTrue(m['gradient_checkpointing'])
        self.assertEqual(m['gradient_checkpointing_skip_blocks'], 4)
        self.assertTrue(m['cache_latents'] and m['cache_text_encoder_outputs_to_disk'])
        self.assertFalse(m['compile'])
        self.assertEqual(updates['training']['max_train_steps'], 1800)

    def test_preset_keeps_paths_and_defaults_unchanged(self):
        settings = defaults()
        settings['model']['pretrained_model_name_or_path'] = 'model.safetensors'
        apply_fast_character_preset(settings)
        self.assertEqual(settings['model']['pretrained_model_name_or_path'], 'model.safetensors')
        fresh = defaults()
        self.assertEqual(fresh['training']['max_train_steps'], 2000)
        self.assertEqual(fresh['memory']['gradient_checkpointing_skip_blocks'], 0)


if __name__ == '__main__':
    unittest.main()
