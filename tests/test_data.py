import unittest

import numpy as np

from infinite_chart.data import chart_statistics, training_profile, validate_notes, validate_split_integrity


class DataAuditTests(unittest.TestCase):
    def test_training_profile_excludes_all_held_out_values(self):
        train = {'split': 'train', 'song_id': 's1', 'recording_id': 'r1', 'statistics': {
            'n_notes': 4, 'n_holds': 1, 'lane_counts': [1, 1, 1, 1], 'note_rate_hz': 2.,
            'chord_onset_fraction': .25, 'sixteenth_grid_error_beats_p95': .001}}
        held_out = {'split': 'test', 'song_id': 's2', 'recording_id': 'r2', 'statistics': {
            'n_notes': 10000, 'n_holds': 9999, 'lane_counts': [10000, 0, 0, 0], 'note_rate_hz': 999.,
            'chord_onset_fraction': 1., 'sixteenth_grid_error_beats_p95': .1}}
        self.assertEqual(training_profile([train]), training_profile([held_out, train]))
        self.assertEqual(training_profile([train])['hold_ratio'], .25)

    def test_song_split_leakage_fails(self):
        charts = [{'chart_id': 'c1', 'recording_id': 'r1', 'split_group_id': 's1', 'split': 'test'}]
        recs = [{'recording_id': 'r1', 'split_group_id': 's1', 'split': 'train', 'chart_ids': ['c1']}]
        splits = {'groups': [{'split_group_id': 's1', 'split': 'train', 'recording_ids': ['r1']}]}
        with self.assertRaisesRegex(ValueError, 'crosses splits'):
            validate_split_integrity(charts, recs, splits)

    def test_reference_statistics_leave_off_grid_notes_unchanged(self):
        notes = np.array([[3., -1., 0., 0.], [253., 503., 1., 1.], [503., -1., 1., 0.]])
        previous = notes.copy()
        stats = chart_statistics(notes, np.array([[0., 500., 4., 0.]]), 2.)
        np.testing.assert_array_equal(notes, previous)
        self.assertAlmostEqual(stats['note_rate_hz'], 1.5)
        self.assertAlmostEqual(stats['sixteenth_grid_error_beats_p95'], .006)

    def test_hold_collision_rejected_but_release_boundary_allowed(self):
        validate_notes(np.array([[0., 250., 0., 1.], [250., -1., 0., 0.]]))
        with self.assertRaisesRegex(ValueError, 'Overlapping'):
            validate_notes(np.array([[0., 250., 0., 1.], [249., -1., 0., 0.]]))


if __name__ == '__main__':
    unittest.main()
