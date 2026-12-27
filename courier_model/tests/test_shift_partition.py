import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from courier_model import business_reports as br
from courier_model.shift_partition import (
    coverage_minutes, optimize_partition, partition_quality,
)


class ShiftPartitionTests(unittest.TestCase):
    def test_twelve_plus_three_becomes_eight_plus_seven(self):
        before = [(8 * 60, 20 * 60), (20 * 60, 23 * 60)]
        result = optimize_partition(before, max_minutes=14 * 60)
        self.assertEqual(result.status, "optimized")
        self.assertEqual(sorted(f - s for s, f in result.intervals), [420, 480])
        np.testing.assert_array_equal(coverage_minutes(before), coverage_minutes(result.intervals))

    def test_whole_fourteen_hour_shift_is_kept(self):
        before = [(7 * 60, 21 * 60)]
        self.assertEqual(optimize_partition(before, max_minutes=840).intervals, before)

    def test_long_location_joins_six_and_seven_hours_even_without_short_parts(self):
        before = [(480, 840), (840, 1260)]
        result = optimize_partition(before, max_minutes=840, preferred_long_minutes=600)
        self.assertEqual(result.intervals, [(480, 1260)])
        np.testing.assert_array_equal(coverage_minutes(before), coverage_minutes(result.intervals))

    def test_long_location_keeps_existing_fourteen_hours_while_repairing_other_tail(self):
        before = [(420, 1260), (480, 1200), (1200, 1380)]
        result = optimize_partition(before, max_minutes=840, preferred_long_minutes=600)
        self.assertIn((420, 1260), result.intervals)
        self.assertTrue(all(finish - start >= 240 for start, finish in result.intervals))
        np.testing.assert_array_equal(coverage_minutes(before), coverage_minutes(result.intervals))

    def test_michurinsky_retains_two_original_long_shifts_without_three_hour_tail(self):
        before = [(420, 960), (420, 1140), (420, 1140), (420, 1200), (1140, 1320), (1140, 1380)]
        result = optimize_partition(before, max_minutes=840, preferred_long_minutes=600)
        quality = partition_quality(result.intervals, preferred_long_minutes=600, reference_intervals=before)
        self.assertEqual(quality[0], 0)
        self.assertEqual(-quality[2], 2)
        self.assertEqual(len(result.intervals), len(before))
        np.testing.assert_array_equal(coverage_minutes(before), coverage_minutes(result.intervals))

    def test_long_preference_does_not_reintroduce_three_hour_remainder(self):
        before = [(480, 1200), (1200, 1380)]
        result = optimize_partition(before, max_minutes=840, preferred_long_minutes=600)
        self.assertEqual(sorted(f-s for s,f in result.intervals), [240, 660])
        np.testing.assert_array_equal(coverage_minutes(before), coverage_minutes(result.intervals))

    def test_long_preference_does_not_force_city_locations_to_change(self):
        before = [(480, 840), (840, 1260)]
        self.assertEqual(optimize_partition(before, max_minutes=840).intervals, before)

    def test_long_policy_is_enabled_for_suburbs_and_explicit_exceptions_only(self):
        hourly = pd.DataFrame([
            {'location_id': loc, 'date': '2026-12-07', 'hour': hour,
             'segment': 'medium', 'vehicle_type': 'auto', 'slots_needed': 1,
             'predicted_orders': 1.0, 'predicted_earning_pool_rub': 100.0}
            for loc in ['city', 'suburb', '9'] for hour in range(8, 23)
        ])
        audits = []
        windows = {(loc, 0): [(8, 23)] for loc in ['city','suburb','9']}
        plan = br.build_business_shift_plan(hourly, windows, {}, outside_mkad_locations={'suburb'}, partition_audit=audits)
        policies = {row['location_id']: row['prefer_long_shifts'] for row in audits}
        self.assertEqual(policies, {'city': False, 'suburb': True, '9': True})
        durations = plan.groupby('location_id').shift_hours.apply(lambda values: sorted(values))
        self.assertEqual(durations['city'], [7, 8])
        self.assertEqual(durations['suburb'], [4, 11])
        self.assertEqual(durations['9'], [4, 11])

    def test_isolated_one_hour_peak_is_neither_removed_nor_extended(self):
        before = [(480, 540), (600, 1200)]
        self.assertEqual(optimize_partition(before, max_minutes=720).intervals, before)

    def test_joint_partition_can_transfer_a_tail_between_overlapping_shifts(self):
        before = [(420, 780), (480, 540), (480, 840), (600, 1200), (780, 1320), (840, 1260)]
        result = optimize_partition(before, max_minutes=720)
        self.assertLess(partition_quality(result.intervals), partition_quality(before))
        self.assertGreaterEqual(min(f - s for s, f in result.intervals), 120)
        self.assertLessEqual(len(result.intervals), len(before))
        np.testing.assert_array_equal(coverage_minutes(before), coverage_minutes(result.intervals))

    def test_exact_half_hour_edges_and_closed_gap_are_preserved(self):
        before = [(450, 1170), (1170, 1380), (60, 120)]
        windows = [(60, 120), (450, 1380)]
        result = optimize_partition(before, max_minutes=840, open_intervals=windows)
        self.assertEqual(result.status, "optimized")
        np.testing.assert_array_equal(coverage_minutes(before), coverage_minutes(result.intervals))
        for start, finish in result.intervals:
            self.assertTrue(any(left <= start < finish <= right for left, right in windows))

    def test_midnight_and_multiple_couriers_preserve_every_minute(self):
        before = [(0, 720), (720, 1440), (480, 1200), (1200, 1380)]
        result = optimize_partition(before, max_minutes=720)
        np.testing.assert_array_equal(coverage_minutes(before), coverage_minutes(result.intervals))
        self.assertTrue(all(f - s <= 720 for s, f in result.intervals))
        self.assertLessEqual(len(result.intervals), len(before))

    def test_exhausted_budget_falls_back_to_original(self):
        before = [(480, 1200), (1200, 1380)]
        result = optimize_partition(before, max_minutes=840, time_limit_seconds=0)
        self.assertEqual(result.intervals, before)
        self.assertEqual(result.status, "solver_fallback")

    def test_invalid_solver_output_cannot_change_coverage(self):
        from types import SimpleNamespace
        before = [(480, 1200), (1200, 1380)]
        with patch('courier_model.shift_partition.milp', side_effect=lambda cost, **kwargs: SimpleNamespace(x=np.zeros(len(cost)))):
            result = optimize_partition(before, max_minutes=840)
        self.assertEqual(result.intervals, before)

    def test_random_profiles_keep_coverage_limits_and_shift_count(self):
        rng = np.random.default_rng(42)
        for _ in range(12):
            before = []
            for _ in range(8):
                start = int(rng.integers(0, 23)) * 60
                finish = min(1440, start + int(rng.integers(1, 13)) * 60)
                before.append((start, finish))
            result = optimize_partition(before, max_minutes=720)
            np.testing.assert_array_equal(coverage_minutes(before), coverage_minutes(result.intervals))
            self.assertLessEqual(len(result.intervals), len(before))
            self.assertTrue(all(0 < f - s <= 720 for s, f in result.intervals))
            self.assertLessEqual(partition_quality(result.intervals), partition_quality(before))

    def test_report_metrics_preserve_group_totals_and_exact_coverage(self):
        hourly = pd.DataFrame([
            {'location_id': 'long', 'date': '2026-12-07', 'hour': hour,
             'segment': 'medium', 'vehicle_type': 'auto', 'slots_needed': 1,
             'predicted_orders': float(hour), 'predicted_earning_pool_rub': 100.0 * hour}
            for hour in range(7, 22)
        ])
        windows = {('long', 0): [(7, 22)]}
        exact = {('long', 0): [(7.5, 22)]}
        with patch.object(br, 'SHIFT_PARTITION_ENABLED', False):
            before = br.build_business_shift_plan(hourly, windows, {}, exact, outside_mkad_locations={'long'})
        audits = []
        after = br.build_business_shift_plan(
            hourly, windows, {}, exact, outside_mkad_locations={'long'}, partition_audit=audits,
        )
        for column in ['assigned_predicted_orders_total', 'predicted_total_earnings_rub']:
            self.assertAlmostEqual(before[column].sum(), after[column].sum())
        def intervals(plan):
            def minutes(value):
                h, m = map(int, value.split(':'))
                return h * 60 + m
            return [(minutes(row.shift_start), minutes(row.shift_finish))
                    for row in plan.itertuples() for _ in range(int(row.slots_to_create))]
        np.testing.assert_array_equal(coverage_minutes(intervals(before)), coverage_minutes(intervals(after)))
        audit = audits[0]
        self.assertEqual(audit['coverage_difference_courier_minutes'], 0)
        self.assertLess(audit['short_shifts_after'], audit['short_shifts_before'])
        self.assertEqual(min(after.shift_start), '07:30')


if __name__ == '__main__':
    unittest.main()
