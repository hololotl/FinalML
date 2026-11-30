import unittest

import pandas as pd

from courier_model import main as cm


class TransportOptionMappingTest(unittest.TestCase):
    def test_courier_vehicle_codes_match_slot_movement_groups(self):
        for code in (0, 1, 3, "0", "1", "3"):
            with self.subTest(code=code):
                self.assertEqual(cm.vehicle_to_type(code), cm.BIKE)
        for code in (2, "2", None, "unknown"):
            with self.subTest(code=code):
                self.assertEqual(cm.vehicle_to_type(code), cm.AUTO)

    def test_motorbike_schedule_contributes_to_bike_share(self):
        start = pd.Timestamp("2026-11-09 08:00", tz="Europe/Moscow")
        finish = start + pd.Timedelta(hours=12)
        raw = pd.DataFrame({
            "schedule_id": [1, 2], "location_id": [115, 115], "vehicle": [2, 3],
            "schedule_start": [cm.datetime_to_ms(start)] * 2,
            "schedule_finish": [cm.datetime_to_ms(finish)] * 2,
        })
        schedule = cm.prepare_schedule_history(raw, {})
        shares = cm.build_schedule_vehicle_share_lookup(schedule)["115"]
        self.assertAlmostEqual(shares[cm.BIKE], 0.5)
        self.assertAlmostEqual(shares[cm.AUTO], 0.5)

    def test_auto_only(self):
        self.assertEqual(cm.transport_allowed_vehicles(cm.TRANSPORT_AUTO), {cm.AUTO})

    def test_bike_only_includes_moto_variants(self):
        for code in (
            cm.TRANSPORT_BIKE,
            cm.TRANSPORT_MOTO,
            cm.TRANSPORT_BIKE_MOTO,
        ):
            self.assertEqual(cm.transport_allowed_vehicles(code), {cm.BIKE})

    def test_auto_bike_includes_moto_mix(self):
        for code in (
            cm.TRANSPORT_AUTO_BIKE,
            cm.TRANSPORT_AUTO_MOTO,
            cm.TRANSPORT_AUTO_BIKE_MOTO,
        ):
            self.assertEqual(
                cm.transport_allowed_vehicles(code),
                {cm.AUTO, cm.BIKE},
            )


if __name__ == "__main__":
    unittest.main()
