import unittest

import pandas as pd
from pydantic import ValidationError

from pipeline_service.api import GenerateRequest, build_slot_demand


class SlotDemandTests(unittest.TestCase):
    def test_groups_matching_shifts_and_encodes_moscow_time_in_milliseconds(self):
        plan = pd.DataFrame(
            [
                (10, "2026-11-16", "auto", "21:30", "24:00", 2, 10.25),
                (10, "2026-11-16", "auto", "21:30", "24:00", 1, 4.25),
                (10, "2026-11-16", "bike", "21:30", "24:00", 1, 8.25),
            ],
            columns=[
                "location_id", "date", "vehicle_type", "shift_start", "shift_finish",
                "slots_to_create", "assigned_predicted_orders_total",
            ],
        )

        car, bike = build_slot_demand(plan)

        self.assertEqual(car.model_dump(), {
            "id": 0,
            "location_id": 10,
            "movement_type": "car",
            "day_start_time": 1794776400000,
            "start_time": 1794853800000,
            "finish_time": 1794862800000,
            "order_demand": 15,
            "courier_demand": 3,
        })
        self.assertEqual(bike.movement_type, "foot_bicycle_motorbike")
        self.assertEqual(bike.courier_demand, 1)
        self.assertEqual(bike.order_demand, 8)

    def test_empty_shift_plan(self):
        self.assertEqual(build_slot_demand(None), [])
        self.assertEqual(build_slot_demand(pd.DataFrame()), [])

    def test_rejects_empty_or_reversed_period(self):
        for finish in ("2026-11-16", "2026-11-15"):
            with self.subTest(finish=finish), self.assertRaises(ValidationError):
                GenerateRequest(start="2026-11-16", finish=finish)

