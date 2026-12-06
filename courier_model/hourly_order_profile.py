"""Recent hourly order shares, independent of courier payment rates."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

try:
    from .staffing_corridor import day_type_of
except ImportError:
    from staffing_corridor import day_type_of


HISTORY_DAYS = 28
# Twenty orders of prior evidence smooth thin samples and newly opened hours.
SHRINK_ORDERS = 20.0


@dataclass
class HourlyOrderProfiles:
    location_day_type: dict
    location_all_days: dict
    network_day_type: dict

    def weights(self, location_id, date, hours):
        """Normalize recent counts within the target's allowed segment hours."""
        hours = np.asarray(hours, dtype=int)
        day_type = day_type_of([date])[0]
        empty = np.zeros(24, dtype=float)
        local = self.location_day_type.get((str(location_id), day_type), empty)[hours]
        all_days = self.location_all_days.get(str(location_id), empty)[hours]
        network = self.network_day_type.get(day_type, empty)[hours]
        uniform = np.full(len(hours), 1.0 / len(hours))

        network_prior = (network + SHRINK_ORDERS * uniform) / (network.sum() + SHRINK_ORDERS)
        location_prior = (all_days + SHRINK_ORDERS * network_prior) / (all_days.sum() + SHRINK_ORDERS)
        weights = (local + SHRINK_ORDERS * location_prior) / (local.sum() + SHRINK_ORDERS)
        weights /= weights.sum()
        source = "uniform"
        if network.sum() > 0:
            source = "recent_network_day_type"
        if all_days.sum() > 0:
            source = "recent_location_all_days"
        if local.sum() > 0:
            source = "recent_location_day_type"
        return weights, {
            "day_type": day_type,
            "profile_source": source,
            "location_day_type_orders": float(local.sum()),
            "location_all_days_orders": float(all_days.sum()),
            "network_day_type_orders": float(network.sum()),
            "location_day_type_weight": float(local.sum() / (local.sum() + SHRINK_ORDERS)),
        }


def build_hourly_order_profiles(orders_hourly):
    if orders_hourly.empty:
        return HourlyOrderProfiles({}, {}, {})
    frame = orders_hourly.copy()
    frame["location_id"] = frame["location_id"].astype(str)
    frame["day_type"] = day_type_of(frame["date"])

    def counts_by(keys):
        totals = frame.groupby(keys + ["hour"], as_index=False)["orders"].sum()
        return {
            key: group.set_index("hour")["orders"].reindex(range(24), fill_value=0).to_numpy(dtype=float)
            for key, group in totals.groupby(keys[0] if len(keys) == 1 else keys)
        }

    return HourlyOrderProfiles(
        counts_by(["location_id", "day_type"]),
        counts_by(["location_id"]),
        counts_by(["day_type"]),
    )
