# Copyright (C) 2026 the LASSAN team
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Basic file I/O for the simulator.
"""

import astropy.units as u
import numpy as np
from astropy.table import Table


class EventList(Table):

    """Convenience class representing a simulated LASSAN event lists.
    """

    @classmethod
    def from_arrays(cls, times, mc_energies, energies, src_ids=0):
        """Construct an event list from simulated photon arrays."""
        events = cls()

        events["TIME"] = np.asarray(times, dtype=np.float64) << u.s
        events["MC_ENERGY"] = np.asarray(mc_energies, dtype=np.float32) << u.keV
        events["ENERGY"] = np.asarray(energies, dtype=np.float32) << u.keV
        events["MC_SRC_ID"] = np.full(len(times), src_ids, dtype=np.int16)

        events.meta.update(
            TELESCOP="SPARK",
            INSTRUME="LASSAN",
        )

        return events