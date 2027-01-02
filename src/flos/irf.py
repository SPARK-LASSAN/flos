# Copyright 2026 the LASSAN team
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

"""Common setup for the response functions.
"""

import numpy as np


class IRF:
    """Common namespace for all the constants related to the response files.
    """

    ENERGY_MIN = 10.
    ENERGY_MAX = 1.e6
    ENERGY_BINS = 501

    def default_energy_grid(self):
        """Return the default energy grid.
        """
        return np.geomspace(self.ENERGY_MIN, self.ENERGY_MAX, self.ENERGY_BINS)
