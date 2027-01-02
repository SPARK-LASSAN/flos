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

"""Top-level description of the instrument response.
"""

from dataclasses import dataclass

from flos.aeff import EffectiveArea
from flos.edisp import EnergyDispersion



@dataclass
class InstrumentResponse:

    effective_area: EffectiveArea
    energy_dispersion: EnergyDispersion

    @classmethod
    def default(cls):
        """Return the default instrument response.
        """
        return cls(EffectiveArea(), EnergyDispersion.from_gaussian())