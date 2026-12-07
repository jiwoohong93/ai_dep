"""Minimal pickle-compatible advertiser used by the reproduction pipeline.

The baseline result pickles refer to ``advertiser.Advertiser`` by module name,
so this file intentionally stays at the codebase root.  Only the auction draw
method needed by the accepted generator and evaluator is retained.
"""

from __future__ import annotations

import numpy as np


class Advertiser:
    """Advertiser distribution container compatible with the original pickle."""

    numAdv = 0
    numAttr = 2

    def __init__(
        self,
        cdf,
        inv_cdf,
        inv_phi,
        pdf,
        range_phi_min,
        adv_id,
    ) -> None:
        Advertiser.numAdv += 1
        self.cost = 0
        self.index = Advertiser.numAdv
        self.totalWins = 0
        self.result = {}
        self.cdf = list(cdf)
        self.inv_cdf = list(inv_cdf)
        self.inv_phi = list(inv_phi)
        self.pdf = list(pdf)
        self.range_phi_min = list(range_phi_min)
        self.adv_id = adv_id

    def bid2(self, user_type: int, iterations: int):
        """Draw bids and virtual bids in the original evaluator's RNG order."""

        random_quantiles = np.random.rand(int(iterations))
        bids = self.inv_cdf[user_type](random_quantiles)
        ones = np.ones(int(iterations))
        virtual_bids = bids - (ones - random_quantiles) / (
            self.pdf[user_type](bids) + (ones / 10000.0)
        )
        return bids, virtual_bids
