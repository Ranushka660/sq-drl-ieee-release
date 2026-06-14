from sq_drl.data import ceb_tou_price
from sq_drl.utils.currency import lkr_to_usd


def test_tariff_mapping():
    assert ceb_tou_price(2) == 13.0
    assert ceb_tou_price(12) == 25.0
    assert ceb_tou_price(20) == 54.0


def test_lkr_to_usd_conversion():
    assert lkr_to_usd(320.0, 320.0) == 1.0

