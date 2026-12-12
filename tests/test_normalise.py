import pytest

from slotfill.normalise import amount, quantity, to_record


@pytest.mark.parametrize(("printed", "value"), [
    ("25,000", 25000), ("25.000", 25000), ("1,346,000", 1346000), ("25000", 25000), ("0", 0), ("0.00", 0), ("0.000", 0),
    ("181,500.00", 181500), ("8.500,00", 8500), ("399000.00", 399000), ("39,200.0", 39200), ("6.000.00", 6000),
    ("Rp. 22.000", 22000), ("Rp 35,636.36", 35636), ("9,817.8", 9818), ("RP36362", 36362),
    ("@11000", 11000), ("@ 5909", 5909), ("210.00 x", 210), ("TOTAL 47,499", 47499), ("40,000.", 40000), (".48000", 48000),
    ("-7,800", 7800), ("800 -", 800), ("39,800)", 39800), ("(4.200)", 4200),
    ("19 000", 19000), ("11 225", 11225), ("10% 4,818", 4818), ("Pb1 10% 7,000", 7000),
    ("-", None), ("10.000%", None), ("Discount (0%)", None), ("TRIPPLE CHEESE", None),
])
def test_amounts(printed, value):
    assert amount(printed) == value


@pytest.mark.parametrize(("printed", "value"), [
    ("1", 1), ("1 x", 1), ("2X", 2), ("x3", 3), ("x 1", 1), ("*4 Pcs", 4), ("1.00", 1), ("1.00xITEMS", 1), ("60", 60),
    ("0.264X", 0.264), ("0,292X", 0.292), ("1,000", 1), ("TRIPPLE CHEESE", None),
])
def test_quantities(printed, value):
    assert quantity(printed) == value


def test_whole_quantities_are_integers():
    assert isinstance(quantity("1.00"), int)


EMPTY = {"items": [], "subtotal": None, "discount": None, "service": None, "tax": None, "total": None}
LINE = {"name": None, "quantity": None, "unit_price": None, "discount": None, "line_price": None}


def test_a_single_item_may_arrive_as_an_object():
    cord = {"menu": {"nm": "ES TEH", "cnt": "2X", "unitprice": "@5.000", "price": "10.000"}, "total": {"total_price": "10.000"}}
    assert to_record(cord) == {
        **EMPTY, "total": 10000,
        "items": [{"name": "ES TEH", "quantity": 2, "unit_price": 5000, "discount": None, "line_price": 10000}],
    }


def test_missing_sections_become_nulls():
    assert to_record({}) == EMPTY


def test_the_summary_block():
    cord = {"sub_total": {"subtotal_price": "100,000", "discount_price": "-10,000", "service_price": "4,500", "tax_price": "9,450"},
            "total": {"total_price": "103,950", "cashprice": "110,000", "changeprice": "6,050"}}
    assert to_record(cord) == {**EMPTY, "subtotal": 100000, "discount": 10000, "service": 4500, "tax": 9450, "total": 103950}


def test_a_value_printed_twice_is_read_once_and_the_first_readable_one_wins():
    cord = {"sub_total": {"subtotal_price": ["49.636", "49.636"], "tax_price": ["10.000%", "546"]}}
    assert to_record(cord) == {**EMPTY, "subtotal": 49636, "tax": 546}


def test_a_summary_split_in_two_blocks_is_merged():
    cord = {"sub_total": [{"subtotal_price": "18,182", "tax_price": "1,546"}, {"subtotal_price": "15,455"}]}
    assert to_record(cord) == {**EMPTY, "subtotal": 18182, "tax": 1546}


def test_other_charges_are_added_to_service():
    assert to_record({"sub_total": {"othersvc_price": ["27,300", "0"]}})["service"] == 27300
    assert to_record({"sub_total": {"service_price": "1,000", "othersvc_price": "500"}})["service"] == 1500


def test_discounts_on_one_item_are_added_up():
    cord = {"menu": {"nm": "FIXALL", "cnt": "2X", "unitprice": "19,900", "price": "39,800", "discountprice": ["8,600 -", "3,120-"]}}
    assert to_record(cord)["items"] == [{"name": "FIXALL", "quantity": 2, "unit_price": 19900, "discount": 11720, "line_price": 39800}]


def test_a_paid_extra_is_its_own_line_and_a_free_option_is_dropped():
    cord = {"menu": {"nm": "TEA", "price": "20,000", "sub": [{"nm": "Bubbles", "cnt": "1", "price": "3,000"}, {"nm": "No Ice"}, {"nm": "Bag", "price": "0"}]}}
    assert to_record(cord)["items"] == [
        {**LINE, "name": "TEA", "line_price": 20000}, {**LINE, "name": "Bubbles", "quantity": 1, "line_price": 3000}]


def test_a_name_split_in_parts_is_joined_and_spacing_is_tidied():
    assert to_record({"menu": {"nm": ["TAKEOUT(1):", "Viet  Latte "], "price": "19.000"}})["items"][0]["name"] == "TAKEOUT(1): Viet Latte"


def test_an_item_with_nothing_we_keep_is_dropped():
    assert to_record({"menu": [{"num": "123"}, {"nm": "ROTI"}]})["items"] == [{**LINE, "name": "ROTI"}]
