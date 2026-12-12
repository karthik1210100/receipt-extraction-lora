from web.build import align


def item(name, line_price, quantity=1):
    return {"name": name, "quantity": quantity, "unit_price": None, "discount": None, "line_price": line_price}


def test_equal_items_are_paired_even_out_of_order():
    a, b = item("TEH", 5000), item("ROTI", 9000)
    assert align([a, b], [b, a]) == [(a, a), (b, b)]


def test_a_wrong_item_is_paired_with_the_label_it_most_resembles():
    a, b, wrong = item("TEH", 5000), item("ROTI", 9000), item("ROTI", 9000, quantity=2)
    assert align([a, b], [wrong, a]) == [(a, a), (b, wrong)]


def test_missed_and_made_up_items_stand_alone():
    a, b = item("TEH", 5000), item("KOPI", 7000, 3)
    assert align([a], []) == [(a, None)]
    assert align([], [a]) == [(None, a)]
    assert align([a], [b]) == [(a, None), (None, b)]
