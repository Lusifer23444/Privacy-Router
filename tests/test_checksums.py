import pytest

from privacy_router.detect.checksums import (
    luhn_check_digit,
    luhn_valid,
    verhoeff_check_digit,
    verhoeff_valid,
)
from privacy_router import testing as T


class TestVerhoeff:
    def test_reference_vector(self):
        # Classic worked example: payload 236 has check digit 3.
        assert verhoeff_check_digit("236") == "3"
        assert verhoeff_valid("2363")

    def test_detects_every_single_digit_error(self):
        valid = T.aadhaar(7)
        assert verhoeff_valid(valid)
        for i in range(len(valid)):
            for d in "0123456789":
                if d == valid[i]:
                    continue
                assert not verhoeff_valid(valid[:i] + d + valid[i + 1 :]), (i, d)

    def test_detects_adjacent_transpositions(self):
        valid = T.aadhaar(11)
        for i in range(len(valid) - 1):
            if valid[i] == valid[i + 1]:
                continue
            swapped = valid[:i] + valid[i + 1] + valid[i] + valid[i + 2 :]
            assert not verhoeff_valid(swapped), i

    @pytest.mark.parametrize("seed", range(25))
    def test_generated_numbers_validate(self, seed):
        assert verhoeff_valid(T.aadhaar(seed))
        assert not verhoeff_valid(T.invalid_aadhaar(seed))

    @pytest.mark.parametrize("bad", ["", "abc", "12 34", "２３６３", "236 3"])
    def test_rejects_non_ascii_digit_strings(self, bad):
        assert not verhoeff_valid(bad)


class TestLuhn:
    @pytest.mark.parametrize(
        "number",
        ["4111111111111111", "5555555555554444", "378282246310005", "6011111111111117", "3530111333300000"],
    )
    def test_well_known_test_numbers(self, number):
        assert luhn_valid(number)

    @pytest.mark.parametrize("number", ["4111111111111112", "5555555555554445", "378282246310006"])
    def test_look_alikes_fail(self, number):
        assert not luhn_valid(number)

    def test_check_digit_round_trip(self):
        for seed in range(30):
            number = T.card("4", 16, seed)
            assert luhn_valid(number)
            assert luhn_check_digit(number[:-1]) == number[-1]

    @pytest.mark.parametrize("bad", ["", "41 11", "abcd"])
    def test_rejects_non_digit(self, bad):
        assert not luhn_valid(bad)
