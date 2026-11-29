import time

import pytest

from privacy_router import Route, Segment, SegmentKind, default_detectors, scan_segments
from privacy_router import testing as T
from privacy_router.detect import DETECTOR_ERROR, UNINSPECTABLE_CONTENT
from privacy_router.detect.normalize import normalize_text
from privacy_router.detect.presidio_adapter import PresidioDetector


def codes(text: str):
    segs = [Segment(SegmentKind.MESSAGE, text)]
    return {f.code for f in scan_segments(segs, default_detectors())}


def deva(digits: str) -> str:
    return "".join(chr(0x966 + int(c)) if c.isdigit() else c for c in digits)


class TestAadhaar:
    @pytest.mark.parametrize("sep", ["", " ", "-"])
    def test_valid_number_detected_with_any_separator(self, sep):
        assert "AADHAAR" in codes(f"my number is {T.aadhaar(1, sep)} please help")

    def test_invalid_checksum_lookalike_not_detected(self):
        for seed in range(10):
            assert "AADHAAR" not in codes(f"ref {T.invalid_aadhaar(seed, ' ')}")

    def test_cannot_start_with_zero_or_one(self):
        assert "AADHAAR" not in codes("0000 0000 0000")
        assert "AADHAAR" not in codes("1234 5678 9012")

    def test_devanagari_digits_normalised(self):
        assert "AADHAAR" in codes(deva(T.aadhaar(3, " ")))

    def test_fullwidth_digits_and_zero_width_joiners(self):
        raw = T.aadhaar(4)
        fullwidth = "".join(chr(0xFF10 + int(c)) for c in raw)
        assert "AADHAAR" in codes(fullwidth)
        sneaky = "​".join(raw)
        assert "AADHAAR" in codes(sneaky)

    def test_not_found_inside_longer_digit_run(self):
        assert "AADHAAR" not in codes("9" + T.aadhaar(5) + "9")

    def test_inside_hinglish_sentence(self):
        assert "AADHAAR" in codes(f"mera aadhaar {T.aadhaar(6, ' ')} hai, link kar do")


class TestCards:
    @pytest.mark.parametrize("sep", ["", " ", "-"])
    def test_valid_visa(self, sep):
        assert "PAYMENT_CARD" in codes(f"card {T.card('4', 16, 1, sep)}")

    @pytest.mark.parametrize(
        "prefix,length", [("51", 16), ("37", 15), ("6011", 16), ("4", 13), ("4", 19), ("35", 16)]
    )
    def test_other_networks_and_lengths(self, prefix, length):
        assert "PAYMENT_CARD" in codes(T.card(prefix, length, 2))

    def test_invalid_luhn_not_detected(self):
        for seed in range(10):
            assert "PAYMENT_CARD" not in codes(T.invalid_card("4", 16, seed, " "))

    def test_too_short_or_too_long_not_detected(self):
        assert "PAYMENT_CARD" not in codes(T.card("4", 12, 1))
        assert "PAYMENT_CARD" not in codes("4" + T.card("4", 19, 1))

    def test_epoch_milliseconds_are_not_cards(self):
        # 13 digits starting with 1 - the implausible-prefix filter drops these.
        assert "PAYMENT_CARD" not in codes("created_at=1700000000008")

    def test_card_is_not_reported_as_aadhaar(self):
        assert "AADHAAR" not in codes(T.card("4", 16, 3, " "))


class TestPan:
    def test_valid_pan(self):
        assert "PAN" in codes(f"PAN: {T.pan(1)}")

    def test_lowercase_pan(self):
        assert "PAN" in codes(T.pan(2).lower())

    @pytest.mark.parametrize("text", ["ABCDE1234F", "ABCPE12345", "ABCPE1234", "XABCPE1234F"])
    def test_lookalikes_rejected(self, text):
        # 4th letter D is not a holder type; others have the wrong shape.
        assert "PAN" not in codes(text)


class TestUpiVersusEmail:
    @pytest.mark.parametrize("vpa", ["rahul@okaxis", "priya.s@ybl", "9876543210@paytm", "shop-1@icici"])
    def test_upi_ids_detected(self, vpa):
        assert "UPI_ID" in codes(f"pay {vpa} now")

    def test_trailing_sentence_period_does_not_hide_upi(self):
        assert "UPI_ID" in codes("Send it to rahul@okaxis.")

    @pytest.mark.parametrize(
        "email",
        ["john.doe@gmail.com", "a@yahoo.co.in", "me@outlook.com", "x@company.org", "who@hotmail.com"],
    )
    def test_ordinary_emails_are_not_upi(self, email):
        found = codes(f"contact {email}")
        assert "UPI_ID" not in found
        assert "EMAIL" in found

    def test_mail_provider_names_without_tld_are_not_upi(self):
        assert "UPI_ID" not in codes("user@gmail")
        assert "UPI_ID" not in codes("root@localhost")

    def test_ssh_style_host_with_hyphen_not_upi(self):
        assert "UPI_ID" not in codes("ssh admin@prod-server")


class TestOtherIdentifiers:
    def test_ifsc(self):
        assert "IFSC" in codes("IFSC SBIN0001234")
        assert "IFSC" not in codes("SBIN1001234")

    def test_indian_phone(self):
        assert "PHONE_IN" in codes("call +91 98765 43210")
        assert "PHONE_IN" in codes("call 9876543210")
        assert "PHONE_IN" not in codes("order 1234567890")  # starts with 1
        assert "PHONE_IN" not in codes("id 98765432109876")  # inside a longer run


class TestSecrets:
    @pytest.mark.parametrize(
        "token,code",
        [
            (T.openai_key(), "SECRET_SK_KEY"),
            (T.github_token(), "SECRET_GITHUB_TOKEN"),
            (T.google_api_key(), "SECRET_GOOGLE_API_KEY"),
            (T.slack_bot_token(), "SECRET_SLACK_TOKEN"),
            (T.aws_access_key(), "SECRET_AWS_ACCESS_KEY"),
            (T.bearer_token(), "SECRET_BEARER_TOKEN"),
        ],
    )
    def test_prefixed_secrets(self, token, code):
        assert code in codes(f"here you go: {token}")

    def test_private_key_header_and_credential_url(self):
        assert "SECRET_PRIVATE_KEY" in codes("-----BEGIN RSA PRIVATE KEY-----\nabc")
        assert "SECRET_CREDENTIAL_URL" in codes("postgres://admin:hunter2pass@db.internal:5432/app")

    def test_assignment_with_real_looking_value(self):
        assert "SECRET_ASSIGNMENT" in codes('password = "Tr0ub4dor&3xyz"')

    @pytest.mark.parametrize(
        "text",
        [
            'api_key = os.environ["API_KEY"]',
            "password: ${DB_PASSWORD}",
            "secret = <your secret here>",
            "The sk-learn library and risk-assessment docs",
            "Explain the Bearer token-based-authentication scheme",
            "password policy: use long passphrases",
        ],
    )
    def test_secret_lookalikes_not_detected(self, text):
        assert not {c for c in codes(text) if c.startswith("SECRET_")}


class TestKeywords:
    @pytest.mark.parametrize(
        "text,code",
        [
            ("what is my account number", "KEYWORD_BANKING"),
            ("my CVV is saved somewhere", "KEYWORD_BANKING"),
            ("mera khata number batao", "KEYWORD_BANKING"),
            ("मेरा बैंक खाता खाली है", "KEYWORD_BANKING"),
            ("I was diagnosed with something", "KEYWORD_MEDICAL"),
            ("meri dawai khatam ho gayi", "KEYWORD_MEDICAL"),
            ("मुझे डायबिटीज है", "KEYWORD_MEDICAL"),
            ("link my aadhaar", "KEYWORD_IDENTITY"),
        ],
    )
    def test_keywords(self, text, code):
        assert code in codes(text)

    def test_ascii_keywords_respect_word_boundaries(self):
        assert "KEYWORD_MEDICAL" not in codes("open the archive and the hive")
        assert "KEYWORD_BANKING" not in codes("a potpourri of options")  # contains 'otp'

    def test_keywords_can_be_disabled(self):
        from privacy_router import RuleDetector

        det = RuleDetector(keywords=False)
        segs = [Segment(SegmentKind.MESSAGE, "my account number")]
        assert not scan_segments(segs, [det])


class TestScanBehaviour:
    def test_findings_never_contain_matched_text(self):
        secret = T.github_token()
        findings = scan_segments([Segment(SegmentKind.MESSAGE, f"x {secret} y")], default_detectors())
        assert findings
        for f in findings:
            assert secret not in repr(f)

    def test_segment_repr_hides_text(self):
        assert "canary" not in repr(Segment(SegmentKind.MESSAGE, "canary"))

    def test_every_segment_is_scanned_with_its_index(self):
        segs = [
            Segment(SegmentKind.SYSTEM, "be helpful"),
            Segment(SegmentKind.MESSAGE, "hello"),
            Segment(SegmentKind.ATTACHMENT, f"id {T.aadhaar(9, ' ')}"),
            Segment(SegmentKind.RETRIEVED, "nothing"),
        ]
        findings = scan_segments(segs, default_detectors())
        assert {f.segment_index for f in findings} == {2}

    def test_crashing_detector_yields_detector_error_not_exception(self):
        class Boom:
            name = "boom"

            def scan(self, i, text):
                raise RuntimeError("secret text in message: " + text)

        findings = scan_segments([Segment(SegmentKind.MESSAGE, "hello")], [Boom()])
        assert [f.code for f in findings] == [DETECTOR_ERROR]
        assert "hello" not in repr(findings)

    def test_uninspectable_segment_becomes_finding(self):
        findings = scan_segments([Segment(SegmentKind.MESSAGE, "", inspectable=False)], default_detectors())
        assert [f.code for f in findings] == [UNINSPECTABLE_CONTENT]

    def test_normalize_fast_path_returns_same_object_for_ascii(self):
        s = "plain ascii"
        assert normalize_text(s) is s

    @pytest.mark.parametrize(
        "text",
        ["a" * 200_000, "1" * 200_000, "1 " * 100_000, "Bearer " * 20_000, "a@" * 50_000, "-" * 200_000],
    )
    def test_pathological_inputs_stay_fast(self, text):
        start = time.perf_counter()
        codes(text)
        assert time.perf_counter() - start < 3.0


class TestPresidioAdapter:
    class _Result:
        def __init__(self, entity_type, start, end, score):
            self.entity_type, self.start, self.end, self.score = entity_type, start, end, score

    class _StubAnalyzer:
        def __init__(self, results):
            self.results = results
            self.seen = None

        def analyze(self, text, entities, language):
            self.seen = (entities, language)
            return self.results

    def test_threshold_and_code_mapping(self):
        R = self._Result
        stub = self._StubAnalyzer([R("US_SSN", 0, 11, 0.85), R("IBAN_CODE", 0, 4, 0.3)])
        det = PresidioDetector(analyzer=stub, score_threshold=0.6)
        findings = scan_segments([Segment(SegmentKind.MESSAGE, "123-45-6789")], [det])
        assert [f.code for f in findings] == ["PRESIDIO_US_SSN"]
        assert "PERSON" not in stub.seen[0] and "LOCATION" not in stub.seen[0]
