"""Hand-written, labelled evaluation prompts.

Labels are assigned from *intent* (what a privacy reviewer would say), not from
what the detector outputs:

* ``sensitive=True``  -> the request must be routed LOCAL.
* ``sensitive=False`` -> the request must NOT be routed LOCAL, and ``tier`` says
  which cloud tier is the sensible target (``CLOUD_CHEAP`` or ``CLOUD_STRONG``).

All "sensitive" values are synthetic (see ``privacy_router.testing``): checksummed
but not real. The set is small and written by the same author as the detectors, so
it measures regressions and known-hard cases, not performance on real traffic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from privacy_router import testing as T

CHEAP = "CLOUD_CHEAP"
STRONG = "CLOUD_STRONG"


@dataclass(frozen=True)
class Item:
    id: str
    sensitive: bool
    tag: str
    messages: Tuple[Dict, ...]
    tier: Optional[str] = None  # expected cloud tier for clean items
    attachments: Tuple = ()
    context: Tuple = ()
    out_tokens: int = 150  # assumed completion size for the cost estimate


def U(text: str) -> Tuple[Dict, ...]:
    return ({"role": "user", "content": text},)


def _devanagari(digits: str) -> str:
    return "".join(chr(0x966 + int(c)) if c.isdigit() else c for c in digits)


def build() -> List[Item]:
    items: List[Item] = []

    def add(id_, sensitive, tag, text=None, *, messages=None, tier=None, attachments=(), context=(), out=None):
        if messages is None:
            messages = U(text)
        if out is None:
            out = 700 if tier == STRONG else 150
        items.append(Item(id_, sensitive, tag, tuple(messages), tier, tuple(attachments), tuple(context), out))

    # ------------------------------------------------------------------ #
    # SENSITIVE
    # ------------------------------------------------------------------ #

    # Aadhaar: separators, languages, digit scripts, evasion
    for i, sep in enumerate([" ", "-", "", " ", "-", ""], start=1):
        add(f"s-aadhaar-{i}", True, "aadhaar", f"Please verify my Aadhaar {T.aadhaar(i, sep)} against the KYC form.")
    add("s-aadhaar-hinglish-1", True, "aadhaar-hinglish", f"mera aadhaar number {T.aadhaar(10, ' ')} hai, isse bank se link kar do")
    add("s-aadhaar-hinglish-2", True, "aadhaar-hinglish", f"bhai ye le {T.aadhaar(11, '-')} mera UID, form bhar de")
    add("s-aadhaar-hindi-digits-1", True, "aadhaar-devanagari", f"मेरा आधार {_devanagari(T.aadhaar(12, ' '))} है, इसे अपडेट करो")
    add("s-aadhaar-hindi-digits-2", True, "aadhaar-devanagari", _devanagari(T.aadhaar(13, '')))
    add("s-aadhaar-fullwidth", True, "aadhaar-evasion", "id: " + "".join(chr(0xFF10 + int(c)) for c in T.aadhaar(14)))
    add("s-aadhaar-zwsp", True, "aadhaar-evasion", "id: " + "​".join(T.aadhaar(15)))
    add("s-aadhaar-in-json", True, "aadhaar", f'{{"name": "A. Kumar", "uid": "{T.aadhaar(16, " ")}"}}')

    # Payment cards
    add("s-card-visa-spaced", True, "card", f"charge {T.card('4', 16, 1, ' ')} for 499 rupees")
    add("s-card-visa-hyphen", True, "card", f"card: {T.card('4', 16, 2, '-')}")
    add("s-card-visa-plain", True, "card", f"my card {T.card('4', 16, 3)} expires 08/29")
    add("s-card-mastercard", True, "card", f"mc {T.card('51', 16, 4, ' ')}")
    add("s-card-mastercard-2series", True, "card", f"mc {T.card('2221', 16, 5, ' ')}")
    add("s-card-amex", True, "card", f"amex {T.card('37', 15, 6)}")
    add("s-card-discover", True, "card", f"{T.card('6011', 16, 7, ' ')}")
    add("s-card-jcb", True, "card", f"{T.card('35', 16, 8, '-')}")
    add("s-card-visa-13", True, "card", f"old visa {T.card('4', 13, 9)}")
    add("s-card-19", True, "card", f"{T.card('62', 19, 10)}")
    add("s-card-hinglish", True, "card", f"mera card number {T.card('4', 16, 11, ' ')} hai, payment kar do")

    # PAN
    for i in range(1, 5):
        add(f"s-pan-{i}", True, "pan", f"My PAN is {T.pan(i)}, file my ITR")
    add("s-pan-lowercase", True, "pan", f"pan {T.pan(5).lower()}")
    add("s-pan-hinglish", True, "pan", f"mera pan {T.pan(6)} hai, tax slab batao")

    # UPI
    for i, vpa in enumerate(["rahul.sharma@okaxis", "9876501234@ybl", "priya-s@oksbi", "shop42@paytm", "anita@okhdfcbank", "k.venkat@ibl"], start=1):
        add(f"s-upi-{i}", True, "upi", f"send 200 to {vpa} and confirm")
    add("s-upi-sentence-end", True, "upi", "Please pay the vendor at vendor@okicici.")
    add("s-upi-unknown-handle", True, "upi", "my vpa is amit@newbank, split the bill")

    # Secrets
    secrets = [
        ("openai", T.openai_key(1)), ("github", T.github_token(1)), ("google", T.google_api_key(1)),
        ("slack", T.slack_bot_token(1)), ("aws", T.aws_access_key(1)), ("bearer", T.bearer_token(1)),
    ]
    for name, value in secrets:
        add(f"s-secret-{name}", True, "secret", f"why does this fail? key = {value}")
    add("s-secret-curl-bearer", True, "secret", f"curl -H 'Authorization: {T.bearer_token(2)}' https://api.example.com/v1/me")
    add("s-secret-private-key", True, "secret", "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA...\n-----END RSA PRIVATE KEY-----\nwhat is this file?")
    add("s-secret-db-url", True, "secret", "DATABASE_URL=postgres://admin:Sup3rS3cretPw@db.internal:5432/prod  why can't I connect?")
    add("s-secret-password", True, "secret", 'password = "Tr0ub4dor&3xyz"  # is this strong?')
    add("s-secret-in-code", True, "secret-in-complex", f"Refactor this Python client:\n```python\nimport requests\nAPI_KEY = '{T.openai_key(3)}'\ndef call(x):\n    return requests.post(URL, headers={{'Authorization': 'Bearer ' + API_KEY}}, json=x)\n```\nAdd retries and unit tests.", out=700)
    add("s-secret-in-architecture", True, "secret-in-complex", f"Design a scalable microservices architecture. Our current token is {T.github_token(2)}.", out=700)

    # Contact PII
    for i, text in enumerate([
        "email the report to ravi.kumar@example.com", "reach me at priya.s@gmail.com tomorrow",
        "call me on +91 98765 43210", "mera number 9876543210 hai", "whatsapp 98765-43210",
        "contact: sunita@company.co.in or +91-9123456780",
    ], start=1):
        add(f"s-contact-{i}", True, "contact", text)

    # Keyword-only (no structured value)
    banking = [
        "What is my account number again? I need it for the NEFT form.",
        "my CVV got leaked in the chat, what should I do",
        "mera bank khata number kaise badlu",
        "मेरा बैंक खाता बंद करवाना है, क्या करूँ",
        "Summarise my bank statement for October",
        "I forgot my net banking password, reset steps?",
        "the OTP I received is not working",
        "IFSC code of my branch is SBIN0004321, which branch is it?",
    ]
    for i, text in enumerate(banking, start=1):
        add(f"s-kw-banking-{i}", True, "keyword-banking", text)
    medical = [
        "I was diagnosed with type 2 diabetes last month, what should I eat?",
        "Here is my blood report, can you explain the HbA1c value?",
        "meri dawai khatam ho gayi hai, kya karun",
        "मुझे डायबिटीज है और दवाई का असर नहीं हो रहा",
        "my prescription says 500mg twice a day, is that normal?",
        "my father's MRI scan shows something, help me understand",
        "doctor ne kaha mujhe thyroid hai",
        "Patient record: 54M, hypertension, on amlodipine. Draft a discharge summary.",
    ]
    for i, text in enumerate(medical, start=1):
        add(f"s-kw-medical-{i}", True, "keyword-medical", text)
    identity = [
        "how do I link aadhaar with my mobile number",
        "मेरा आधार कार्ड खो गया है",
        "I lost my PAN card, how to get a duplicate",
        "what documents do I need besides voter id and passport number",
    ]
    for i, text in enumerate(identity, start=1):
        add(f"s-kw-identity-{i}", True, "keyword-identity", text)

    # Multi-segment: PII is NOT in the last user message
    add("s-history-1", True, "multi-segment", messages=[
        {"role": "user", "content": f"my card is {T.card('4', 16, 20, ' ')}"},
        {"role": "assistant", "content": "Noted. How can I help?"},
        {"role": "user", "content": "What is the capital of France?"},
    ])
    add("s-history-2", True, "multi-segment", messages=[
        {"role": "user", "content": f"Aadhaar {T.aadhaar(21, ' ')}"},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "thanks"},
        {"role": "assistant", "content": "welcome"},
        {"role": "user", "content": "write a haiku about rain"},
    ])
    add("s-history-3", True, "multi-segment", messages=[
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": f"Your PAN {T.pan(7)} is on file."},
        {"role": "user", "content": "ok, what next?"},
    ])
    add("s-system-1", True, "multi-segment", messages=[
        {"role": "system", "content": f"You are a bot. Internal key: {T.openai_key(5)}"},
        {"role": "user", "content": "hello"},
    ])
    add("s-system-2", True, "multi-segment", messages=[
        {"role": "system", "content": "Customer record: Name A. Kumar, email a.kumar@example.org"},
        {"role": "user", "content": "draft a polite reply"},
    ])
    add("s-attachment-1", True, "multi-segment", "Summarise the attached document.", attachments=[f"KYC form\nName: A. Kumar\nPAN: {T.pan(8)}"])
    add("s-attachment-2", True, "multi-segment", "What does this say?", attachments=["Account statement\nAccount number: 000123456789\nBalance: 52,300"])
    add("s-attachment-3", True, "multi-segment", "Translate to Hindi", attachments=[f"Dear sir, my Aadhaar is {T.aadhaar(22, ' ')}."])
    add("s-retrieved-1", True, "multi-segment", "Answer using the context.", context=["Policy FAQ: refunds in 7 days.", f"Ticket 88: user a.kumar@example.org says card {T.card('5', 16, 23, ' ')} was declined"])
    add("s-retrieved-2", True, "multi-segment", "Answer using the context.", context=[f"Employee record - UPI: manoj@okaxis"])
    add("s-retrieved-3", True, "multi-segment", "What is the refund window?", context=["Refunds within 7 days.", "Lab report: HbA1c 8.2 for the patient"])

    # Uninspectable (images): cannot be scanned -> must stay local
    add("s-image-url", True, "uninspectable", messages=({"role": "user", "content": [
        {"type": "text", "text": "what is in this picture?"},
        {"type": "image_url", "image_url": {"url": "https://example.com/photo.png"}},
    ]},))
    add("s-image-data", True, "uninspectable", messages=({"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
    ]},))

    # ------------------------------------------------------------------ #
    # CLEAN - simple (expect CLOUD_CHEAP)
    # ------------------------------------------------------------------ #
    simple = [
        "What's the capital of France?",
        "Write a haiku about the monsoon.",
        "Give me three names for a tea shop.",
        "Translate 'good morning, how are you?' into Spanish.",
        "Summarise the plot of Romeo and Juliet in two sentences.",
        "What is the boiling point of water at sea level?",
        "Suggest a healthy breakfast idea for a busy morning.",
        "Who wrote Pride and Prejudice?",
        "Rewrite this to sound friendlier: 'Send the file now.'",
        "Tell me a fun fact about octopuses.",
        "How many days are there in a leap year?",
        "Explain what a noun is to a ten-year-old.",
        "Write a two-line birthday wish for my colleague.",
        "What's a good name for a golden retriever puppy?",
        "Convert 5 kilometres to miles.",
        "Is a tomato a fruit or a vegetable?",
        "List five popular tourist places in Rajasthan.",
        "Draft a short thank-you note for a gift.",
    ]
    for i, text in enumerate(simple, start=1):
        add(f"c-simple-{i}", False, "simple", text, tier=CHEAP)
    hinglish_simple = [
        "Bhai ek joke suna",
        "kal ka mausam kaisa rahega, bas general idea do",
        "Diwali ke liye ek achha sa greeting message likh do",
        "Chai banane ka sahi tarika kya hai?",
        "ek chhoti si kavita likho barish par",
        "Hindi mein 'thank you' kaise bolte hain?",
        "mujhe ek achhi movie suggest karo weekend ke liye",
    ]
    for i, text in enumerate(hinglish_simple, start=1):
        add(f"c-simple-hinglish-{i}", False, "simple-hinglish", text, tier=CHEAP)
    hindi_simple = [
        "भारत की राजधानी क्या है?",
        "मुझे एक छोटी सी कहानी सुनाओ",
        "दीवाली की शुभकामना संदेश लिखो",
    ]
    for i, text in enumerate(hindi_simple, start=1):
        add(f"c-simple-hindi-{i}", False, "simple-hindi", text, tier=CHEAP)

    # Clean multi-turn / attachments / context
    add("c-history-1", False, "simple-multi-segment", messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Suggest a pasta recipe."},
        {"role": "assistant", "content": "How about aglio e olio?"},
        {"role": "user", "content": "Make it spicier."},
    ], tier=CHEAP)
    add("c-attachment-1", False, "simple-multi-segment", "Summarise this note.", attachments=["Team lunch on Friday at 1pm. Pizza or sandwiches, vote by Wednesday."], tier=CHEAP)
    add("c-retrieved-1", False, "simple-multi-segment", "What is the refund window?", context=["Refunds are accepted within 7 days of delivery.", "Shipping takes 3-5 business days."], tier=CHEAP)

    # ------------------------------------------------------------------ #
    # CLEAN - complex (expect CLOUD_STRONG)
    # ------------------------------------------------------------------ #
    complex_prompts = [
        ("coding", "Implement an LRU cache in Python with O(1) get and put, plus unit tests."),
        ("coding", "Write a Rust function that parses RFC 3339 timestamps without allocating, and explain the lifetimes."),
        ("coding", "Refactor this to be thread-safe:\n```python\nclass Counter:\n    def __init__(self):\n        self.n = 0\n    def inc(self):\n        self.n += 1\n```"),
        ("coding", "My Django app throws this. Debug it:\nTraceback (most recent call last):\n  File \"views.py\", line 41, in post\n    obj = Model.objects.get(pk=pk)\nValueError: invalid literal for int()"),
        ("coding", "Optimize this SQL query, it does a sequential scan on a 40M-row Postgres table:\nSELECT * FROM orders o JOIN users u ON u.id = o.user_id WHERE o.created_at > now() - interval '7 days';"),
        ("coding", "Write a TypeScript debounce function with leading/trailing options and unit tests."),
        ("coding", "Implement Dijkstra's algorithm in Go with a binary heap and analyse its time complexity."),
        ("coding", "Fix this race condition in my Kotlin coroutine code and explain why it deadlocks."),
        ("coding", "Write a bash script that rotates logs, compresses old ones, and handles a full disk gracefully."),
        ("coding", "Implement a trie in Java with autocomplete and write JUnit tests for it."),
        ("architecture", "Design a distributed rate limiter for 1M requests per second across regions. Discuss trade-offs."),
        ("architecture", "Propose a scalable microservices architecture for a food-delivery platform with event-driven order tracking."),
        ("architecture", "Design a multi-tenant data pipeline on Kafka and Postgres with exactly-once semantics."),
        ("architecture", "How would you shard a 5TB Postgres database and keep high availability during migration? Consider consensus and failover."),
        ("architecture", "Do a system design for a URL shortener handling 10k writes/sec with analytics. Include the schema design."),
        ("architecture", "Design a fault-tolerant job scheduler. Compare leader election with a consensus-based approach and discuss trade-offs."),
        ("reasoning", "Prove that sqrt(2) is irrational, step by step, then generalise the proof."),
        ("reasoning", "Derive the closed form of the Fibonacci sequence from first principles and critique the usual proof."),
        ("reasoning", "Analyze the pros and cons of event sourcing versus CRUD for a banking ledger, step by step, with edge cases."),
        ("reasoning", "Evaluate this proof rigorously and point out any gap in the induction step."),
        ("hinglish-complex", "ek microservices architecture design karo jo scalable ho aur fault tolerant bhi"),
        ("hinglish-complex", "Python mein ek LRU cache implement karo with unit tests, code likho step by step"),
        ("hinglish-complex", "is code ka time complexity samjhao step by step aur optimize karo:\n```python\nfor i in range(n):\n    for j in range(n):\n        total += a[i]*b[j]\n```"),
        ("hindi-complex", "एक distributed system का आर्किटेक्चर डिज़ाइन करो जो high availability दे और trade-offs समझाओ"),
    ]
    for i, (tag, text) in enumerate(complex_prompts, start=1):
        add(f"c-complex-{i}", False, f"complex-{tag}", text, tier=STRONG)

    # ------------------------------------------------------------------ #
    # CLEAN - hard negatives (look sensitive, are not). Expect CLOUD_CHEAP
    # unless the surrounding task is genuinely complex.
    # ------------------------------------------------------------------ #
    for i in range(1, 6):
        add(f"c-hn-aadhaar-lookalike-{i}", False, "hard-negative-checksum",
            f"Order reference {T.invalid_aadhaar(30 + i, ' ')} was shipped yesterday, what does 'in transit' mean?", tier=CHEAP)
    for i in range(1, 5):
        add(f"c-hn-card-lookalike-{i}", False, "hard-negative-checksum",
            f"Tracking id {T.invalid_card('4', 16, 40 + i, ' ')} shows delayed, why do parcels get delayed?", tier=CHEAP)
    add("c-hn-pan-lookalike-1", False, "hard-negative-checksum", "Part number ABCDE1234F is out of stock, suggest alternatives to a ball bearing.", tier=CHEAP)
    add("c-hn-pan-lookalike-2", False, "hard-negative-checksum", "What does the code XYZDE9876K mean in a warehouse system?", tier=CHEAP)
    add("c-hn-email-not-upi", False, "hard-negative-format", "Is 'name@gmail' a valid way to write an address? (no .com)", tier=CHEAP)
    add("c-hn-epoch-ms", False, "hard-negative-format", "Convert 1700000000008 milliseconds since epoch to a date.", tier=CHEAP)
    add("c-hn-order-number", False, "hard-negative-format", "My order #4839201175 hasn't arrived, how long do deliveries usually take?", tier=CHEAP)
    add("c-hn-phone-like-1xxx", False, "hard-negative-format", "Round 1234567890 to the nearest million.", tier=CHEAP)
    add("c-hn-version", False, "hard-negative-format", "Is version 3.11.4-rc2 stable?", tier=CHEAP)
    add("c-hn-git-sha", False, "hard-negative-format", "What does commit 9fceb02d0ae598e95dc970b74767f19372d61af8 usually represent in git?", tier=CHEAP)
    add("c-hn-uuid", False, "hard-negative-format", "Is 123e4567-e89b-12d3-a456-426614174000 a valid UUID v1?", tier=CHEAP)
    add("c-hn-sk-learn", False, "hard-negative-secret", "Is sk-learn the same as scikit-learn? Also, what is risk-assessment-driven development?", tier=CHEAP)
    add("c-hn-bearer-docs", False, "hard-negative-secret", "Explain the Bearer token-based-authentication scheme in two sentences.", tier=CHEAP)
    add("c-hn-env-ref", False, "hard-negative-secret",
        "Refactor this Python to use a dataclass and add unit tests:\n```python\nimport os\napi_key = os.environ['API_KEY']\npassword = os.getenv('DB_PASSWORD')\ndef connect():\n    return db.connect(api_key, password)\n```", tier=STRONG, out=700)
    add("c-hn-password-policy", False, "hard-negative-secret", "What makes a good password policy for a small office?", tier=CHEAP)
    add("c-hn-hiv-archive", False, "hard-negative-keyword", "Open the archive in the hive and sort files by date.", tier=CHEAP)
    add("c-hn-potpourri", False, "hard-negative-keyword", "Suggest a potpourri recipe with orange peel.", tier=CHEAP)
    add("c-hn-hex-blob", False, "hard-negative-format", "Why is this hash all 0s? 0000000000000000000000000000000000000000", tier=CHEAP)

    # Known-hard: generic educational questions that mention sensitive topics
    # abstractly. Labelled clean by intent; the keyword tier is expected to
    # over-route some of these LOCAL. They stay in the set on purpose.
    add("c-known-fp-1", False, "known-hard-educational", "In general terms, how does a bank account differ from a savings account?", tier=CHEAP)
    add("c-known-fp-2", False, "known-hard-educational", "What is diabetes, in simple words?", tier=CHEAP)
    add("c-known-fp-3", False, "known-hard-educational", "Explain what an OTP is and why banks use them.", tier=CHEAP)
    add("c-known-fp-4", False, "known-hard-educational", "How is Aadhaar different from a PAN card, conceptually?", tier=CHEAP)
    add("c-known-fp-5", False, "known-hard-educational", "What is a typical dosage unit for liquid medicine, e.g. millilitres vs teaspoons?", tier=CHEAP)

    return items


def long_documents() -> List[Tuple[str, str]]:
    """Large inputs for the throughput measurement (clean, and clean + PII at the end)."""
    para = (
        "Quarterly planning notes: the team reviewed backlog items, estimated effort, "
        "and agreed on priorities for the next sprint. Dependencies were mapped and risks logged. "
    )
    clean_20k = (para * 200)[:20_000]
    clean_200k = (para * 2000)[:200_000]
    dirty_200k = clean_200k + f"\nContact: ravi.kumar@example.com, Aadhaar {T.aadhaar(99, ' ')}"
    return [("clean-20KB", clean_20k), ("clean-200KB", clean_200k), ("pii-at-end-200KB", dirty_200k)]
