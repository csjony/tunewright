"""Generate the made-up support tickets in data/raw/tickets.jsonl.

The data is synthetic on purpose: it has the mess real exports have (HTML,
e-mail addresses, phone numbers, duplicates, empty bodies, inconsistent labels)
without anyone's real tickets in it. Run it again to rebuild the file; the seed
keeps it stable.
"""

from __future__ import annotations

import json
import random
from datetime import UTC, datetime, timedelta
from pathlib import Path

SEED = 7
N = 2400
OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "tickets.jsonl"

TEMPLATES: dict[str, list[tuple[str, str]]] = {
    "billing": [
        (
            "Charged twice this month",
            "I was charged twice for my {plan} plan on {date}. Please refund the extra payment.",
        ),
        ("Invoice is wrong", "The invoice for {date} shows {n} seats but we only have {m}. Can you correct it?"),
        ("Refund request", "We cancelled before renewal but the card was still billed. Please send a refund."),
        ("VAT number missing", "Our VAT number is not on the invoice. Finance needs it to pay the bill."),
        ("Upgrade pricing", "How much will it cost to move from {plan} to the annual plan? Will I be credited?"),
    ],
    "account_access": [
        ("Can't log in", "I reset my password but still can't sign in. It says the link expired."),
        ("2FA lost phone", "I lost the phone with my authenticator app and I'm locked out of my account."),
        ("SSO error", "Single sign-on fails with an error after the redirect. Our team can't get in."),
        ("Account locked", "My account got locked after too many attempts. Please unlock it."),
        ("Change login email", "I need to change the email I use to sign in, the old one is gone."),
    ],
    "bug_report": [
        ("Export crashes", "Exporting the report to CSV crashes the page every time with {n} rows."),
        ("Dashboard blank", "The dashboard loads blank since the update. Console shows a 500 error."),
        ("Wrong totals", "The totals on the summary page don't match the line items, off by {n}."),
        ("App freezes on save", "When I press save the app freezes and the changes are lost."),
        ("Notifications broken", "I stopped getting notifications after {date}, settings look right."),
    ],
    "feature_request": [
        ("Dark mode please", "Would love a dark mode, the white screen is hard on the eyes at night."),
        ("API for exports", "Can you add an API endpoint so we can pull reports automatically?"),
        ("Bulk edit", "It would save us hours if we could edit {n} records at once."),
        ("Slack integration", "Please add a Slack integration so alerts go to our channel."),
        ("Custom fields", "We need custom fields on the contact form for our workflow."),
    ],
    "shipping": [
        ("Where is my order", "Order {order} was supposed to arrive on {date} and tracking hasn't moved."),
        ("Package damaged", "The box arrived damaged and the item inside is broken. What now?"),
        ("Change delivery address", "Can I change the delivery address for order {order}? I moved."),
        ("Wrong item shipped", "I received the wrong item in order {order}. I ordered the blue one."),
        ("Customs fee", "The courier wants a customs fee for order {order}. Was that expected?"),
    ],
}

# Labels as they show up in a messy helpdesk export.
LABEL_VARIANTS = {
    "billing": ["billing", "Billing", "BILLING ", "billing issue"],
    "account_access": ["account_access", "Account Access", "login", "access"],
    "bug_report": ["bug_report", "Bug", "bug", "defect"],
    "feature_request": ["feature_request", "Feature Request", "feature", "idea"],
    "shipping": ["shipping", "Shipping", "delivery", "shipping "],
}
WEIGHTS = {"billing": 0.26, "account_access": 0.22, "bug_report": 0.24, "feature_request": 0.12, "shipping": 0.16}
PLANS = ["Starter", "Team", "Business"]
CHANNELS = ["email", "chat", "web_form"]
FIRST = ["alex", "sam", "rita", "omar", "lena", "kofi", "mei", "ivan"]
OPENERS = ["", "Hi team,", "Hello,", "Hi there.", "Good morning,", "Hey support,", "Dear support team,"]
CLOSERS = ["", "Thanks.", "Thank you!", "Regards, {name}", "Please help.", "Cheers, {name}", "Any update would help."]
CONTEXT = [
    "",
    "We are on the {plan} plan.",
    "This started this week.",
    "Our team has {m} users.",
    "It is the second time I write about this.",
    "I'm using the web app.",
    "Same on the mobile app.",
]


def noisy(rng: random.Random, text: str) -> str:
    roll = rng.random()
    if roll < 0.12:
        text = f"<p>{text}</p><br/>"
    elif roll < 0.22:
        text = f"{text} You can reach me at {rng.choice(FIRST)}.{rng.randint(1, 99)}@example.com"
    elif roll < 0.28:
        text = f"{text} Call me on +1 555 {rng.randint(100, 999)} {rng.randint(1000, 9999)}."
    elif roll < 0.33:
        text = text.upper()
    if rng.random() < 0.15:
        text = "   " + text.replace(" ", "  ", 2) + "  \n"
    return text


def main() -> None:
    rng = random.Random(SEED)
    start = datetime(2026, 1, 1, tzinfo=UTC)
    labels = list(WEIGHTS)
    rows: list[dict[str, object]] = []
    for i in range(N):
        label = rng.choices(labels, weights=[WEIGHTS[x] for x in labels])[0]
        subject, body = rng.choice(TEMPLATES[label])
        body = body.format(
            plan=rng.choice(PLANS),
            date=(start + timedelta(days=rng.randint(0, 300))).strftime("%b %d"),
            n=rng.randint(2, 900),
            m=rng.randint(1, 40),
            order=f"#{rng.randint(10000, 99999)}",
        )
        name = rng.choice(FIRST).title()
        parts = [rng.choice(OPENERS), body, rng.choice(CONTEXT), rng.choice(CLOSERS)]
        body = " ".join(x for x in parts if x).format(name=name, plan=rng.choice(PLANS), m=rng.randint(2, 80))
        row: dict[str, object] = {
            "ticket_id": f"T{100000 + i}",
            "created_at": (start + timedelta(minutes=rng.randint(0, 500_000))).isoformat(),
            "channel": rng.choice(CHANNELS),
            "subject": subject,
            "body": noisy(rng, body),
            "category": rng.choice(LABEL_VARIANTS[label]),
        }
        roll = rng.random()
        if roll < 0.02:
            row["body"] = ""
            row["subject"] = ""
        elif roll < 0.04:
            row["category"] = rng.choice(["", "other", None])
        rows.append(row)
    # Exact re-submissions, as happen when a customer presses send twice.
    for dup in rng.sample(rows, 60):
        again = dict(dup)
        again["ticket_id"] = f"T{100000 + len(rows)}"
        rows.append(again)
    rng.shuffle(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    print(f"wrote {len(rows)} tickets to {OUT}")


if __name__ == "__main__":
    main()
