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
N = 5200
OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "tickets.jsonl"

# Each situation: subjects people give it, and ways they tell it.
SITUATIONS: dict[str, list[tuple[list[str], list[str]]]] = {
    "billing": [
        (
            ["Charged twice", "Double payment", "Two charges this month", "Duplicate transaction"],
            [
                "I was charged twice for my {plan} plan on {date}. Please refund the extra payment.",
                "There are two identical payments to you on my bank statement for {date}. One should not be there.",
                "My card shows the same amount taken two times. Can you give one back?",
            ],
        ),
        (
            ["Invoice is wrong", "Wrong number of seats billed", "Mistake on our bill"],
            [
                "The invoice for {date} shows {n} seats but we only have {m}. Can you correct it?",
                "You are billing us for people who left the company months ago. We have {m} users now.",
                "The amount on the invoice does not match the quote we signed.",
            ],
        ),
        (
            ["Refund request", "Money back please", "Billed after cancelling"],
            [
                "We cancelled before renewal but the card was still billed. Please send a refund.",
                "I stopped my subscription in {month} and you still took a payment. I want my money back.",
                "How long until the refund you promised shows on my card? It has been {m} days.",
            ],
        ),
        (
            ["VAT number missing", "Tax details on invoice", "Company name on the receipt"],
            [
                "Our VAT number is not on the invoice. Finance needs it to pay the bill.",
                "Can you reissue the receipt with our company name and address? The accountant rejected it.",
                "Do you charge sales tax for customers outside the country? The invoice lists none.",
            ],
        ),
        (
            ["Upgrade pricing", "Price of the annual plan", "What would it cost"],
            [
                "How much will it cost to move from {plan} to the annual plan? Will I be credited?",
                "If we switch to yearly, is there a discount? We pay monthly today.",
                "What is the price per user on {plan} once we pass {m} people?",
            ],
        ),
        (
            ["Update card", "Payment failed", "Card declined"],
            [
                "My card expired and the payment failed. Where do I enter the new one?",
                "You say the payment was declined but my bank sees nothing wrong. Please try again.",
                "I'd like to pay by bank transfer instead of credit card from next month.",
            ],
        ),
        (
            ["Cancel my subscription", "Downgrade our plan", "Stop the renewal"],
            [
                "Please cancel the {plan} subscription before it renews on {date}, we don't want to pay another year.",
                "We want to go down to {plan}. Will the next bill be lower straight away?",
                "How do I turn off automatic renewal so I am not charged again?",
            ],
        ),
        (
            ["Where are my invoices", "Need a receipt", "Copy of the bill"],
            [
                "I need all receipts for {month} for my expenses. Where can I download them?",
                "Please send invoices to our finance inbox instead of to me.",
                "The invoice PDF for {month} was never emailed to us.",
            ],
        ),
        (
            ["Discount code", "Nonprofit pricing", "Promo not applied"],
            [
                "The promo code from your newsletter was not applied, I paid full price.",
                "We are a charity. Do you have a reduced price?",
                "The trial was meant to be free but I see a pending charge of {m} dollars.",
            ],
        ),
    ],
    "account_access": [
        (
            ["Can't log in", "Login problem", "Unable to sign in", "Password reset not working"],
            [
                "I reset my password but still can't sign in. It says the link expired.",
                "The site keeps saying wrong password even though I just changed it.",
                "The password reset email never arrives. I checked the spam folder.",
            ],
        ),
        (
            ["2FA lost phone", "New phone, no codes", "Authenticator app gone"],
            [
                "I lost the phone with my authenticator app and I'm locked out of my account.",
                "I got a new phone and it no longer shows the six digit codes, so I can't get past the second step.",
                "The verification code by text never comes. How can I get in without it?",
            ],
        ),
        (
            ["SSO error", "Single sign-on fails", "Okta login loop"],
            [
                "Single sign-on fails with an error after the redirect. Our team can't get in.",
                "Since our IT changed the identity provider nobody can sign in, it goes round in circles.",
                "It asks me to log in with my work account, then sends me back to the login page.",
            ],
        ),
        (
            ["Account locked", "Locked out", "Too many attempts"],
            [
                "My account got locked after too many attempts. Please unlock it.",
                "It says my user is suspended. I have done nothing unusual.",
                "I typed the password wrong a few times and now I am shut out for the day.",
            ],
        ),
        (
            ["Change login email", "Old email address", "New username"],
            [
                "I need to change the email I use to sign in, the old one is gone.",
                "I married and have a new address. Can my login be moved to it?",
                "My former employer owns the mailbox my account is tied to. How do I take the account with me?",
            ],
        ),
        (
            ["Add a teammate", "Invite expired", "Give access to a colleague"],
            [
                "The invitation for our new colleague expired before she could accept. Please send it again.",
                "How do I give {m} more people access to the workspace?",
                "He was added to the team but only sees an empty page saying he has no permission.",
            ],
        ),
        (
            ["Admin left the company", "Need admin rights", "Who owns our workspace"],
            [
                "The only administrator left and nobody else can manage users. Can you make me the admin?",
                "I can open the workspace but the settings are greyed out because I'm not an owner.",
                "We need to remove a former employee's access today.",
            ],
        ),
        (
            ["Suspicious login", "Was my account hacked", "Unknown device"],
            [
                "I got an alert about a login from a country I have never been to. Please secure my account.",
                "There is a device in my sessions list that isn't mine. How do I log it out?",
                "Someone changed my password and it was not me.",
            ],
        ),
        (
            ["Delete my account", "Two accounts", "Merge accounts"],
            [
                "I made two profiles by mistake. Can you merge them so I use one login?",
                "Please delete my user and all my personal data.",
                "I keep getting signed out every few minutes and have to enter my password again.",
            ],
        ),
    ],
    "bug_report": [
        (
            ["Export crashes", "CSV download broken", "Error when exporting"],
            [
                "Exporting the report to CSV crashes the page every time with {n} rows.",
                "The download button does nothing. No file, no message.",
                "The exported file opens with strange characters where the accents should be.",
            ],
        ),
        (
            ["Dashboard blank", "White screen", "Page won't load"],
            [
                "The dashboard loads blank since the update. Console shows a 500 error.",
                "All I see is a spinning circle. I waited ten minutes.",
                "The page is empty in Safari but works in Chrome.",
            ],
        ),
        (
            ["Wrong totals", "Numbers don't add up", "Report shows wrong figures"],
            [
                "The totals on the summary page don't match the line items, off by {n}.",
                "The chart says {n} visits but the table under it says {m}.",
                "Dates are shifted by one day in the monthly report.",
            ],
        ),
        (
            ["App freezes on save", "Lost my work", "Changes not saved"],
            [
                "When I press save the app freezes and the changes are lost.",
                "I edited a record, it said saved, and after a refresh the old text was back.",
                "The app closes by itself whenever I open the camera.",
            ],
        ),
        (
            ["Notifications broken", "No alerts since the update", "Emails sent twice"],
            [
                "I stopped getting notifications after {date}, settings look right.",
                "Every reminder arrives {m} times. It started with the last version.",
                "The badge says 3 unread but the list is empty.",
            ],
        ),
        (
            ["Search returns nothing", "Filter not working", "Sorting is wrong"],
            [
                "Search finds nothing, even for names I can see on the screen.",
                "The filter by date is ignored. It always lists everything.",
                "Sorting by amount puts 9 after 80, it seems to sort as text.",
            ],
        ),
        (
            ["Upload fails", "Attachment error", "Image upload stuck"],
            [
                "Uploading a photo stops at 99 percent and then says something went wrong.",
                "PDF attachments open as a grey box since this week.",
                "I get 'unexpected error' when I attach a file larger than {m} MB.",
            ],
        ),
        (
            ["Very slow", "Everything times out", "App crashes on Android"],
            [
                "Opening a project takes almost a minute, last week it was instant.",
                "After the update the Android app crashes right at the start.",
                "The page jumps back to the top each time I type a letter.",
            ],
        ),
        (
            ["Button does nothing", "Layout broken", "Text overlaps"],
            [
                "The submit button is hidden behind the banner on my phone.",
                "Clicking 'next' on step two does not do anything.",
                "The German translation shows code like {{title}} instead of words.",
            ],
        ),
    ],
    "feature_request": [
        (
            ["Dark mode please", "Dark theme", "Night mode"],
            [
                "Would love a dark mode, the white screen is hard on the eyes at night.",
                "Any plans for a dark theme? Everyone on my team works in the evening.",
                "It would be great to choose the colours of the interface ourselves.",
            ],
        ),
        (
            ["API for exports", "Webhooks", "Automate reports"],
            [
                "Can you add an API endpoint so we can pull reports automatically?",
                "We'd like webhooks when a record changes, so we don't have to poll.",
                "Please let us schedule the report to be emailed every Monday.",
            ],
        ),
        (
            ["Bulk edit", "Edit many at once", "Select all"],
            [
                "It would save us hours if we could edit {n} records at once.",
                "Could you add a select all checkbox? Clicking each one is tedious.",
                "I wish I could drag and drop items to reorder them.",
            ],
        ),
        (
            ["Slack integration", "Connect to Teams", "Calendar sync"],
            [
                "Please add a Slack integration so alerts go to our channel.",
                "Is a Google Calendar sync on your roadmap? We would use it every day.",
                "It'd be nice if this worked together with our CRM.",
            ],
        ),
        (
            ["Custom fields", "More options in the form", "Own templates"],
            [
                "We need custom fields on the contact form for our workflow.",
                "Could you let us save our own templates and reuse them?",
                "A way to add notes to a customer would help us a lot.",
            ],
        ),
        (
            ["Idea", "Suggestion", "Feature idea", "Small wish"],
            [
                "Suggestion: show the last editor's name next to each document.",
                "It would be useful to have keyboard shortcuts for the common actions.",
                "Have you thought about an offline mode for people who travel?",
            ],
        ),
        (
            ["Mobile app", "Tablet version", "Widget"],
            [
                "Do you plan a mobile app? The website is fine but an app would be better.",
                "Please consider a tablet layout, we use it in the warehouse.",
                "A home screen widget with today's numbers would be fantastic.",
            ],
        ),
        (
            ["More languages", "Spanish version", "Currency support"],
            [
                "Could you offer the interface in Spanish? Half of my team would prefer it.",
                "Please support more currencies in the reports.",
                "It would help if we could switch between 12 and 24 hour time.",
            ],
        ),
    ],
    "shipping": [
        (
            ["Where is my order", "Order not arrived", "Late delivery", "Tracking stuck"],
            [
                "Order {order} was supposed to arrive on {date} and tracking hasn't moved.",
                "It has been {m} days and my parcel still isn't here.",
                "The tracking page says delivered but I have received nothing.",
            ],
        ),
        (
            ["Package damaged", "Arrived broken", "Crushed box"],
            [
                "The box arrived damaged and the item inside is broken. What now?",
                "One of the glasses was in pieces when I opened the parcel.",
                "The package was wet and the contents are ruined.",
            ],
        ),
        (
            ["Change delivery address", "Wrong address", "I moved house"],
            [
                "Can I change the delivery address for order {order}? I moved.",
                "I put the wrong house number on my order. Can you tell the courier?",
                "Please send it to my office instead, nobody is home in the daytime.",
            ],
        ),
        (
            ["Wrong item shipped", "Not what I ordered", "Missing item"],
            [
                "I received the wrong item in order {order}. I ordered the blue one.",
                "There were supposed to be three shirts in the box but only two came.",
                "You sent size L, my order says M.",
            ],
        ),
        (
            ["Customs fee", "Import duty", "Held at customs"],
            [
                "The courier wants a customs fee for order {order}. Was that expected?",
                "My package is stuck in customs and they ask for a paper from the sender.",
                "Do I have to pay import tax when you deliver to Norway?",
            ],
        ),
        (
            ["Return an item", "Exchange size", "Return label"],
            [
                "I'd like to send the shoes back. Where do I get a return label?",
                "Can I exchange the jacket for a bigger size?",
                "I returned order {order} two weeks ago, has it reached your warehouse?",
            ],
        ),
        (
            ["Delivery time", "Can it arrive sooner", "Do you deliver to"],
            [
                "How long does delivery to Portugal take?",
                "I need it before {date} for a birthday. Is express possible?",
                "Do you ship to islands? The checkout refuses my postcode.",
            ],
        ),
        (
            ["Missed the courier", "Pickup point", "Driver didn't ring"],
            [
                "The driver left a card without ringing the bell. How do I arrange a new attempt?",
                "Which pickup shop is holding my parcel?",
                "The courier says the address doesn't exist, but I live here.",
            ],
        ),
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
MONTHS = ["January", "March", "May", "June", "August", "October"]
# Subjects that say nothing, as many real ones do; then the model has only the message.
VAGUE = ["", "Help", "Question", "Problem", "Urgent", "Hello", "Support needed", "Please read"]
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


def typo(rng: random.Random, text: str) -> str:
    """Swaps two neighbouring letters inside one or two longer words."""
    words = text.split(" ")
    for _ in range(rng.randint(1, 2)):
        i = rng.randrange(len(words))
        w = words[i]
        if len(w) > 4 and w.isalpha():
            k = rng.randrange(1, len(w) - 2)
            words[i] = w[:k] + w[k + 1] + w[k] + w[k + 2 :]
    return " ".join(words)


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


def fill(rng: random.Random, start: datetime, text: str) -> str:
    values = {
        "{plan}": rng.choice(PLANS),
        "{date}": (start + timedelta(days=rng.randint(0, 300))).strftime("%b %d"),
        "{month}": rng.choice(MONTHS),
        "{n}": str(rng.randint(90, 900)),
        "{m}": str(rng.randint(2, 40)),
        "{order}": f"#{rng.randint(10000, 99999)}",
    }
    for key, value in values.items():
        text = text.replace(key, value)
    return text


def main() -> None:
    rng = random.Random(SEED)
    start = datetime(2026, 1, 1, tzinfo=UTC)
    labels = list(WEIGHTS)
    rows: list[dict[str, object]] = []
    for i in range(N):
        label = rng.choices(labels, weights=[WEIGHTS[x] for x in labels])[0]
        subjects, bodies = rng.choice(SITUATIONS[label])
        subject, body = rng.choice(subjects), rng.choice(bodies)
        if rng.random() < 0.25:
            subject = rng.choice(VAGUE)
        body = fill(rng, start, body)
        roll = rng.random()
        if roll < 0.08:
            # Some people write about two things; the ticket belongs to the first.
            other = rng.choice([x for x in labels if x != label])
            body += " Also, " + fill(rng, start, rng.choice(rng.choice(SITUATIONS[other])[1]))
        elif roll < 0.2:
            body = typo(rng, body)
        elif roll < 0.27:
            body = body.lower().rstrip(".?")
        name = rng.choice(FIRST).title()
        parts = [rng.choice(OPENERS), body, rng.choice(CONTEXT), rng.choice(CLOSERS)]
        body = " ".join(x for x in parts if x)
        body = body.replace("{name}", name).replace("{plan}", rng.choice(PLANS)).replace("{m}", str(rng.randint(2, 80)))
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
    for dup in rng.sample(rows, 130):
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
