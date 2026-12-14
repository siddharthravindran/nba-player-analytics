# Newsletter setup: Buttondown

Everything to paste into Buttondown (buttondown.com, username `nothingbutnumbers`) before the site is shared.
Menu names may differ a little from what's written here; the field names are the thing to look for.

## 1. The basics (Settings)

**Newsletter name**

    Nothing But Numbers

**Description** (shows on the subscribe page and the archive)

    The NBA week by the numbers: who moved in every award race, which teams' projections rose and fell, and the
    trades that changed them. Every Monday, free.

**Sender name** (the "From" in people's inboxes)

    Nothing But Numbers

**Reply-to address:** an inbox you check. The About page tells readers to reply to the weekly email, so replies
have to reach someone.

**Archive:** public is fine (it's a free sample for people deciding whether to sign up). Turn it off if you'd
rather keep past issues for subscribers only.

## 2. The confirmation email (sent when someone signs up; they click to confirm)

**Subject**

    Confirm your email for Nothing But Numbers

**Body** (keep Buttondown's confirmation link/button in it)

    One click and you're in: confirm below and the first email arrives Monday.

    Every week it covers who moved in every NBA award race, which teams' projections rose and fell, and the trades,
    with a reason for every move.

    If you didn't sign up, ignore this and you won't hear from us again.

## 3. The welcome email (sent once they confirm)

**Subject**

    You're in: the NBA week by the numbers, every Monday

**Body**

    Thanks for signing up.

    Every Monday morning you'll get one email covering the week before:

    - Who moved in every award race (MVP, Rookie of the Year, All-NBA and the rest), and why
    - Which teams' projections rose and fell
    - The trades, and what they changed

    Every number comes from the models at nothingbutnumbers.net, updated after every night of games. How they
    work, and how often they've been right in seasons they never saw: https://nothingbutnumbers.net/method.html

    Think the numbers have someone wrong? Reply to any email. Every reply gets read.

    Nothing But Numbers

## 4. The API key (so the Monday issue lands as a draft for you to send)

1. In Buttondown, make an API key (buttondown.com/keys).
2. Store it in the Mac's keychain, not in any file. In Terminal (it asks for the key and doesn't show it):

       security add-generic-password -s nothingbutnumbers-buttondown -a buttondown -w

3. That's it. After Sunday night's games, the nightly job writes Monday's issue and saves it in Buttondown as a
   **draft**. Nothing sends on its own: open Buttondown on Monday morning, read it, and press send.

To try it any time (saves a draft of the latest week, sends nothing):

    /usr/bin/python3 site/digest.py --draft

## 4b. Design settings as set (Dec 14, 2026)

- Template: Modern. Custom CSS needs the paid Basic plan, so the email uses the template's fonts.
- Header and footer off (the digest writes its own sign-off). UTM on; click and open tracking off; Inline CSS
  variables on.
- Mailing address: none shown (the footer is off). The newsletter is free and editorial, so no address yet;
  get a USPS PO box before any sponsor, ads or paid tier, and never a home address (the site is brand-only).
- The API key can save drafts but cannot change newsletter settings (Buttondown answers 403); settings
  changes are made in the Buttondown UI.

## 5. Before the first real send

- Send the draft to yourself (Buttondown's "send test" or "preview" option) and read it on your phone.
- Check that the links open the right player and team pages.
- Confirm your own signup (the confirmation email from step 2), so you're subscriber number one.
